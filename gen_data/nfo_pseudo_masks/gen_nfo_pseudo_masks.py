"""Multi-checkpoint SAM2 pseudo-mask generation for NFO.

A single prompt propagated across a whole continuously-visible segment is not reliable (see
prototype_sam2_video_segment.py's diagnostic: 41/155 frames came back empty on seq1's longest
segment, all in one contiguous block, no self-recovery). This seeds one checkpoint per
geometrically-confirmed clear-visibility crossing within each segment (nfo_visibility.py -
GT-trajectory cross-referenced against fixed occluder positions, no detector needed), then
propagates each in both directions, bounded by its neighbors: checkpoint i propagates outward
to its own segment edge (if it has no neighbor on that side) or only as far as the neighboring
checkpoint (if it has one). This generalizes cleanly to however many checkpoints a segment
actually has (0, 1, or several) instead of a fixed count, and gives every frame between two
consecutive checkpoints double coverage (real agreement, not just a single meeting point).

If a segment has zero confirmed-clear frames anywhere, falls back to a single naive-middle
checkpoint (same behavior as the original single-prompt approach for that segment only).

Requires a GPU and the sam2 package (not available in this dev environment):
    git clone https://github.com/facebookresearch/sam2.git && cd sam2 && pip install -e .

Usage (one sequence per process - run seq1..seq4 in parallel, see module docstring below):
    python3 -m gen_data.nfo_pseudo_masks.gen_nfo_pseudo_masks --seq seq1
"""
import argparse
import itertools
import os

import cv2
import numpy as np
import torch

from gen_data.gen_kth_data.kth_utils import scale_and_pad_img_to_square
from gen_data.nfo_pseudo_masks.nfo_segment_utils import find_segments, stage_frames
from gen_data.nfo_pseudo_masks.nfo_visibility import default_clear_regions, geometric_checkpoints
from utils.bb_utils import BoundingBox, parse_bbs

IN_DIR = 'data/nfo_processed'
NATIVE_DIR = 'data/nfo_final/nfo_final'  # SAM2 runs at native (800x600) resolution - a visual
# comparison (compare_resolution.py --save-masks, seq1 seg3) against the pipeline's original
# 224x224 masks showed native-resolution masks are visibly cleaner despite a lower box-recovery
# IoU (0.434 vs 0.545) - IoU-of-a-downsampled-mask's-bbox is a coarse proxy and was misleading
# here, so it's trusted less than the direct visual check. Final masks are still downsampled to
# OUT_SIZE for storage, matching the 224x224 _or.jpg frames the rest of the pipeline expects.
OUT_SIZE = 224
OUT_TAG = 'sammask'
NATIVE_TAG = 'sammask_native'   # --native-only: the same masks saved at native 800x600 (no downscale)
NATIVE_ONLY = False
MIN_WIDTH_224 = 4   # --min-width-scale; 0 disables the thin-component filter (H2, 2026-10-14)
MAX_CONSECUTIVE_EMPTY = 5  # early-stop a direction once it's clearly dead, don't burn compute
# STATIC_THRESHOLD_PX was 2.0 - measured against real GT centroid displacement (see
# docs/archive/vos_benchmark/nfo_pseudo_segmentation_approach.md review) that turned out to be ABOVE median real
# motion (1.4-1.7px/frame across seq1-4), meaning the check would trigger on the actual,
# correctly-moving person for runs up to 159 consecutive frames. 0.5px sits comfortably below
# all measured real motion while still catching genuinely-frozen masks, which repeat the
# identical prediction at ~0.0px movement, not just "slow." Interim value - the reviewer's
# suggested fix (compare mask travel to GT travel over a window, not an absolute px threshold)
# is the more robust long-term approach and doesn't need re-calibration at a different resolution.
STATIC_THRESHOLD_PX = 0.5
MAX_CONSECUTIVE_STATIC = 5  # the person is always in motion in this dataset - this many
                            # consecutive near-static frames is treated as a stuck tracker


def gt_to_native(bb, img_w, img_h):
    """(x0, y0, x1, y1) in NATIVE pixels for a GT box normalised to the 224 PADDED square.

    prep_nfo_data.py built the 224 frames with scale_and_pad_img_to_square
    (gen_data/gen_kth_data/kth_utils.py:28): pad the short side to a square (800x600 -> +100 rows
    top and bottom, BORDER_REPLICATE, so no visible bars), then scale. So the normalisation
    reference is the S x S padded square, not the native frame, and the inverse is
    native = normalised * S - pad. Using normalised * img_h instead (the previous code) squashed
    every box to img_h/S = 75% of its true height and shifted it - every pseudo-mask lost the
    feet, because both the SAM2 prompt box and the clip box stopped short of them.
    """
    s = max(img_w, img_h)
    pad_x, pad_y = (s - img_w) / 2, (s - img_h) / 2
    return (bb.x * s - pad_x, bb.y * s - pad_y, (bb.x + bb.w) * s - pad_x, (bb.y + bb.h) * s - pad_y)


EXT_TAG = 'sammask_ext'   # edge-extension masks: NOT ground truth, never evaluate against these


def extrapolate_edge_boxes(bbs, start, end, side, lo, hi, k=10, max_frames=40):
    """{raw_idx: BoundingBox} for frames just outside a GT segment, normalised like the GT.

    NFO's annotation stops while the person is still partly in view (seq1: GT ends at f137 with
    the box right edge at 0.916 of the frame, person visible until ~f160). This supplies the
    missing boxes: centre extrapolated at the constant velocity OLS-fitted to the k GT frames
    nearest that edge; size held at their MEDIAN, because GT boxes widen quickly as the person
    reaches the frame edge (seq1 w 0.121 -> 0.188 over f130-137) and extrapolating that grows
    without bound. Stops at the first box entirely outside the frame, at `lo`/`hi` (inclusive
    limits, set by the caller so extensions never enter a neighbouring segment), or after
    max_frames.
    """
    ref = list(range(max(start, end - k + 1), end + 1)) if side == 'after' else \
        list(range(start, min(end, start + k - 1) + 1))
    ref = [i for i in ref if i in bbs and bbs[i] and bbs[i][0].x >= 0]
    t = np.array(ref, dtype=float)
    cx = np.array([bbs[i][0].x + bbs[i][0].w / 2 for i in ref])
    cy = np.array([bbs[i][0].y + bbs[i][0].h / 2 for i in ref])
    w = float(np.median([bbs[i][0].w for i in ref]))
    h = float(np.median([bbs[i][0].h for i in ref]))
    if len(ref) >= 2:
        fx, fy = np.polyfit(t, cx, 1), np.polyfit(t, cy, 1)
    else:
        fx, fy = np.array([0.0, cx[0]]), np.array([0.0, cy[0]])

    step = 1 if side == 'after' else -1
    idx = end + 1 if side == 'after' else start - 1
    out = {}
    while lo <= idx <= hi and len(out) < max_frames:
        x0 = np.polyval(fx, idx) - w / 2
        y0 = np.polyval(fy, idx) - h / 2
        if x0 >= 1.0 or x0 + w <= 0.0 or y0 >= 1.0 or y0 + h <= 0.0:
            break
        out[idx] = BoundingBox(float(x0), float(y0), w, h)
        idx += step
    return dict(sorted(out.items()))


def point_and_box_from_gt(bbs, raw_idx, img_w, img_h):
    """Returns (center_point, box) in pixel coords. Passing the full box (not just its center
    point) to SAM2 lets it use the GT's known vertical extent directly - a point-only prompt has
    to grow into low-contrast regions (e.g. pants the same color as foliage) via appearance
    similarity alone, which is exactly where it can fail to reach the feet; a box prompt tells
    it explicitly where the object's extent actually is."""
    bb = bbs[raw_idx][0]
    x0, y0, x1, y1 = gt_to_native(bb, img_w, img_h)
    return ((x0 + x1) / 2, (y0 + y1) / 2), [x0, y0, x1, y1]


def compute_bounds(checkpoints):
    """checkpoint i propagates outward unbounded on the side with no neighbor, and only as far
    as the neighboring checkpoint on the side that has one - generalizes the old fixed 3-way
    (outer/middle/outer) scheme to any number of checkpoints, including 1 (fully unbounded both
    ways, same as a lone single-checkpoint run)."""
    bounds = {}
    for i, cp in enumerate(checkpoints):
        max_forward = checkpoints[i + 1] - cp if i + 1 < len(checkpoints) else None
        max_backward = cp - checkpoints[i - 1] if i > 0 else None
        bounds[cp] = dict(max_forward=max_forward, max_backward=max_backward)
    return bounds


def propagate_one_checkpoint(predictor, frame_dir, checkpoint_local_idx, point, box, device,
                             max_forward=None, max_backward=None,
                             static_threshold_px=STATIC_THRESHOLD_PX):
    """Returns {local_idx: bool_mask}. max_forward/max_backward cap how many frames to track
    in each direction (None = unbounded, subject only to the empty-run and stuck-tracker
    early-stops).

    Stuck-tracker check: the person is continuously in motion throughout this dataset, so a
    mask whose centroid barely moves for several consecutive frames is itself evidence of a
    stuck tracker - independent of where that position sits relative to the GT box (unlike the
    union-stage distance filter, which only rejects drift once it's traveled far enough away;
    a mask stuck near the true trajectory can survive that check indefinitely). This runs here,
    per checkpoint, in temporal propagation order - the point where the signal is cleanest,
    before combination loses the clean per-stream frame ordering it depends on.
    """
    results = {}
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=(device == 'cuda')):
        state = predictor.init_state(frame_dir)
        predictor.add_new_points_or_box(state, frame_idx=checkpoint_local_idx, obj_id=1,
                                        points=[point], labels=[1], box=box)

        for reverse, max_num in ((False, max_forward), (True, max_backward)):
            if max_num == 0 and checkpoint_local_idx in results:
                continue  # already have the checkpoint's own frame from the other direction
            consecutive_empty = 0
            consecutive_static = 0
            prev_centroid = None
            frame_order = []  # in-order frame_idx yielded this direction, to trim a stuck tail
            for frame_idx, _, masks in predictor.propagate_in_video(
                    state, start_frame_idx=checkpoint_local_idx,
                    max_frame_num_to_track=max_num, reverse=reverse):
                mask = (masks[0] > 0).cpu().numpy().squeeze()
                if mask.sum() == 0:
                    consecutive_empty += 1
                    consecutive_static = 0
                    prev_centroid = None
                    if consecutive_empty >= MAX_CONSECUTIVE_EMPTY:
                        break
                else:
                    consecutive_empty = 0
                    centroid = np.argwhere(mask).mean(axis=0)
                    if prev_centroid is not None and \
                            np.linalg.norm(centroid - prev_centroid) < static_threshold_px:
                        consecutive_static += 1
                        if consecutive_static >= MAX_CONSECUTIVE_STATIC:
                            for stuck_idx in frame_order[-consecutive_static:]:
                                results.pop(stuck_idx, None)
                            break
                    else:
                        consecutive_static = 0
                    prev_centroid = centroid
                results[frame_idx] = mask
                frame_order.append(frame_idx)
    return results


def combine_checkpoint_masks(per_checkpoint_results, n_seg_frames):
    """Majority vote per frame across whichever checkpoints reached it.

    Returns (combined: {local_idx: bool_mask}, diagnostics: [(local_idx, n_reached, min_iou)]).
    """
    combined = {}
    diagnostics = []
    for local_idx in range(n_seg_frames):
        masks = [r[local_idx] for r in per_checkpoint_results if local_idx in r and r[local_idx].sum() > 0]
        n_reached = len(masks)
        if n_reached == 0:
            diagnostics.append((local_idx, 0, float('nan')))
            continue
        if n_reached == 1:
            combined[local_idx] = masks[0]
            diagnostics.append((local_idx, 1, float('nan')))
            continue

        vote = np.zeros(masks[0].shape, dtype=np.int32)
        for m in masks:
            vote += m.astype(np.int32)
        combined[local_idx] = vote > (n_reached / 2)

        ious = []
        for a, b in itertools.combinations(masks, 2):
            inter = np.logical_and(a, b).sum()
            union = np.logical_or(a, b).sum()
            ious.append(inter / union if union else 1.0)
        diagnostics.append((local_idx, n_reached, min(ious)))
    return combined, diagnostics


def combine_checkpoint_masks_union_gt_outlier(per_checkpoint_results, n_seg_frames, bbs, start,
                                              img_w, img_h, box_dilate_px=3, min_width_px=4):
    """TEMPORARY alternate combination strategy for comparison against the majority-vote
    default: union of all available masks per frame (maximizes recall/coverage instead of the
    default's intersection-like behavior, which trades recall for precision) - then clip to the
    GT box (dilated a few px), since we actually have ground truth for every frame in these
    labeled segments (that's what seeds the checkpoints in the first place) - a much stronger
    reference than a statistic like "median of 2 masks" would be at this sample size. Any mask
    pixel outside the dilated box is wrong by definition, so this directly removes drift-onto-
    background and stuck-tracker artifacts (a frozen mask falls out of the box within a few
    frames, since the person - and so the box - is always in motion in this dataset), and is a
    strictly tighter, more directly-justified version of what an earlier centroid-distance-based
    filter was only approximating (removed - this supersedes it, not just tightens it further).

    Also rejects components narrower than min_width_px (bounding-box width, not area) within the
    clipped region - clipping alone doesn't catch a thin artifact (e.g. a trunk edge one
    checkpoint's mask keeps including, 1-3px wide even where tall) that happens to sit inside
    the box; a real person fragment - even a partial one, occluded by branches - has
    meaningfully more width than that.

    Returns (combined, diagnostics) with the same shape as combine_checkpoint_masks.
    """
    combined = {}
    diagnostics = []
    for local_idx in range(n_seg_frames):
        masks = [r[local_idx] for r in per_checkpoint_results if local_idx in r and r[local_idx].sum() > 0]
        n_reached = len(masks)
        if n_reached == 0:
            diagnostics.append((local_idx, 0, float('nan')))
            continue

        union = np.zeros(masks[0].shape, dtype=bool)
        for m in masks:
            union |= m

        raw_idx = start + local_idx
        gt_list = bbs.get(raw_idx)
        if gt_list and gt_list[0].x >= 0:
            bb = gt_list[0]
            nx0, ny0, nx1, ny1 = gt_to_native(bb, img_w, img_h)
            x0 = max(0, int(nx0) - box_dilate_px)
            y0 = max(0, int(ny0) - box_dilate_px)
            x1 = min(img_w, int(nx1) + box_dilate_px)
            y1 = min(img_h, int(ny1) + box_dilate_px)
            clipped = np.zeros_like(union)
            clipped[y0:y1, x0:x1] = union[y0:y1, x0:x1]

            n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clipped.astype(np.uint8))
            keep = np.zeros_like(clipped)
            for lbl in range(1, n_labels):  # 0 is background
                if stats[lbl, cv2.CC_STAT_WIDTH] >= min_width_px:
                    keep |= (labels == lbl)
            combined[local_idx] = keep
        else:
            combined[local_idx] = union  # no GT available - trust the union as-is

        if n_reached >= 2:
            ious = []
            for a, b in itertools.combinations(masks, 2):
                inter = np.logical_and(a, b).sum()
                u = np.logical_or(a, b).sum()
                ious.append(inter / u if u else 1.0)
            diagnostics.append((local_idx, n_reached, min(ious)))
        else:
            diagnostics.append((local_idx, n_reached, float('nan')))
    return combined, diagnostics


def process_segment(predictor, seq_dir, bbs, start, end, seg_idx, out_dir_frames, device,
                    clear_regions, combine_method='majority'):
    n_seg_frames = end - start + 1
    seq_name = os.path.basename(seq_dir).removesuffix('_gt')
    native_dir = os.path.join(NATIVE_DIR, seq_name)
    frame_dir = os.path.join(out_dir_frames, f'seg{seg_idx}_frames')
    stage_frames(seq_dir, start, end, frame_dir,
                src_path_fn=lambda raw_idx: os.path.join(native_dir, f'{raw_idx:05d}.jpg'))
    img_h, img_w = cv2.imread(os.path.join(native_dir, f'{start:05d}.jpg'), 0).shape

    # clear_regions are curated in 224-space (see nfo_visibility.py); checkpoint *selection* is
    # resolution-independent (normalized GT position vs. those regions), only prompting/masking
    # below runs at native resolution - so this one call still needs the 224 width, not img_w.
    img_w_224 = cv2.imread(os.path.join(seq_dir, f'{start:05d}_or.jpg'), 0).shape[1]
    geo_raw = geometric_checkpoints(bbs, start, end, clear_regions, img_w_224)
    if geo_raw:
        checkpoints = sorted(idx - start for idx in geo_raw)
        print(f'  segment {seg_idx}: {len(checkpoints)} geometric checkpoint(s) at local {checkpoints}')
    else:
        checkpoints = [n_seg_frames // 2]
        print(f'  segment {seg_idx}: no confirmed-clear frame found, falling back to naive '
              f'middle at local {checkpoints[0]}')

    # STATIC_THRESHOLD_PX was calibrated against real GT motion (1.4-1.7px/frame) at 224-space
    # resolution; scale it up to native pixels so it stays below real motion here too.
    static_threshold_px = STATIC_THRESHOLD_PX * (img_w / OUT_SIZE)

    bounds = compute_bounds(checkpoints)
    per_checkpoint_results = []
    for cp_local_idx in checkpoints:
        raw_idx = start + cp_local_idx
        point, box = point_and_box_from_gt(bbs, raw_idx, img_w, img_h)
        per_checkpoint_results.append(
            propagate_one_checkpoint(predictor, frame_dir, cp_local_idx, point, box, device,
                                     static_threshold_px=static_threshold_px,
                                     **bounds[cp_local_idx]))

    if combine_method == 'union_gt_outlier':
        # box_dilate_px/min_width_px defaults were also calibrated at 224-space resolution -
        # scale them the same way as static_threshold_px above.
        res_scale = img_w / OUT_SIZE
        combined, diagnostics = combine_checkpoint_masks_union_gt_outlier(
            per_checkpoint_results, n_seg_frames, bbs, start, img_w, img_h,
            box_dilate_px=round(3 * res_scale), min_width_px=round(MIN_WIDTH_224 * res_scale))
    else:
        combined, diagnostics = combine_checkpoint_masks(per_checkpoint_results, n_seg_frames)

    for local_idx, mask in combined.items():
        raw_idx = start + local_idx
        if NATIVE_ONLY:   # same mask, before the 224 downscale; the 224 files are left untouched
            cv2.imwrite(os.path.join(seq_dir, f'{raw_idx:05d}_{NATIVE_TAG}.png'), (mask > 0).astype(np.uint8) * 255)
            continue
        out_path = os.path.join(seq_dir, f'{raw_idx:05d}_{OUT_TAG}.png')
        mask_224, _ = scale_and_pad_img_to_square(
            (mask * 255).astype(np.uint8), BoundingBox(0, 0, 0, 0), OUT_SIZE)
        cv2.imwrite(out_path, mask_224)

    return diagnostics


def extend_segment_edge(predictor, seq_dir, bbs, start, end, seg_idx, side, ext_boxes,
                        out_dir_frames, device, box_dilate_frac=0.1, min_width_px=4):
    """SAM2 masks for the frames in ext_boxes (see extrapolate_edge_boxes), written as
    *_{EXT_TAG}.png. Seeded with the REAL GT box at the segment's own edge frame and propagated
    outward only, so the prompt is still ground truth; each propagated mask is then clipped to
    that frame's extrapolated box (dilated by box_dilate_frac of its size, since an extrapolated
    box is less certain than a GT one), clamped to the image. Returns [(raw_idx, n_px)]."""
    if not ext_boxes:
        return []
    seq_name = os.path.basename(seq_dir).removesuffix('_gt')
    native_dir = os.path.join(NATIVE_DIR, seq_name)
    first, last = (start, max(ext_boxes)) if side == 'after' else (min(ext_boxes), end)
    edge = end if side == 'after' else start
    frame_dir = os.path.join(out_dir_frames, f'seg{seg_idx}_{side}_ext_frames')
    stage_frames(seq_dir, first, last, frame_dir,
                 src_path_fn=lambda raw_idx: os.path.join(native_dir, f'{raw_idx:05d}.jpg'))
    img_h, img_w = cv2.imread(os.path.join(native_dir, f'{edge:05d}.jpg'), 0).shape
    point, box = point_and_box_from_gt(bbs, edge, img_w, img_h)
    n_ext = len(ext_boxes)
    results = propagate_one_checkpoint(
        predictor, frame_dir, edge - first, point, box, device,
        max_forward=n_ext if side == 'after' else 0, max_backward=0 if side == 'after' else n_ext,
        static_threshold_px=STATIC_THRESHOLD_PX * (img_w / OUT_SIZE))

    written = []
    for raw_idx, ebb in ext_boxes.items():
        mask = results.get(raw_idx - first)
        if mask is None:
            continue                     # propagation stopped early (empty/stuck): leave unlabelled
        x0, y0, x1, y1 = gt_to_native(ebb, img_w, img_h)
        dx, dy = box_dilate_frac * (x1 - x0), box_dilate_frac * (y1 - y0)
        x0, y0 = max(0, int(x0 - dx)), max(0, int(y0 - dy))
        x1, y1 = min(img_w, int(x1 + dx)), min(img_h, int(y1 + dy))
        clipped = np.zeros_like(mask)
        clipped[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(clipped.astype(np.uint8))
        keep = np.zeros_like(clipped)
        for lbl in range(1, n_lab):
            if stats[lbl, cv2.CC_STAT_WIDTH] >= round(min_width_px * img_w / OUT_SIZE):
                keep |= labels == lbl
        if NATIVE_ONLY:   # same mask before the 224 downscale; the 224 *_ext files are left untouched
            cv2.imwrite(os.path.join(seq_dir, f'{raw_idx:05d}_{EXT_TAG}_native.png'), (keep > 0).astype(np.uint8) * 255)
        else:
            mask_224, _ = scale_and_pad_img_to_square((keep * 255).astype(np.uint8),
                                                      BoundingBox(0, 0, 0, 0), OUT_SIZE)
            cv2.imwrite(os.path.join(seq_dir, f'{raw_idx:05d}_{EXT_TAG}.png'), mask_224)
        written.append((raw_idx, int(keep.sum())))
    return written


def main():
    global NATIVE_ONLY, MIN_WIDTH_224, NATIVE_TAG
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', required=True, help='e.g. seq1')
    parser.add_argument('--model-id', default='facebook/sam2.1-hiera-large')
    parser.add_argument('--tmp-dir', default='tracking/sam2_pseudo_mask_tmp',
                        help='scratch space for staged per-segment frame symlinks')
    parser.add_argument('--segment-idx', type=int, default=None,
                        help='only process this one segment instead of the whole sequence')
    parser.add_argument('--combine-method', choices=['majority', 'union_gt_outlier'],
                        default='union_gt_outlier',
                        help='union_gt_outlier: production default - union of masks, GT-box-'
                             'anchored outlier rejection (more coverage, trades on trusting '
                             'GT-anchored connected components). majority: simpler intersection-'
                             'like agreement, kept for comparison - high precision, sparse '
                             'coverage')
    parser.add_argument('--extend-edges', action='store_true',
                        help=f'also segment the frames just outside each GT segment (person still '
                             f'entering/leaving frame, unannotated) with extrapolated boxes, written '
                             f'as *_{EXT_TAG}.png. Not ground truth - never evaluate against these.')
    parser.add_argument('--extend-only', action='store_true',
                        help='skip the main per-segment pass, only run --extend-edges (for adding '
                             'extensions to masks that already exist)')
    parser.add_argument('--native-only', action='store_true',
                        help=f'write only native 800x600 masks (no downscale): *_{NATIVE_TAG}.png for the main pass, '
                             f'*_{EXT_TAG}_native.png for --extend-edges/--extend-only; the 224 files are not touched')
    parser.add_argument('--min-width-scale', type=float, default=4,
                        help='union_gt_outlier thin-component filter width in 224-space px (native: x800/224); '
                             '0 = off. Use with --native-tag so the production SAM2-ceiling is not overwritten')
    parser.add_argument('--native-tag', default=NATIVE_TAG, help='file tag for --native-only main-pass masks')
    args = parser.parse_args()
    NATIVE_ONLY = args.native_only
    MIN_WIDTH_224, NATIVE_TAG = args.min_width_scale, args.native_tag
    if args.extend_only:
        args.extend_edges = True

    seq_dir = os.path.join(IN_DIR, f'{args.seq}_gt')
    bbs = parse_bbs(os.path.join(seq_dir, 'groundtruth.txt'))
    n_frames = max(bbs.keys()) + 1
    img_h, img_w = cv2.imread(os.path.join(seq_dir, '00000_or.jpg'), 0).shape
    all_segments = find_segments(bbs)
    if args.segment_idx is not None:
        # keep the real segment index for naming (staging dir, diagnostics rows) - using an
        # enumerate-based index here instead would make every --segment-idx call for the same
        # sequence write to the SAME staging directory (e.g. always "seg0_frames"), causing
        # concurrent SLURM tasks for different segments of the same sequence to race each
        # other's stage_frames() rmtree+repopulate - this caused 9/32 tasks to fail outright
        # in the first full run (real symptom: FileNotFoundError reading a frame that a
        # different, concurrently-running task's directory reset had just deleted)
        indexed_segments = [(args.segment_idx, all_segments[args.segment_idx])]
        print(f'{args.seq} segment {args.segment_idx}: frames {all_segments[args.segment_idx]}')
    else:
        indexed_segments = list(enumerate(all_segments))
        print(f'{args.seq}: {len(all_segments)} continuously-visible segments, '
              f'lengths {[e - s + 1 for s, e in all_segments]}')

    clear_regions = default_clear_regions(seq_dir, bbs, n_frames, img_h, img_w)
    print(f'{args.seq}: clear regions {clear_regions}')

    from sam2.sam2_video_predictor import SAM2VideoPredictor
    predictor = SAM2VideoPredictor.from_pretrained(args.model_id)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    out_dir_frames = os.path.join(args.tmp_dir, args.seq)
    suffix = f'_seg{args.segment_idx}' if args.segment_idx is not None else ''
    csv_path = f'{args.seq}{suffix}_pseudo_mask_diagnostics.csv'
    with open(csv_path, 'w') as f:
        f.write('segment_idx,local_idx,raw_idx,n_checkpoints_reached,min_pairwise_iou\n')
        for seg_idx, (start, end) in indexed_segments:
            if args.extend_edges:
                # extensions never enter a neighbour; a gap is split at its midpoint so the
                # after-extension of one segment and the before-extension of the next can't
                # both claim (and overwrite) the same frame
                prev_end = all_segments[seg_idx - 1][1] if seg_idx > 0 else -1
                next_start = all_segments[seg_idx + 1][0] if seg_idx + 1 < len(all_segments) else n_frames
                for side, lo, hi in (('before', (prev_end + start) // 2 + 1, n_frames - 1),
                                     ('after', 0, (end + next_start) // 2)):
                    ext = extrapolate_edge_boxes(bbs, start, end, side, lo=lo, hi=hi)
                    written = extend_segment_edge(predictor, seq_dir, bbs, start, end, seg_idx,
                                                  side, ext, out_dir_frames, device)
                    print(f'  segment {seg_idx} {side}: {len(written)}/{len(ext)} extension frames '
                          f'written as *_{EXT_TAG}.png')
            if args.extend_only:
                continue
            diagnostics = process_segment(predictor, seq_dir, bbs, start, end, seg_idx,
                                          out_dir_frames, device, clear_regions,
                                          combine_method=args.combine_method)
            for local_idx, n_reached, min_iou in diagnostics:
                f.write(f'{seg_idx},{local_idx},{start + local_idx},{n_reached},{min_iou}\n')

            n_zero = sum(1 for _, n, _ in diagnostics if n == 0)
            print(f'  segment {seg_idx}: {n_zero}/{len(diagnostics)} frames unlabeled '
                  f'({100 * n_zero / len(diagnostics):.1f}%)')

    print(f'wrote diagnostics to {csv_path}')


if __name__ == '__main__':
    main()
