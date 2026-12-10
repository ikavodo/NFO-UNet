"""SAM 3 (facebook/sam3, base checkpoint, not fine-tuned) as a video baseline on the NFO clips (2026-12-03, user: SAM 3 on
the NFO side, 'person' text prompt). Same protocol as baselines/run_sam2_video.py (B0/T1): native 800x600
frames staged as <i>.jpg, prompt on frame 0 only, strictly forward propagation, masks/<arm><NFO_TAG>/<trial>.npz with
the same keys (masks, frames, sec_per_frame, peak_mem_gb).
Arm sam3box (SAM3_MODE=box, 2026-12-04, user: equal information): B0's t0 GT box + point p* to SAM 3's tracker.
Arm sam3: text prompt 'person' on frame 0 and nothing else (user, 2026-12-03: the concept prompt is what SAM 3 is
for, so it gets no box or point). Detector + tracker, new tracks allowed; the mask per frame is the union of all tracked
objects (NFO clips hold one person). Unlike B0/T1/Layer-SAM it sees no t0 GT box: a deployment-realistic arm, not an
equal-information one.
Arm sam3boxtrk (SAM3_MODE=box SAM3_TRK=1, 2026-12-10, user): sam3box + the kernel tracker's box + centre point on every
frame after t0 (masks/trkbox/<trial>.npz 'boxes', the same boxes as b0trk), injected into the mask decoder of SAM 3's
tracker on non-conditioning frames; memory works as usual. Port of run_sam2_video.install_trk_prompts (arm b0trk):
Sam3TrackerBase.track_step / _forward_sam_heads have SAM 2's structure (facebookresearch/sam3 931158e,
sam3/model/sam3_tracker_base.py:217, :929). The meta report's kill test: does SAM 3 + our tracker reach Layer-SAM?
SAM 3's own output thresholds and hole filling stay at their defaults. SAM 3 runs bf16 autocast internally: Ampere+.
API read from facebookresearch/sam3 main (sam3_base_predictor.py handle_request/add_prompt/propagate_in_video). Contamination: none known for NFO.
    python -m benchmark.nfo_vos.baselines.run_sam3_video [--trial-index N] [--limit N]
"""
import argparse
import json
import os
import shutil
import tempfile
import time

import numpy as np
import torch

NATIVE_DIR = 'data/nfo_final/nfo_final'
RUN = os.environ.get('NFO_RUN', 'fullpass')
TRIALS = f'results/benchmark/{RUN}/trials.json'
CACHE = f'results/benchmark/{RUN}/masks'
TEXT = os.environ.get('SAM3_TEXT', 'person')   # override only for the pipeline's positive control (e.g. 'tree' on the same clip)
MODE = os.environ.get('SAM3_MODE', 'text')     # text: concept prompt only (arm sam3); box: B0's t0 GT box + point p* (arm sam3box)
TRK = os.environ.get('SAM3_TRK') == '1'        # with MODE=box: tracker box + point on every frame after t0 (arm sam3boxtrk)


def install_trk_prompts(tracker, boxes, size=(800, 600)):
    """Per-frame tracker box (corners, labels 2/3) + centre (label 1) into the decoder of non-conditioning frames, in SAM 3's
    absolute input-pixel coordinates (tracker.image_size, 1008). Instance attributes shadow the methods, so the original
    track_step's internal self._forward_sam_heads call reaches the hook. Returns uninstall(); uninstall.hit = prompted frames."""
    orig_track, orig_heads = tracker.track_step, tracker._forward_sam_heads
    s = np.array([tracker.image_size / size[0], tracker.image_size / size[1]] * 2, np.float32)
    state = {'hit': set()}

    def track_step(frame_idx, *a, **k):
        state['t'] = frame_idx
        return orig_track(frame_idx, *a, **k)

    def heads(backbone_features, point_inputs=None, mask_inputs=None, high_res_features=None, multimask_output=False, **k):
        t = state.get('t', 0)
        if point_inputs is None and mask_inputs is None and 0 < t < len(boxes):
            b = boxes[t] * s
            pts = np.array([[b[0], b[1]], [b[2], b[3]], [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]], np.float32)
            B, dev = backbone_features.shape[0], backbone_features.device
            point_inputs = {'point_coords': torch.as_tensor(pts, device=dev)[None].expand(B, -1, -1),
                            'point_labels': torch.tensor([[2, 3, 1]], device=dev, dtype=torch.int32).expand(B, -1)}
            multimask_output = False
            state['hit'].add(t)
        return orig_heads(backbone_features, point_inputs=point_inputs, mask_inputs=mask_inputs,
                          high_res_features=high_res_features, multimask_output=multimask_output, **k)

    tracker.track_step, tracker._forward_sam_heads = track_step, heads

    def uninstall():
        del tracker.track_step, tracker._forward_sam_heads    # drop the instance attributes: class methods again
    uninstall.hit = state['hit']
    return uninstall


def box_point_prompt(trial, H=600, W=800):
    """B0's prompt for SAM 3's tracker (points mode: no text, no detector, obj_id 1). The box enters as its two corners
    with labels 2 / 3, SAM 2's own box encoding (sam2 add_new_points_or_box), then p* with label 1; relative coordinates."""
    x0, y0, x1, y1 = trial['box_native']; px, py = trial['point_native']
    pts = [[x0 / W, y0 / H], [x1 / W, y1 / H], [px / W, py / H]]
    return dict(points=pts, point_labels=[2, 3, 1], obj_id=1)


def union_mask(outputs, H, W):
    m = outputs['out_binary_masks']
    m = np.asarray(m.cpu() if hasattr(m, 'cpu') else m).reshape(-1, H, W)
    return m.any(0)


def run_trial(pred, trial, max_frames=None, trk_boxes=None):
    frames = trial['frames'][:max_frames] if max_frames else trial['frames']
    uninstall = install_trk_prompts(pred.model.tracker, trk_boxes) if trk_boxes is not None else None
    stage = tempfile.mkdtemp(prefix='nfo_sam3_', dir=os.environ.get('TMPDIR'))
    try:
        for i, k in enumerate(frames):
            os.symlink(os.path.abspath(f"{NATIVE_DIR}/{trial['seq']}/{k:05d}.jpg"), os.path.join(stage, f'{i}.jpg'))
        H, W = 600, 800
        torch.cuda.reset_peak_memory_stats()
        sid = pred.handle_request(dict(type='start_session', resource_path=stage))['session_id']
        prompt = dict(text=TEXT) if MODE == 'text' else box_point_prompt(trial)
        pred.handle_request(dict(type='add_prompt', session_id=sid, frame_index=0, **prompt))
        masks, nobj = np.zeros((len(frames), H, W), bool), np.zeros(len(frames), int)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for r in pred.handle_stream_request(dict(type='propagate_in_video', session_id=sid,
                                                 propagation_direction='forward', start_frame_index=0)):
            o, f = r['outputs'], r['frame_index']
            masks[f] = union_mask(o, H, W); nobj[f] = len(np.asarray(o['out_obj_ids']).ravel())
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / len(frames)
        pred.handle_request(dict(type='close_session', session_id=sid))
        if uninstall is not None:                   # the hook must have prompted every frame after t0
            missing = sorted(set(range(1, len(frames))) - uninstall.hit)
            assert not missing, f'tracker prompts missing on {len(missing)} frames, e.g. {missing[:5]}'
        return dict(masks=masks, frames=np.array(frames), sec_per_frame=dt, n_obj=nobj,
                    peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    finally:
        shutil.rmtree(stage)
        if uninstall is not None:
            uninstall()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--max-frames', type=int, default=None, help='smoke test: first N frames only, not saved')
    p.add_argument('--force', action='store_true')
    p.add_argument('--trial-index', type=int, default=None)
    a = p.parse_args()
    from sam3.model_builder import build_sam3_video_predictor
    pred = build_sam3_video_predictor(checkpoint_path=os.environ.get('SAM3_CKPT') or None)
    assert not TRK or MODE == 'box', 'SAM3_TRK=1 needs SAM3_MODE=box (equal information with b0trk)'
    name = ('sam3' if MODE == 'text' else 'sam3box') + ('trk' if TRK else '') + os.environ.get('NFO_TAG', '-c2')
    out_dir = os.path.join(CACHE, name); os.makedirs(out_dir, exist_ok=True)
    ok = [t for t in json.load(open(TRIALS)) if t['admissible']]
    for t in (ok[a.trial_index:a.trial_index + 1] if a.trial_index is not None else ok[:a.limit]):
        path = os.path.join(out_dir, f"{t['id']}.npz")
        if os.path.exists(path) and not a.force and not a.max_frames:
            continue
        boxes = np.load(os.path.join(CACHE, 'trkbox', f"{t['id']}.npz"))['boxes'] if TRK else None
        r = run_trial(pred, t, a.max_frames, trk_boxes=boxes)
        if not a.max_frames:
            np.savez_compressed(path, **r)
        print(f"{name} {t['id']}: {len(r['frames'])} frames, {r['sec_per_frame'] * 1000:.0f} ms/frame, peak "
              f"{r['peak_mem_gb']:.2f} GB, objects/frame max {r['n_obj'].max()}, empty frames {(~r['masks'].any((1, 2))).sum()}, "
              f"area t0 {r['masks'][0].sum()} last {r['masks'][-1].sum()}", flush=True)


if __name__ == '__main__':
    main()
