"""SAM 3 (facebook/sam3, base checkpoint, not fine-tuned) as a video baseline on the NFO clips (2026-12-03, user: SAM 3 on
the NFO side, with a 'person' text prompt too). Same protocol as baselines/run_sam2_video.py (B0/T1): native 800x600
frames staged as <i>.jpg, prompt on frame 0 only, strictly forward propagation, masks/<arm><NFO_TAG>/<trial>.npz with
the same keys (masks, frames, sec_per_frame, peak_mem_gb).
Two arms:
  sam3     instance prompt = B0's prompt: the t0 GT box (SAM 2 box-as-points, labels 2/3) + point p* (label 1) on obj 0.
           No text and no box exemplar, so SAM 3's detector adds no tracks (allow_new_detections is False:
           sam3/model/sam3_video_inference.py, propagate_in_video): the SAM 3 tracker alone, same information as B0/T1.
  sam3txt  text prompt 'person' on frame 0 (concept prompt: detector + tracker, new tracks allowed); the mask per frame is
           the union of all tracked objects. Uses no GT at all (no box, no point); NFO clips hold one person.
SAM 3's own output thresholds and hole filling stay at their defaults. SAM 3 runs bf16 autocast internally: Ampere+.
API read from facebookresearch/sam3 main (sam3_base_predictor.py handle_request/add_prompt; sam3_video_inference.py
add_prompt: points need obj_id and no text/box). Contamination: none known for NFO.
    python -m benchmark.nfo_vos.baselines.run_sam3_video --method sam3|sam3txt [--trial-index N] [--limit N]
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
TEXT = 'person'


def tracker_prompt(box, pt, W, H):
    """t0 box xyxy + point (native px) -> SAM 3 tracker points in [0, 1] and labels (box corners 2/3, positive click 1),
    the encoding SAM 2's add_new_points_or_box uses for box + point."""
    x1, y1, x2, y2 = box
    return np.array([[x1 / W, y1 / H], [x2 / W, y2 / H], [pt[0] / W, pt[1] / H]], np.float32), [2, 3, 1]


def union_mask(outputs, H, W):
    m = outputs['out_binary_masks']
    m = np.asarray(m.cpu() if hasattr(m, 'cpu') else m).reshape(-1, H, W)
    return m.any(0)


def run_trial(pred, trial, method, max_frames=None):
    frames = trial['frames'][:max_frames] if max_frames else trial['frames']
    stage = tempfile.mkdtemp(prefix='nfo_sam3_', dir=os.environ.get('TMPDIR'))
    try:
        for i, k in enumerate(frames):
            os.symlink(os.path.abspath(f"{NATIVE_DIR}/{trial['seq']}/{k:05d}.jpg"), os.path.join(stage, f'{i}.jpg'))
        H, W = 600, 800
        torch.cuda.reset_peak_memory_stats()
        sid = pred.handle_request(dict(type='start_session', resource_path=stage))['session_id']
        if method == 'sam3':
            pts, lab = tracker_prompt(trial['box_native'], trial['point_native'], W, H)
            pred.handle_request(dict(type='add_prompt', session_id=sid, frame_index=0, points=pts.tolist(),
                                     point_labels=lab, obj_id=0))
        else:
            pred.handle_request(dict(type='add_prompt', session_id=sid, frame_index=0, text=TEXT))
        masks, nobj = np.zeros((len(frames), H, W), bool), np.zeros(len(frames), int)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for r in pred.handle_stream_request(dict(type='propagate_in_video', session_id=sid,
                                                 propagation_direction='forward', start_frame_index=0)):
            o, f = r['outputs'], r['frame_index']
            masks[f] = union_mask(o, H, W); nobj[f] = len(np.asarray(o['out_obj_ids']).ravel())
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / len(frames)
        pred.handle_request(dict(type='close_session', session_id=sid))
        return dict(masks=masks, frames=np.array(frames), sec_per_frame=dt, n_obj=nobj,
                    peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    finally:
        shutil.rmtree(stage)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=('sam3', 'sam3txt'), required=True)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--max-frames', type=int, default=None, help='smoke test: first N frames only, not saved')
    p.add_argument('--force', action='store_true')
    p.add_argument('--trial-index', type=int, default=None)
    a = p.parse_args()
    from sam3.model_builder import build_sam3_video_predictor
    pred = build_sam3_video_predictor(checkpoint_path=os.environ.get('SAM3_CKPT') or None)
    name = a.method + os.environ.get('NFO_TAG', '-c2')
    out_dir = os.path.join(CACHE, name); os.makedirs(out_dir, exist_ok=True)
    ok = [t for t in json.load(open(TRIALS)) if t['admissible']]
    for t in (ok[a.trial_index:a.trial_index + 1] if a.trial_index is not None else ok[:a.limit]):
        path = os.path.join(out_dir, f"{t['id']}.npz")
        if os.path.exists(path) and not a.force and not a.max_frames:
            continue
        r = run_trial(pred, t, a.method, a.max_frames)
        if not a.max_frames:
            np.savez_compressed(path, **r)
        print(f"{name} {t['id']}: {len(r['frames'])} frames, {r['sec_per_frame'] * 1000:.0f} ms/frame, peak "
              f"{r['peak_mem_gb']:.2f} GB, objects/frame max {r['n_obj'].max()}, empty frames {(~r['masks'].any((1, 2))).sum()}, "
              f"area t0 {r['masks'][0].sum()} last {r['masks'][-1].sum()}", flush=True)


if __name__ == '__main__':
    main()
