"""Export the 32 fullpass clips as one self-contained clips.json for the student branch (student/layer-sam).

Per clip: id, seq, start / end frame (contiguous, whole crossing from the first admissible t0 to the end of the pass),
the first-frame prompt (GT box + point in native 800x600 px; the point is the distance-transform maximum of the SAM2
pseudo-mask, trials.py:198-208) and the GT box of every frame (native px, box_metrics.gt_boxes; null if none).
The student branch never regenerates clips; this script is their provenance.

    NFO_RUN=fullpass PYTHONPATH=. python -m benchmark.nfo_vos.tools.export_clips results/benchmark/fullpass/clips.json
"""
import json
import sys

from benchmark.nfo_vos import trials as TR
from benchmark.nfo_vos.eval.box_metrics import gt_boxes


def main(out):
    clips = []
    for t in json.load(open('results/benchmark/fullpass/trials.json')):
        g = gt_boxes(t['seq'])
        fr = t['frames']
        assert fr == list(range(fr[0], fr[-1] + 1)), t['id']
        clips.append(dict(id=t['id'], seq=t['seq'], start=fr[0], end=fr[-1], box=t['box_native'], point=t['point_native'],
                          gt=[g[k].tolist() if k in g else None for k in fr]))
    n_missing = sum(b is None for c in clips for b in c['gt'])
    print(f'{len(clips)} clips, {sum(len(c["gt"]) for c in clips)} frames, {n_missing} without a GT box')
    json.dump(clips, open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1])
