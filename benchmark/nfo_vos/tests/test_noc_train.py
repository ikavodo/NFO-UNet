"""Retrained no-integral control (2026-12-03): NOC_TRAIN=1 gives every training target C := B, a := 0, exactly the input
the inference -noC path builds (inference.masks_from_arrays: C := Bf, mass := 0), so train and test see the same inputs."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def test_noc_train_inputs_are_empty_scene_and_zero_mass(monkeypatch):
    from benchmark.nfo_vos.adapter import fusion_data as FD
    from benchmark.nfo_vos.adapter.fusion_adapter import image_predictor
    pred, rng = image_predictor(), np.random.default_rng(0)
    raw = FD.clip_raw(FD.specs('val')[0], rng)
    raw['modes'][:] = 0                                            # every target would normally get its integral
    monkeypatch.setattr(FD, 'NOC_TRAIN', True)
    with torch.no_grad():
        f, meta = FD.build(pred, raw, max_targets=4, rng=np.random.default_rng(1))
    assert float(f['a'].abs().max()) == 0
    for l in ('16', '8', '4'):
        assert torch.equal(f[f'C{l}'], f[f'B{l}'].expand_as(f[f'C{l}']))    # the empty scene's own features
