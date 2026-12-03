"""Thread 3 (plan 2026-12-03-ape-layer-sam, Task 1): amodal head g trained on the FROZEN pixel adapter pf."""
import numpy as np
import pytest
import torch

CKPT = 'results/benchmark/rr/layers_fusion_adapter/token_seed0/fusion_it200.pt'
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def test_am_loss_full_uses_unit_weights_and_no_omega_skip():
    from benchmark.nfo_vos.adapter import fusion_adapter as FA
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 256, 256)
    S = (torch.rand(2, 256, 256) > 0.7).float()                              # build() gives soft float S
    f = {'S': S, 'Om4': torch.zeros(2, 1, 256, 256)}       # Ω empty: the Ω-weighted loss would skip
    head = lambda o: logits
    assert FA.am_loss(head, None, f, full=False) is None
    got = FA.am_loss(head, None, f, full=True)
    assert got is not None and torch.allclose(got, FA.loss_fn(logits, S, torch.ones(2, 256, 256)))


@cuda
def test_frozen_net_only_am_learns():
    from benchmark.nfo_vos.adapter import fusion_adapter as FA
    from benchmark.nfo_vos.adapter.fusion_data import clip_raw, specs
    pred = FA.image_predictor()
    net = FA.Fusion().cuda(); net.init_fallback(pred.model)
    FA.freeze_net(net, CKPT)
    am = FA.AmHead().cuda()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    am0 = [p.detach().clone() for p in am.parameters()]
    opt = torch.optim.AdamW(am.parameters(), lr=3e-4)
    rng = np.random.default_rng(0)
    FA.AM_FULL = True
    loss, la = FA.train_step(pred, net, None, clip_raw(specs('val')[0], rng), rng, max_targets=4, am=am)
    (loss + la).backward(); opt.step()
    assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())
    assert any(not torch.equal(a, b) for a, b in zip(am0, am.parameters()))


@cuda
def test_g_arm_masks_shape():
    import json
    from benchmark.nfo_vos import trials as TR
    from benchmark.nfo_vos.adapter import fusion_adapter as FA
    from benchmark.nfo_vos.adapter.inference import fast_masks
    from benchmark.nfo_vos.eval.dump_arms import load_net
    pred = FA.image_predictor()
    net = load_net(pred, CKPT)
    t = dict(json.load(open(TR.OUT))[0]); t['frames'] = t['frames'][:10]
    m0, _ = fast_masks(pred, net, t)
    torch.manual_seed(0); net.am = FA.AmHead().cuda().eval()
    m, _ = fast_masks(pred, net, t)
    assert m.shape == (10, TR.NATIVE_H, TR.NATIVE_W) and m.dtype == bool
    for j in range(6):            # no history yet: g's arm = the filled tracker box (the trkbox control)
        ys, xs = np.nonzero(m[j])
        assert len(ys) and m[j].sum() == (np.ptp(ys) + 1) * (np.ptp(xs) + 1)
    assert not np.array_equal(m[6:], m0[6:])     # with history: g's mask, not the decoder's
