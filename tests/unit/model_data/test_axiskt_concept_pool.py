"""CIAM latest-state pooling, prefix causality and optional residuals."""

import pytest
import torch

from model.AxisKT.AxisKT_model import AxisKT, _concept_pool


def _batch():
    q = torch.tensor([[0, 1, 2, 1, 3]])
    r = torch.tensor([[1, 0, 1, 1, 0]])
    times = torch.arange(5, dtype=torch.float64).view(1, -1)
    mask = torch.ones(1, 5, dtype=torch.bool)
    skills = torch.tensor([[[0, 4], [1, 2], [2, 4], [1, 2], [3, 4]]])
    return q, r, times, mask, skills, skills.ne(4)


def _model(mode="none", **kwargs):
    return AxisKT(
        {"num_questions": 10, "num_skills": 4},
        hidden_dim=8,
        n_blocks=1,
        max_gap_bins=4,
        question_embed_dim=0,
        concept_pool=mode,
        **kwargs,
    ).eval()


@pytest.mark.parametrize("mode", ["mean", "sum", "sqrt", "bounded", "gain", "rate"])
def test_latest_state_matches_explicit_bank(mode):
    # KC 0 at steps 0 and 2, KC 1 at steps 2 and 3. Step 1 is padding.
    pos = torch.tensor([[0, 2, 2, 3, 0], [1, 1, 1, 1, 1]])
    valid = torch.tensor([[True] * 4 + [False], [False] * 5])
    same = torch.tensor([[False, True, False, True, False], [False] * 5])
    states = torch.randn(2, 5, 8, requires_grad=True)
    init = torch.randn(2, 8)
    pre = torch.stack([init[0], states[0, 0], init[1], states[0, 2], init[0]])
    pre = pre.unsqueeze(0).expand(2, -1, -1)
    actual = _concept_pool(pre, states, valid, same, pos, 4, mode)
    expected = []
    for t, indices in enumerate([[0], [0], [1, 2], [1, 3]]):
        bank = states[0, indices]
        if mode in ("gain", "rate"):
            bank = bank - init[: len(bank)]
        if mode == "bounded":
            bank = bank.tanh()
        divisor = {
            "sum": 1,
            "gain": len(bank) ** 0.5,
            "sqrt": len(bank) ** 0.5,
            "rate": [1, 1, 3, 4][t],
        }.get(mode, len(bank))
        expected.append(bank.sum(0) / divisor)
    expected = torch.stack(expected)
    torch.testing.assert_close(actual[0], expected)
    assert not actual[1].any()
    proj = torch.nn.Linear(8, 1, bias=False)
    scalar = _concept_pool(pre, states, valid, same, pos, 4, mode, proj)
    torch.testing.assert_close(scalar, proj(actual))
    grad = torch.autograd.grad(actual.sum(), states, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), states)[0])


@pytest.mark.parametrize(
    "mode", ["sum", "mean", "linear_rate", "linear_mean", "bounded"]
)
def test_summary_does_not_see_target_response_or_time(mode):
    torch.manual_seed(42)
    model = _model(mode, use_global=False)
    torch.nn.init.normal_(model.local_write.weight)
    if model.concept_proj is not None:
        torch.nn.init.normal_(model.concept_proj.weight)
    batch = _batch()
    logits = model(*batch)
    assert torch.isfinite(logits).all() and logits[0, -1] == 0
    q, r, times, *rest = batch
    changed = r.clone()
    changed[:, 2:] = 1 - changed[:, 2:]
    other = model(q, changed, times, *rest)
    torch.testing.assert_close(logits[:, :2], other[:, :2])
    assert not torch.equal(logits[:, 2:4], other[:, 2:4])
    later = times.clone()
    later[:, 2:] += 500
    torch.testing.assert_close(logits[:, :2], model(q, r, later, *rest)[:, :2])
    logits.sum().backward()
    assert torch.isfinite(model.local_write.weight.grad).all()


def test_optional_head_and_baseline():
    base = _model()
    assert base.concept_head is None and base.concept_proj is None
    model = _model("linear_mean")
    assert set(model.state_dict()) - set(base.state_dict()) == {"concept_proj.weight"}
    model.load_state_dict(base.state_dict(), strict=False)
    torch.testing.assert_close(model(*_batch()), base(*_batch()))
    assert torch.isfinite(_model(use_local=False)(*_batch())).all()
    with pytest.raises(ValueError):
        _model("mean", use_local=False)
    with pytest.raises(ValueError):
        _model("invalid")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA inference")
@pytest.mark.parametrize("hidden", [32, 67, 128])
def test_fused_linear_mean_matches_reference(hidden):
    from model.AxisKT.packed_readout import fused_concept_mean

    torch.manual_seed(42)
    shape = (3, 305)
    pre = torch.randn(*shape, hidden, device="cuda")
    write = torch.randn_like(pre)
    table = torch.rand(8, hidden, device="cuda")
    codes = torch.randint(8, shape, device="cuda")
    valid = torch.rand(*shape, device="cuda") > 0.3
    valid[1] = False
    same = (torch.rand(*shape, device="cuda") > 0.5) & valid
    pos = torch.randint(200, shape, device="cuda")
    proj = torch.nn.Linear(hidden, 1, bias=False).cuda()
    expected = _concept_pool(
        pre, pre * table[codes] + write, valid, same, pos, 200, "mean", proj
    )
    actual = fused_concept_mean(
        pre, write, table, codes, same, valid, pos, proj.weight, 200
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
