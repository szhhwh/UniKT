"""Regression tests for AxisKT's causal History Mean head."""

import pytest
import torch

from model.AxisKT.AxisKT_model import (
    AxisKT,
    _causal_mean,
    _similarity_mean,
)


def _batch() -> tuple[torch.Tensor, ...]:
    questions = torch.tensor([[0, 1, 2, 1, 3]])
    responses = torch.tensor([[1, 0, 1, 1, 0]])
    times = torch.arange(5, dtype=torch.float64).view(1, -1)
    mask = torch.ones(1, 5, dtype=torch.bool)
    skill_ids = torch.tensor([[[0, 4], [1, 2], [2, 4], [1, 2], [3, 4]]])
    skill_mask = skill_ids.ne(4)
    return questions, responses, times, mask, skill_ids, skill_mask


def _model(**kwargs) -> AxisKT:
    return AxisKT(
        {"num_questions": 10, "num_skills": 4},
        hidden_dim=8,
        n_blocks=1,
        max_gap_bins=4,
        question_embed_dim=0,
        **kwargs,
    ).eval()


def test_history_mean_skips_padding_and_resets_per_sequence() -> None:
    x = torch.tensor([[9.0, 2.0, 100.0, 6.0], [7.0, 3.0, 2.0, 0.0]])
    mask = torch.tensor([[False, True, False, True], [True, True, True, False]])
    actual = _causal_mean(x.unsqueeze(-1), mask)
    expected = torch.tensor([[0.0, 2.0, 2.0, 4.0], [7.0, 5.0, 4.0, 4.0]])
    torch.testing.assert_close(actual.squeeze(-1), expected)


@pytest.mark.parametrize("similarity", [False, True])
def test_history_head_predicts_only_from_preceding_responses(similarity: bool) -> None:
    model = _model(use_target_history=True, use_similarity_mean=similarity)
    batch = _batch()
    logits = model(*batch)
    assert logits.shape == (1, 5)
    assert torch.isfinite(logits).all()
    assert logits[0, -1] == 0
    changed = batch[1].clone()
    changed[:, 2:] = 1 - changed[:, 2:]
    other = model(batch[0], changed, *batch[2:])
    torch.testing.assert_close(logits[:, :2], other[:, :2])
    assert not torch.equal(logits[:, 2:4], other[:, 2:4])


def test_history_is_optional_and_uses_only_a_residual_mlp() -> None:
    base = _model()
    model = _model(use_target_history=True)
    assert base.target_history is None
    assert set(model.state_dict()) - set(base.state_dict()) == {
        f"target_history.readout.{i}.{field}"
        for i in (0, 2)
        for field in ("weight", "bias")
    }
    model.load_state_dict(base.state_dict(), strict=False)
    torch.nn.init.zeros_(model.target_history.readout[-1].weight)
    torch.nn.init.zeros_(model.target_history.readout[-1].bias)
    torch.testing.assert_close(model(*_batch()), base(*_batch()))


def test_similarity_mean_matches_masked_prefix_reference() -> None:
    states = torch.randn(2, 4, 8)
    events = torch.randn(2, 5, 8)
    mask = torch.tensor([[False, True, False, True, True], [True] * 5])
    actual = _similarity_mean(states, events, mask)
    expected = torch.zeros_like(states)
    for b in range(len(states)):
        for t in range(states.shape[1]):
            valid = mask[b, : t + 1]
            if valid.any():
                keys = events[b, : t + 1][valid]
                scores = torch.cosine_similarity(keys, events[b, t + 1], dim=-1)
                expected[b, t] = (5 * scores).softmax(0) @ states[b, : t + 1][valid]
    torch.testing.assert_close(actual, expected)
