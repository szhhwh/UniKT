"""Fused packed readout and event construction for AxisKT.

The same Triton forward and backward path is used for training and inference.
One program handles one sequence position and all KC slots belonging to it.
The backward kernel writes occurrence gradients directly to packed storage and
uses atomic reductions only for the shared readout and difficulty parameters.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _readout_event_kernel(
    state_ptr,
    skemb_ptr,
    skchg_ptr,
    question_ptr,
    question_ids_ptr,
    qdiff_ptr,
    valid_ptr,
    inv_ptr,
    out_ptr,
    event_ptr,
    wl_ptr,
    ws_ptr,
    S,
    K,
    P,
    H,
    BLOCK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    k_offs = tl.arange(0, BLOCK_K)
    h_offs = tl.arange(0, BLOCK_H)
    k_mask = k_offs < K
    h_mask = h_offs < H

    flat = pid_b * S * K + pid_s * K + k_offs
    kv = tl.load(valid_ptr + flat, mask=k_mask, other=0) != 0
    packed = tl.load(inv_ptr + flat, mask=k_mask, other=0).to(tl.int32)
    packed = tl.where(kv & (packed < P), packed, 0)

    offs = pid_b * P * H + packed[:, None] * H + h_offs[None, :]
    value_mask = (k_mask & kv)[:, None] & h_mask[None, :]
    state = tl.load(state_ptr + offs, mask=value_mask, other=0.0).to(tl.float32)
    skill = tl.load(skemb_ptr + offs, mask=value_mask, other=0.0).to(tl.float32)
    change = tl.load(skchg_ptr + offs, mask=value_mask, other=0.0).to(tl.float32)

    w_local = tl.load(wl_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    w_skill = tl.load(ws_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    q_off = (pid_b * S + pid_s) * H + h_offs
    question = tl.load(question_ptr + q_off, mask=h_mask, other=0.0).to(tl.float32)

    score = tl.sum(state * w_local[None, :], axis=1) + tl.sum(
        skill * w_skill[None, :], axis=1
    )
    score = tl.where(kv, score, float("-inf"))
    score_max = tl.max(score, axis=0)
    exp_score = tl.exp(score - score_max)
    exp_score = tl.where(kv, exp_score, 0.0)
    normalizer = tl.sum(exp_score, axis=0)
    weights = exp_score / tl.where(normalizer > 0, normalizer, 1.0)

    readout = tl.sum(weights[:, None] * state, axis=0)
    count = tl.sum(kv.to(tl.float32), axis=0)
    denom = tl.maximum(count, 1.0)
    pooled_skill = tl.sum(tl.where(kv[:, None], skill, 0.0), axis=0) / denom
    pooled_change = tl.sum(tl.where(kv[:, None], change, 0.0), axis=0) / denom

    qid = tl.load(question_ids_ptr + pid_b * S + pid_s).to(tl.int32)
    qdiff = tl.load(qdiff_ptr + qid).to(tl.float32)
    event = question + pooled_skill + qdiff * pooled_change

    tl.store(out_ptr + q_off, readout, mask=h_mask)
    tl.store(event_ptr + q_off, event, mask=h_mask)


@triton.jit
def _readout_event_backward_kernel(
    state_ptr,
    skemb_ptr,
    skchg_ptr,
    question_ids_ptr,
    qdiff_ptr,
    valid_ptr,
    inv_ptr,
    grad_readout_ptr,
    grad_event_ptr,
    readout_ptr,
    wlocal_ptr,
    wskill_ptr,
    dstate_ptr,
    dskemb_ptr,
    dskchg_ptr,
    dquestion_ptr,
    dqdiff_ptr,
    dwlocal_ptr,
    dwskill_ptr,
    S,
    K,
    P,
    H,
    BLOCK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    k_offs = tl.arange(0, BLOCK_K)
    h_offs = tl.arange(0, BLOCK_H)
    k_mask = k_offs < K
    h_mask = h_offs < H

    flat = pid_b * S * K + pid_s * K + k_offs
    kv = tl.load(valid_ptr + flat, mask=k_mask, other=0) != 0
    packed = tl.load(inv_ptr + flat, mask=k_mask, other=0).to(tl.int32)
    packed = tl.where(kv & (packed < P), packed, 0)
    value_mask = (k_mask & kv)[:, None] & h_mask[None, :]
    offs = pid_b * P * H + packed[:, None] * H + h_offs[None, :]

    state = tl.load(state_ptr + offs, mask=value_mask, other=0.0).to(tl.float32)
    skill = tl.load(skemb_ptr + offs, mask=value_mask, other=0.0).to(tl.float32)
    change = tl.load(skchg_ptr + offs, mask=value_mask, other=0.0).to(tl.float32)

    w_local = tl.load(wlocal_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    w_skill = tl.load(wskill_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    qid = tl.load(question_ids_ptr + pid_b * S + pid_s).to(tl.int32)
    qdiff = tl.load(qdiff_ptr + qid).to(tl.float32)

    score = tl.sum(state * w_local[None, :], axis=1) + tl.sum(
        skill * w_skill[None, :], axis=1
    )
    score = tl.where(kv, score, float("-inf"))
    score_max = tl.max(score, axis=0)
    exp_score = tl.exp(score - score_max)
    exp_score = tl.where(kv, exp_score, 0.0)
    normalizer = tl.sum(exp_score, axis=0)
    weights = exp_score / tl.where(normalizer > 0, normalizer, 1.0)

    q_off = (pid_b * S + pid_s) * H + h_offs
    grad_readout = tl.load(grad_readout_ptr + q_off, mask=h_mask, other=0.0).to(
        tl.float32
    )
    grad_event = tl.load(grad_event_ptr + q_off, mask=h_mask, other=0.0).to(tl.float32)
    readout = tl.load(readout_ptr + q_off, mask=h_mask, other=0.0).to(tl.float32)

    score_grad = weights * tl.sum(
        (state - readout[None, :]) * grad_readout[None, :], axis=1
    )
    grad_state = (
        weights[:, None] * grad_readout[None, :]
        + score_grad[:, None] * w_local[None, :]
    )

    count = tl.sum(kv.to(tl.float32), axis=0)
    denom = tl.maximum(count, 1.0)
    pooled_change = tl.sum(tl.where(kv[:, None], change, 0.0), axis=0) / denom
    grad_skill = score_grad[:, None] * w_skill[None, :] + grad_event[None, :] / denom
    grad_change = grad_event[None, :] * qdiff / denom

    tl.store(dstate_ptr + offs, grad_state, mask=value_mask)
    tl.store(dskemb_ptr + offs, grad_skill, mask=value_mask)
    tl.store(dskchg_ptr + offs, grad_change, mask=value_mask)
    tl.store(dquestion_ptr + q_off, grad_event, mask=h_mask)

    grad_local = tl.sum(score_grad[:, None] * state, axis=0)
    grad_skill_weight = tl.sum(score_grad[:, None] * skill, axis=0)
    tl.atomic_add(dwlocal_ptr + h_offs, grad_local, mask=h_mask)
    tl.atomic_add(dwskill_ptr + h_offs, grad_skill_weight, mask=h_mask)

    grad_qdiff = tl.sum(grad_event * pooled_change, axis=0)
    tl.atomic_add(dqdiff_ptr + qid, grad_qdiff)


class _FusedReadoutEvent(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        packed_state: torch.Tensor,
        packed_skill_embedding: torch.Tensor,
        packed_skill_change: torch.Tensor,
        question_vector: torch.Tensor,
        question_ids: torch.Tensor,
        question_diff_weight: torch.Tensor,
        slot_valid: torch.Tensor,
        kc_inverse: torch.Tensor,
        max_skills: int,
        weight: torch.Tensor,
    ):
        packed_state = packed_state.contiguous()
        packed_skill_embedding = packed_skill_embedding.contiguous()
        packed_skill_change = packed_skill_change.contiguous()
        question_vector = question_vector.contiguous()
        question_ids = question_ids.contiguous()
        question_diff_weight = question_diff_weight.contiguous()
        slot_valid = slot_valid.contiguous()
        kc_inverse = kc_inverse.contiguous()
        weight = weight.contiguous()

        batch, packed_len, hidden = packed_state.shape
        seq_len = question_vector.shape[1]
        pool = torch.empty(
            2 * batch * seq_len * hidden,
            device=packed_state.device,
            dtype=torch.float32,
        )
        readout = pool[: batch * seq_len * hidden].view(batch, seq_len, hidden)
        event = pool[batch * seq_len * hidden :].view(batch, seq_len, hidden)
        major, _ = torch.cuda.get_device_capability(packed_state.device)
        num_warps = 4 if major >= 9 else 1

        _readout_event_kernel[(batch, seq_len)](
            packed_state,
            packed_skill_embedding,
            packed_skill_change,
            question_vector,
            question_ids,
            question_diff_weight,
            slot_valid,
            kc_inverse,
            readout,
            event,
            weight[:, :hidden].reshape(-1),
            weight[:, hidden:].reshape(-1),
            seq_len,
            max_skills,
            packed_len,
            hidden,
            BLOCK_K=triton.next_power_of_2(max_skills),
            BLOCK_H=triton.next_power_of_2(hidden),
            num_warps=num_warps,
        )
        ctx.save_for_backward(
            packed_state,
            packed_skill_embedding,
            packed_skill_change,
            question_vector,
            question_ids,
            question_diff_weight,
            slot_valid,
            kc_inverse,
            weight,
            readout,
        )
        ctx.max_skills = max_skills
        return readout, event

    @staticmethod
    def backward(ctx, grad_readout, grad_event):
        (
            packed_state,
            packed_skill_embedding,
            packed_skill_change,
            question_vector,
            question_ids,
            question_diff_weight,
            slot_valid,
            kc_inverse,
            weight,
            readout,
        ) = ctx.saved_tensors
        grad_readout = grad_readout.contiguous()
        grad_event = grad_event.contiguous()
        batch, packed_len, hidden = packed_state.shape
        seq_len = question_vector.shape[1]

        dstate = torch.zeros_like(packed_state)
        dskill = torch.zeros_like(packed_skill_embedding)
        dchange = torch.zeros_like(packed_skill_change)
        dquestion = torch.zeros_like(question_vector)
        dqdiff_accum = torch.zeros_like(question_diff_weight, dtype=torch.float32)
        dweight_accum = torch.zeros_like(weight, dtype=torch.float32)

        major, _ = torch.cuda.get_device_capability(packed_state.device)
        num_warps = 4 if major >= 9 else 1
        _readout_event_backward_kernel[(batch, seq_len)](
            packed_state,
            packed_skill_embedding,
            packed_skill_change,
            question_ids,
            question_diff_weight,
            slot_valid,
            kc_inverse,
            grad_readout,
            grad_event,
            readout,
            weight[:, :hidden].reshape(-1),
            weight[:, hidden:].reshape(-1),
            dstate,
            dskill,
            dchange,
            dquestion,
            dqdiff_accum,
            dweight_accum[:, :hidden].reshape(-1),
            dweight_accum[:, hidden:].reshape(-1),
            seq_len,
            ctx.max_skills,
            packed_len,
            hidden,
            BLOCK_K=triton.next_power_of_2(ctx.max_skills),
            BLOCK_H=triton.next_power_of_2(hidden),
            num_warps=num_warps,
        )
        return (
            dstate,
            dskill,
            dchange,
            dquestion,
            None,
            dqdiff_accum.to(question_diff_weight.dtype),
            None,
            None,
            None,
            dweight_accum.to(weight.dtype),
        )


def fused_readout_event(
    packed_state: torch.Tensor,
    packed_skill_embedding: torch.Tensor,
    packed_skill_change: torch.Tensor,
    question_vector: torch.Tensor,
    question_ids: torch.Tensor,
    question_diff_weight: torch.Tensor,
    slot_valid: torch.Tensor,
    kc_inverse: torch.Tensor,
    max_skills: int,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse segment-softmax readout and pooled event construction."""
    if not packed_state.is_cuda:
        raise RuntimeError("fused_readout_event requires CUDA tensors")
    return _FusedReadoutEvent.apply(
        packed_state,
        packed_skill_embedding,
        packed_skill_change,
        question_vector,
        question_ids,
        question_diff_weight,
        slot_valid,
        kc_inverse,
        max_skills,
        weight,
    )


__all__ = ["fused_readout_event"]
