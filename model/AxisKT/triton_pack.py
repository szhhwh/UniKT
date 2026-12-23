"""Triton packing of AxisKT KC occurrences from precomputed order."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_occurrences_kernel(
    questions_ptr,
    responses_ptr,
    times_ptr,
    mask_ptr,
    skill_ids_ptr,
    skill_mask_ptr,
    order_ptr,
    packed_skill_ptr,
    packed_time_ptr,
    packed_question_ptr,
    packed_response_ptr,
    packed_valid_ptr,
    packed_pos_ptr,
    B,
    S,
    K,
    P,
    stride_qb,
    stride_qs,
    stride_tb,
    stride_ts,
    BLOCK_P: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)
    p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    pm = p < P
    flat = tl.load(order_ptr + pid_b * P + p, mask=pm, other=0).to(tl.int32)
    pos = flat // K
    skill = tl.load(skill_ids_ptr + pid_b * S * K + flat, mask=pm, other=0).to(tl.int64)
    question = tl.load(
        questions_ptr + pid_b * stride_qb + pos * stride_qs, mask=pm, other=0
    )
    response = tl.load(responses_ptr + pid_b * S + pos, mask=pm, other=0).to(tl.int64)
    time = tl.load(times_ptr + pid_b * stride_tb + pos * stride_ts, mask=pm, other=0)
    valid_skill = tl.load(skill_mask_ptr + pid_b * S * K + flat, mask=pm, other=0) != 0
    valid_position = tl.load(mask_ptr + pid_b * S + pos, mask=pm, other=0) != 0
    valid = valid_skill & valid_position

    tl.store(packed_skill_ptr + pid_b * P + p, skill, mask=pm)
    tl.store(packed_time_ptr + pid_b * P + p, time, mask=pm)
    tl.store(packed_question_ptr + pid_b * P + p, question, mask=pm)
    tl.store(packed_response_ptr + pid_b * P + p, response, mask=pm)
    tl.store(packed_valid_ptr + pid_b * P + p, valid, mask=pm)
    tl.store(packed_pos_ptr + pid_b * P + p, pos.to(tl.int64), mask=pm)


def fused_pack_occurrences(
    questions,
    responses,
    times,
    mask,
    skill_ids,
    skill_mask,
    order,
):
    """Pack the precomputed KC order without materializing expanded gathers."""
    if not questions.is_cuda:
        raise RuntimeError("fused occurrence packing requires CUDA")
    batch, seq_len = questions.shape
    packed_len = order.shape[1]
    packed_skill = torch.empty_like(order)
    packed_time = torch.empty(batch, packed_len, device=times.device, dtype=times.dtype)
    packed_question = torch.empty_like(order)
    packed_response = torch.empty_like(order)
    packed_valid = torch.empty(batch, packed_len, device=mask.device, dtype=torch.bool)
    packed_pos = torch.empty_like(order)
    block_p = 64
    _pack_occurrences_kernel[(batch, triton.cdiv(packed_len, block_p))](
        questions,
        responses,
        times,
        mask,
        skill_ids,
        skill_mask,
        order,
        packed_skill,
        packed_time,
        packed_question,
        packed_response,
        packed_valid,
        packed_pos,
        batch,
        seq_len,
        skill_ids.size(-1),
        packed_len,
        questions.stride(0),
        questions.stride(1),
        times.stride(0),
        times.stride(1),
        BLOCK_P=block_p,
        num_warps=4,
    )
    return (
        packed_skill,
        packed_time,
        packed_question,
        packed_response,
        packed_valid,
        order,
        packed_pos,
    )


__all__ = ["fused_pack_occurrences"]
