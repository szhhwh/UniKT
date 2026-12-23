"""Fused packed feature construction for AxisKT local state updates."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _packed_features_forward_kernel(
    qvec_ptr,
    pos_ptr,
    skill_ids_ptr,
    question_ids_ptr,
    response_ptr,
    valid_ptr,
    skill_table_ptr,
    change_table_ptr,
    answer_table_ptr,
    qdiff_ptr,
    skill_out_ptr,
    change_out_ptr,
    local_out_ptr,
    B,
    S,
    P,
    H,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_pb,
    stride_pp,
    stride_sb,
    stride_sh,
    stride_ob,
    stride_op,
    stride_oh,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)
    p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    h = tl.arange(0, BLOCK_H)
    p_mask = p < P
    h_mask = h < H

    pos = tl.load(pos_ptr + pid_b * P + p, mask=p_mask, other=0).to(tl.int32)
    skill_id = tl.load(skill_ids_ptr + pid_b * P + p, mask=p_mask, other=0).to(tl.int32)
    question_id = tl.load(question_ids_ptr + pid_b * P + p, mask=p_mask, other=0).to(
        tl.int32
    )
    response = tl.load(response_ptr + pid_b * P + p, mask=p_mask, other=0).to(tl.int32)
    q = tl.load(
        qvec_ptr
        + pid_b * stride_qb
        + pos[:, None] * stride_qs
        + h[None, :] * stride_qh,
        mask=p_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    skill = tl.load(
        skill_table_ptr + skill_id[:, None] * stride_sb + h[None, :] * stride_sh,
        mask=p_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    change = tl.load(
        change_table_ptr + skill_id[:, None] * stride_sb + h[None, :] * stride_sh,
        mask=p_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    answer = tl.load(
        answer_table_ptr + response[:, None] * stride_sb + h[None, :] * stride_sh,
        mask=p_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    qdiff = tl.load(qdiff_ptr + question_id, mask=p_mask, other=0.0).to(tl.float32)

    local = q + skill + qdiff[:, None] * change + answer
    mask = p_mask[:, None] & h_mask[None, :]
    tl.store(
        skill_out_ptr
        + pid_b * stride_ob
        + p[:, None] * stride_op
        + h[None, :] * stride_oh,
        skill,
        mask=mask,
    )
    tl.store(
        change_out_ptr
        + pid_b * stride_ob
        + p[:, None] * stride_op
        + h[None, :] * stride_oh,
        change,
        mask=mask,
    )
    tl.store(
        local_out_ptr
        + pid_b * stride_ob
        + p[:, None] * stride_op
        + h[None, :] * stride_oh,
        local,
        mask=mask,
    )


@triton.jit
def _packed_features_backward_kernel(
    pos_ptr,
    skill_ids_ptr,
    question_ids_ptr,
    response_ptr,
    valid_ptr,
    skill_table_ptr,
    change_table_ptr,
    qdiff_ptr,
    dlocal_ptr,
    dskill_ptr,
    dchange_ptr,
    dqvec_ptr,
    dskill_table_ptr,
    dchange_table_ptr,
    danswer_table_ptr,
    dqdiff_ptr,
    B,
    S,
    P,
    H,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_ob,
    stride_op,
    stride_oh,
    stride_sb,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)
    p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    h = tl.arange(0, BLOCK_H)
    p_mask = p < P
    h_mask = h < H
    mask = p_mask[:, None] & h_mask[None, :]

    pos = tl.load(pos_ptr + pid_b * P + p, mask=p_mask, other=0).to(tl.int32)
    skill_id = tl.load(skill_ids_ptr + pid_b * P + p, mask=p_mask, other=0).to(tl.int32)
    question_id = tl.load(question_ids_ptr + pid_b * P + p, mask=p_mask, other=0).to(
        tl.int32
    )
    response = tl.load(response_ptr + pid_b * P + p, mask=p_mask, other=0).to(tl.int32)
    valid = tl.load(valid_ptr + pid_b * P + p, mask=p_mask, other=0) != 0
    dlocal = tl.load(
        dlocal_ptr
        + pid_b * stride_ob
        + p[:, None] * stride_op
        + h[None, :] * stride_oh,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    dskill = tl.load(
        dskill_ptr
        + pid_b * stride_ob
        + p[:, None] * stride_op
        + h[None, :] * stride_oh,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    dchange = tl.load(
        dchange_ptr
        + pid_b * stride_ob
        + p[:, None] * stride_op
        + h[None, :] * stride_oh,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    change = tl.load(
        change_table_ptr + skill_id[:, None] * stride_sb + h[None, :] * 1,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    qdiff = tl.load(qdiff_ptr + question_id, mask=p_mask, other=0.0).to(tl.float32)

    dlocal = tl.where(valid[:, None], dlocal, 0.0)
    dskill = tl.where(valid[:, None], dskill, 0.0)
    dchange = tl.where(valid[:, None], dchange, 0.0)

    tl.atomic_add(
        dqvec_ptr
        + pid_b * stride_qb
        + pos[:, None] * stride_qs
        + h[None, :] * stride_qh,
        dlocal,
        mask=mask & valid[:, None],
    )
    tl.atomic_add(
        dskill_table_ptr + skill_id[:, None] * stride_sb + h[None, :],
        dlocal + dskill,
        mask=mask & valid[:, None],
    )
    tl.atomic_add(
        dchange_table_ptr + skill_id[:, None] * stride_sb + h[None, :],
        dlocal * qdiff[:, None] + dchange,
        mask=mask & valid[:, None],
    )
    tl.atomic_add(
        danswer_table_ptr + response[:, None] * stride_sb + h[None, :],
        dlocal,
        mask=mask & valid[:, None],
    )
    dqdiff = tl.sum(dlocal * change, axis=1)
    tl.atomic_add(
        dqdiff_ptr + question_id,
        dqdiff,
        mask=p_mask & valid,
    )


class _PackedFeatures(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        question_vector,
        packed_pos,
        packed_skill,
        packed_question,
        packed_response,
        packed_valid,
        skill_table,
        change_table,
        answer_table,
        qdiff_table,
    ):
        tensors = (
            question_vector.contiguous(),
            packed_pos.contiguous(),
            packed_skill.contiguous(),
            packed_question.contiguous(),
            packed_response.contiguous(),
            packed_valid.contiguous(),
            skill_table.contiguous(),
            change_table.contiguous(),
            answer_table.contiguous(),
            qdiff_table.contiguous(),
        )
        (
            question_vector,
            packed_pos,
            packed_skill,
            packed_question,
            packed_response,
            packed_valid,
            skill_table,
            change_table,
            answer_table,
            qdiff_table,
        ) = tensors
        if not question_vector.is_cuda:
            raise RuntimeError("fused packed features require CUDA")
        batch, seq_len, hidden = question_vector.shape
        packed_len = packed_skill.shape[1]
        block_p = 16
        block_h = triton.next_power_of_2(hidden)
        skill_out = torch.empty(
            batch,
            packed_len,
            hidden,
            device=question_vector.device,
            dtype=question_vector.dtype,
        )
        change_out = torch.empty_like(skill_out)
        local_out = torch.empty_like(skill_out)
        _packed_features_forward_kernel[(batch, triton.cdiv(packed_len, block_p))](
            question_vector,
            packed_pos,
            packed_skill,
            packed_question,
            packed_response,
            packed_valid,
            skill_table,
            change_table,
            answer_table,
            qdiff_table.reshape(-1),
            skill_out,
            change_out,
            local_out,
            batch,
            seq_len,
            packed_len,
            hidden,
            question_vector.stride(0),
            question_vector.stride(1),
            question_vector.stride(2),
            packed_pos.stride(0),
            packed_pos.stride(1),
            skill_table.stride(0),
            skill_table.stride(1),
            skill_out.stride(0),
            skill_out.stride(1),
            skill_out.stride(2),
            BLOCK_P=block_p,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(
            packed_pos,
            packed_skill,
            packed_question,
            packed_response,
            packed_valid,
            skill_table,
            change_table,
            answer_table,
            qdiff_table,
            skill_out,
            change_out,
        )
        ctx.qdiff_shape = qdiff_table.shape
        ctx.seq_len = seq_len
        return skill_out, change_out, local_out

    @staticmethod
    def backward(ctx, dskill_out, dchange_out, dlocal_out):
        (
            packed_pos,
            packed_skill,
            packed_question,
            packed_response,
            packed_valid,
            skill_table,
            change_table,
            answer_table,
            qdiff_table,
            skill_out,
            change_out,
        ) = ctx.saved_tensors
        dskill_out = dskill_out.contiguous()
        dchange_out = dchange_out.contiguous()
        dlocal_out = dlocal_out.contiguous()
        batch, packed_len, hidden = dlocal_out.shape
        seq_len = ctx.seq_len
        dquestion = torch.zeros(
            batch,
            seq_len,
            hidden,
            device=dlocal_out.device,
            dtype=dlocal_out.dtype,
        )
        dskill_table = torch.zeros_like(skill_table)
        dchange_table = torch.zeros_like(change_table)
        danswer_table = torch.zeros_like(answer_table)
        dqdiff = torch.zeros(
            ctx.qdiff_shape,
            device=dlocal_out.device,
            dtype=qdiff_table.dtype,
        )
        block_p = 16
        block_h = triton.next_power_of_2(hidden)
        _packed_features_backward_kernel[(batch, triton.cdiv(packed_len, block_p))](
            packed_pos,
            packed_skill,
            packed_question,
            packed_response,
            packed_valid,
            skill_table,
            change_table,
            qdiff_table.reshape(-1),
            dlocal_out,
            dskill_out,
            dchange_out,
            dquestion,
            dskill_table,
            dchange_table,
            danswer_table,
            dqdiff.reshape(-1),
            batch,
            seq_len,
            packed_len,
            hidden,
            dquestion.stride(0),
            dquestion.stride(1),
            dquestion.stride(2),
            dlocal_out.stride(0),
            dlocal_out.stride(1),
            dlocal_out.stride(2),
            skill_table.stride(0),
            BLOCK_P=block_p,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return (
            dquestion,
            None,
            None,
            None,
            None,
            None,
            dskill_table,
            dchange_table,
            danswer_table,
            dqdiff,
        )


def fused_packed_features(
    question_vector,
    packed_pos,
    packed_skill,
    packed_question,
    packed_response,
    packed_valid,
    skill_table,
    change_table,
    answer_table,
    qdiff_table,
):
    return _PackedFeatures.apply(
        question_vector,
        packed_pos,
        packed_skill,
        packed_question,
        packed_response,
        packed_valid,
        skill_table,
        change_table,
        answer_table,
        qdiff_table,
    )


__all__ = ["fused_packed_features"]
