"""Fused event plus answer embedding input for AxisKT global history."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _event_answer_forward_kernel(
    event_ptr,
    response_ptr,
    mask_ptr,
    answer_ptr,
    out_ptr,
    B,
    S,
    H,
    stride_eb,
    stride_es,
    stride_eh,
    stride_ob,
    stride_os,
    stride_oh,
    stride_ab,
    stride_ah,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    h = tl.arange(0, BLOCK_H)
    sm = s < S
    hm = h < H
    response = tl.load(response_ptr + pid_b * S + s, mask=sm, other=0).to(tl.int32)
    valid = tl.load(mask_ptr + pid_b * S + s, mask=sm, other=0) != 0
    event = tl.load(
        event_ptr + pid_b * stride_eb + s[:, None] * stride_es + h[None, :] * stride_eh,
        mask=sm[:, None] & hm[None, :],
        other=0.0,
    ).to(tl.float32)
    answer = tl.load(
        answer_ptr + response[:, None] * stride_ab + h[None, :] * stride_ah,
        mask=sm[:, None] & hm[None, :],
        other=0.0,
    ).to(tl.float32)
    out = tl.where(valid[:, None], event + answer, 0.0)
    tl.store(
        out_ptr + pid_b * stride_ob + s[:, None] * stride_os + h[None, :] * stride_oh,
        out,
        mask=sm[:, None] & hm[None, :],
    )


@triton.jit
def _event_answer_backward_kernel(
    grad_out_ptr,
    response_ptr,
    mask_ptr,
    d_event_ptr,
    d_answer_ptr,
    B,
    S,
    H,
    stride_gb,
    stride_gs,
    stride_gh,
    stride_eb,
    stride_es,
    stride_eh,
    stride_ab,
    stride_ah,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    h = tl.arange(0, BLOCK_H)
    sm = s < S
    hm = h < H
    response = tl.load(response_ptr + pid_b * S + s, mask=sm, other=0).to(tl.int32)
    valid = tl.load(mask_ptr + pid_b * S + s, mask=sm, other=0) != 0
    grad = tl.load(
        grad_out_ptr
        + pid_b * stride_gb
        + s[:, None] * stride_gs
        + h[None, :] * stride_gh,
        mask=sm[:, None] & hm[None, :],
        other=0.0,
    ).to(tl.float32)
    grad = tl.where(valid[:, None], grad, 0.0)
    tl.store(
        d_event_ptr
        + pid_b * stride_eb
        + s[:, None] * stride_es
        + h[None, :] * stride_eh,
        grad,
        mask=sm[:, None] & hm[None, :],
    )
    tl.atomic_add(
        d_answer_ptr + response[:, None] * stride_ab + h[None, :] * stride_ah,
        grad,
        mask=sm[:, None] & hm[None, :],
    )


class _EventAnswer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, event_embedding, responses, mask, answer_table):
        event_embedding = event_embedding.contiguous()
        responses = responses.contiguous()
        mask = mask.contiguous()
        answer_table = answer_table.contiguous()
        if not event_embedding.is_cuda:
            raise RuntimeError("fused event input requires CUDA")
        batch, seq_len, hidden = event_embedding.shape
        out = torch.empty_like(event_embedding)
        block_s = 32
        block_h = triton.next_power_of_2(hidden)
        _event_answer_forward_kernel[(batch, triton.cdiv(seq_len, block_s))](
            event_embedding,
            responses,
            mask,
            answer_table,
            out,
            batch,
            seq_len,
            hidden,
            event_embedding.stride(0),
            event_embedding.stride(1),
            event_embedding.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            answer_table.stride(0),
            answer_table.stride(1),
            BLOCK_S=block_s,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(responses, mask)
        ctx.event_shape = event_embedding.shape
        ctx.answer_shape = answer_table.shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        responses, mask = ctx.saved_tensors
        batch, seq_len, hidden = ctx.event_shape
        d_event = torch.empty(
            batch,
            seq_len,
            hidden,
            device=grad_out.device,
            dtype=grad_out.dtype,
        )
        d_answer = torch.zeros(
            ctx.answer_shape,
            device=grad_out.device,
            dtype=grad_out.dtype,
        )
        block_s = 32
        block_h = triton.next_power_of_2(hidden)
        _event_answer_backward_kernel[(batch, triton.cdiv(seq_len, block_s))](
            grad_out.contiguous(),
            responses,
            mask,
            d_event,
            d_answer,
            batch,
            seq_len,
            hidden,
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            d_event.stride(0),
            d_event.stride(1),
            d_event.stride(2),
            d_answer.stride(0),
            d_answer.stride(1),
            BLOCK_S=block_s,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return d_event, None, None, d_answer


def fused_event_answer(event_embedding, responses, mask, answer_table):
    return _EventAnswer.apply(event_embedding, responses, mask, answer_table)


__all__ = ["fused_event_answer"]
