"""Triton causal depthwise convolution used by AxisKT global history blocks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _causal_depthwise_forward_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    B,
    S,
    H,
    K,
    D,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_ob,
    stride_os,
    stride_oh,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_h = tl.program_id(2)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    n_mask = n < S
    h_mask = h < H
    out = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
    for k in range(K):
        src_n = n - (K - 1 - k) * D
        mask = n_mask[:, None] & h_mask[None, :] & (src_n[:, None] >= 0)
        x = tl.load(
            x_ptr
            + pid_b * stride_xb
            + src_n[:, None] * stride_xs
            + h[None, :] * stride_xh,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        w = tl.load(w_ptr + h * K + k, mask=h_mask, other=0.0).to(tl.float32)
        out += x * w[None, :]
    bias = tl.load(b_ptr + h, mask=h_mask, other=0.0).to(tl.float32)
    out += bias[None, :]
    tl.store(
        out_ptr + pid_b * stride_ob + n[:, None] * stride_os + h[None, :] * stride_oh,
        out,
        mask=n_mask[:, None] & h_mask[None, :],
    )


@triton.jit
def _causal_depthwise_backward_input_kernel(
    dy_ptr,
    w_ptr,
    dx_ptr,
    B,
    S,
    H,
    K,
    D,
    stride_yb,
    stride_ys,
    stride_yh,
    stride_xb,
    stride_xs,
    stride_xh,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_h = tl.program_id(2)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    n_mask = n < S
    h_mask = h < H
    out = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
    for k in range(K):
        output_n = n + (K - 1 - k) * D
        mask = n_mask[:, None] & h_mask[None, :] & (output_n[:, None] < S)
        dy = tl.load(
            dy_ptr
            + pid_b * stride_yb
            + output_n[:, None] * stride_ys
            + h[None, :] * stride_yh,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        w = tl.load(w_ptr + h * K + k, mask=h_mask, other=0.0).to(tl.float32)
        out += dy * w[None, :]
    tl.store(
        dx_ptr + pid_b * stride_xb + n[:, None] * stride_xs + h[None, :] * stride_xh,
        out,
        mask=n_mask[:, None] & h_mask[None, :],
    )


@triton.jit
def _causal_depthwise_backward_weight_kernel(
    x_ptr,
    dy_ptr,
    dw_ptr,
    db_ptr,
    B,
    S,
    H,
    K,
    D,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_yb,
    stride_ys,
    stride_yh,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_h = tl.program_id(2)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    n_mask = n < S
    h_mask = h < H
    dy = tl.load(
        dy_ptr + pid_b * stride_yb + n[:, None] * stride_ys + h[None, :] * stride_yh,
        mask=n_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    db_partial = tl.sum(dy, axis=0)
    tl.atomic_add(db_ptr + h, db_partial, mask=h_mask)
    for k in range(K):
        src_n = n - (K - 1 - k) * D
        x = tl.load(
            x_ptr
            + pid_b * stride_xb
            + src_n[:, None] * stride_xs
            + h[None, :] * stride_xh,
            mask=n_mask[:, None] & h_mask[None, :] & (src_n[:, None] >= 0),
            other=0.0,
        ).to(tl.float32)
        dw_partial = tl.sum(x * dy, axis=0)
        tl.atomic_add(dw_ptr + h * K + k, dw_partial, mask=h_mask)


class _CausalDepthwiseConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, dilation):
        if not x.is_cuda:
            raise RuntimeError("Triton causal depthwise convolution requires CUDA")
        x = x.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()
        if x.ndim != 3 or weight.ndim != 2 or bias.ndim != 1:
            raise ValueError("expected x=[B,S,H], weight=[H,K], bias=[H]")
        batch, seq_len, hidden = x.shape
        if weight.shape[0] != hidden or bias.shape[0] != hidden:
            raise ValueError("depthwise parameters do not match x hidden size")
        kernel_size = weight.shape[1]
        out = torch.empty_like(x)
        block_n = 32
        block_h = 64 if hidden >= 64 else triton.next_power_of_2(hidden)
        grid = (
            batch,
            triton.cdiv(seq_len, block_n),
            triton.cdiv(hidden, block_h),
        )
        _causal_depthwise_forward_kernel[grid](
            x,
            weight,
            bias,
            out,
            batch,
            seq_len,
            hidden,
            kernel_size,
            dilation,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            BLOCK_N=block_n,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(x, weight)
        ctx.dilation = dilation
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        batch, seq_len, hidden = x.shape
        kernel_size = weight.shape[1]
        block_n = 32
        block_h = 64 if hidden >= 64 else triton.next_power_of_2(hidden)
        grid = (
            batch,
            triton.cdiv(seq_len, block_n),
            triton.cdiv(hidden, block_h),
        )
        grad_x = torch.empty_like(x)
        _causal_depthwise_backward_input_kernel[grid](
            grad_out,
            weight,
            grad_x,
            batch,
            seq_len,
            hidden,
            kernel_size,
            ctx.dilation,
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            grad_x.stride(0),
            grad_x.stride(1),
            grad_x.stride(2),
            BLOCK_N=block_n,
            BLOCK_H=block_h,
            num_warps=4,
        )
        grad_weight = torch.zeros_like(weight)
        grad_bias = torch.zeros(hidden, device=x.device, dtype=torch.float32)
        _causal_depthwise_backward_weight_kernel[grid](
            x,
            grad_out,
            grad_weight,
            grad_bias,
            batch,
            seq_len,
            hidden,
            kernel_size,
            ctx.dilation,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            BLOCK_N=block_n,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return grad_x, grad_weight, grad_bias.to(x.dtype), None


def causal_depthwise_conv(x, weight, bias, dilation):
    """Apply a causal depthwise Conv1d over [B,S,H] with Triton."""
    return _CausalDepthwiseConv.apply(x, weight, bias, int(dilation))


__all__ = ["causal_depthwise_conv"]
