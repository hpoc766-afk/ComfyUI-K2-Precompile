"""LoRA A on the base ConvRot signed nibbles, without an M x K dequantization buffer."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['R'])
def _packed_down(Q, S, A, H, M, R, K: tl.constexpr, BM: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    r = tl.program_id(1) * BR + tl.arange(0, BR)
    acc = tl.zeros((BM, BR), tl.float32)
    for b in range(K // (2 * BK)):
        j = b * BK + tl.arange(0, BK)
        p = tl.load(Q + m[:, None] * (K // 2) + j[None, :], m[:, None] < M, 0).to(tl.int32)
        a = A + r[None, :] * K + j[:, None]
        even = tl.load(a, r[None, :] < R, 0.)
        odd = tl.load(a + K // 2, r[None, :] < R, 0.)
        lo = (((p & 15) ^ 8) - 8).to(even.dtype)
        hi = (p >> 4).to(odd.dtype)
        acc = tl.dot(lo, even, acc)
        acc = tl.dot(hi, odd, acc)
    s = tl.load(S + m, m < M, 0.)
    tl.store(H + m[:, None] * R + r[None, :], acc * s[:, None], (m[:, None] < M) & (r[None, :] < R))


def packed_down(hook, down, packed, x):
    from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard
    q, s, group = packed
    r, k = down.shape
    m = q.shape[0]
    if (q.dtype != torch.int8 or q.shape[1] * 2 != k or k % 128 or not q.is_contiguous()
            or s.numel() != m or not s.is_contiguous()):
        return torch.nn.functional.linear(x, down.to(dtype=x.dtype))
    cache = hook.rotated_down
    if cache is None or cache[0] is not down or cache[1:3] != (group, x.dtype):
        h = _build_hadamard(group, x.device)
        rot = down.float().reshape(-1, group) @ h.T
        a = rot.view(r, k // 2, 2).transpose(1, 2).contiguous().view(r, k).to(x.dtype)
        hook.rotated_down = (down, group, x.dtype, a)
    else:
        a = cache[3]
    hidden = x.new_empty((m, r))
    grid = (triton.cdiv(m, 32), triton.cdiv(r, 32))
    with torch.cuda.device(x.device):
        _packed_down[grid](q, s, a, hidden, m, r, k, 32, 32, 64, num_warps=2, num_stages=3)
    return hidden.view(*x.shape[:-1], r)
