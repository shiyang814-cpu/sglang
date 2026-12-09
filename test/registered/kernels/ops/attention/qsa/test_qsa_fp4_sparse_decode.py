# SPDX-License-Identifier: Apache-2.0
"""Accuracy, determinism, and CUDA graph tests for in-place QSA sparse decode."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.qsa_fp4_sparse_decode import qsa_fp4_sparse_decode
from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    _native_fp4_sparse_decode_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() in ((9, 0), (12, 0))
    ),
    reason="SM90 or SM120 required",
)

HQ, HKV, D, TOPK, CTX = 16, 2, 256, 2051, 4096


def test_native_sparse_decode_supported():
    assert _native_fp4_sparse_decode_supported()
    assert _native_fp4_sparse_decode_supported(fp4=False) == (
        torch.cuda.get_device_capability() == (12, 0)
    )


def _setup(rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    slots = CTX + 64
    codes = [
        torch.randint(
            0,
            256,
            (slots, HKV, D // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        for _ in range(2)
    ]
    scales = [
        (torch.rand(slots, HKV, D // 16, device="cuda", generator=gen) * 0.05 + 0.01)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        for _ in range(2)
    ]
    # Two requests with different slot mappings, alternating across the rows, so a
    # row that read another request's KV would miss the reference.
    req_to_token = torch.stack(
        [torch.randperm(slots, device="cuda", generator=gen)[:CTX] for _ in range(2)]
    ).to(torch.int32)
    row_req = (torch.arange(rows, device="cuda") + 1).remainder(2).to(torch.int32)
    seq = torch.full(
        (rows,), CTX - rows, dtype=torch.int32, device="cuda"
    ) + torch.arange(rows, dtype=torch.int32, device="cuda")
    idx = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
    for r in range(rows):
        # Rows keep a shrinking valid prefix, and the last entry of row 0 is past its length.
        n = min(TOPK - 3 * r, int(seq[r]))
        idx[r, :n] = torch.sort(
            torch.randperm(int(seq[r]), device="cuda", generator=gen)[:n]
        )[0].to(torch.int32)
    idx[0, -1] = int(seq[0]) + 1
    q = torch.randn(rows, HQ, D, device="cuda", generator=gen).to(torch.bfloat16)
    return q, codes, scales, req_to_token, row_req, seq, idx


def _to_hnd(pool, page=64):
    # SGLANG_USE_HND_KVCACHE layout [pages, heads_kv, page, D] of a token-major pool.
    slots, heads, dim = pool.shape
    return pool.view(slots // page, page, heads, dim).transpose(1, 2).contiguous()


def _reference(q, k, v, req_to_token, row_req, seq, idx):
    rows = q.shape[0]
    out = torch.empty(rows, HQ, D, device="cuda")
    for r in range(rows):
        pos = idx[r][(idx[r] >= 0) & (idx[r] < seq[r])].long()
        sl = req_to_token[int(row_req[r]), pos].long()
        kr, vr = k[sl].float(), v[sl].float()
        for h in range(HQ):
            s = (q[r, h].float() @ kr[:, h // (HQ // HKV)].T) * D**-0.5
            out[r, h] = torch.softmax(s, -1) @ vr[:, h // (HQ // HKV)]
    return out


# FP4 and BF16 pools at the NEXTN (4) and DFlash (8) verify widths; the gather +
# FlashInfer XQA path it replaces is 0.42-0.45% off the same reference.
@pytest.mark.parametrize("pool", ["fp4", "bf16", "bf16_hnd"])
@pytest.mark.parametrize("rows", [1, 4, 8])
@torch.inference_mode()
def test_qsa_sparse_decode_matches_reference(pool, rows):
    q, (kc, vc), (ks, vs), req_to_token, row_req, seq, idx = _setup(rows, seed=rows)
    kb, vb = dequantize_compressed_kv_fp4(kc, ks), dequantize_compressed_kv_fp4(vc, vs)
    if pool == "fp4":
        args = (q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5)
    else:
        kp, vp = (_to_hnd(kb), _to_hnd(vb)) if pool == "bf16_hnd" else (kb, vb)
        args = (q, kp, vp, None, None, req_to_token, row_req, idx, seq, D**-0.5)
    out = qsa_fp4_sparse_decode(*args)
    ref = _reference(q, kb, vb, req_to_token, row_req, seq, idx)
    assert (out.float() - ref).abs().max() <= 6e-3 * ref.abs().max()
    assert torch.equal(qsa_fp4_sparse_decode(*args), out)


# A row's result must not change when other rows push the launch past the
# wider-split threshold.
@torch.inference_mode()
def test_qsa_sparse_decode_batch_invariant():
    q, (kc, vc), (ks, vs), req_to_token, row_req, seq, idx = _setup(8, seed=7)

    def run(rows, batch_invariant):
        return qsa_fp4_sparse_decode(
            q[:rows],
            kc,
            vc,
            ks,
            vs,
            req_to_token,
            row_req[:rows],
            idx[:rows],
            seq[:rows],
            D**-0.5,
            batch_invariant=batch_invariant,
        )

    assert torch.equal(run(4, True), run(8, True)[:4])
    assert not torch.equal(run(4, False), run(8, False)[:4])


@torch.inference_mode()
def test_qsa_sparse_decode_cuda_graph():
    q, (kc, vc), (ks, vs), req_to_token, row_req, seq, idx = _setup(8, seed=42)
    args = (q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5)
    expected = qsa_fp4_sparse_decode(*args)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = qsa_fp4_sparse_decode(*args)
    g.replay()
    assert torch.equal(captured, expected)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)),
    reason="SM90 required",
)
@torch.inference_mode()
def test_sm90_fp4_pair_all_codes_and_finite_scales():
    import triton
    import triton.language as tl

    from sglang.kernels.ops.attention.qsa_fp4_sparse_decode import (
        _decode_fp4_pair_sm90,
    )

    @triton.jit
    def decode(C, S, O, N: tl.constexpr):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        c = tl.load(C + i, mask=i < N, other=0).to(tl.int32)
        s = tl.load(S + i, mask=i < N, other=0).to(tl.int32)
        lo, hi = _decode_fp4_pair_sm90(c, s)
        tl.store(O + 2 * i, lo, mask=i < N)
        tl.store(O + 2 * i + 1, hi, mask=i < N)

    codes = (
        torch.arange(256, device="cuda", dtype=torch.int32)
        .repeat_interleave(254)
        .byte()
    )
    finite = torch.arange(256, device="cuda", dtype=torch.int32)
    finite = finite[(finite != 127) & (finite != 255)].byte()
    scales = finite.repeat(256)
    out = torch.empty(codes.numel() * 2, dtype=torch.bfloat16, device="cuda")
    decode[(triton.cdiv(codes.numel(), 256),)](codes, scales, out, codes.numel())
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device="cuda",
    )
    scale = scales.view(torch.float8_e4m3fn).float()
    ref = (
        torch.stack(
            (lut[(codes & 15).long()] * scale, lut[(codes >> 4).long()] * scale), dim=-1
        )
        .bfloat16()
        .reshape(-1)
    )
    assert torch.equal(out, ref)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)),
    reason="SM90 required",
)
@pytest.mark.parametrize("rows", [1, 8, 32])
@pytest.mark.parametrize("batch_invariant", [False, True])
@torch.inference_mode()
def test_sm90_fp4_sparse_decode_preserves_generic_output(
    monkeypatch, rows, batch_invariant
):
    q, (kc, vc), (ks, vs), req, row_req, seq, idx = _setup(rows, seed=20261210)
    # Exercise masked selections and noncontiguous request/index row strides.
    if rows > 1:
        idx[-1] = -1
    idx = torch.stack((idx, idx), dim=1)[:, 0]
    req = torch.stack((req, req), dim=1)[:, 0]
    args = (q, kc, vc, ks, vs, req, row_req, idx, seq, D**-0.5)
    monkeypatch.setenv("SGLANG_QSA_FP4_SM90_KERNEL", "0")
    baseline = qsa_fp4_sparse_decode(*args, batch_invariant=batch_invariant)
    monkeypatch.setenv("SGLANG_QSA_FP4_SM90_KERNEL", "1")
    out = qsa_fp4_sparse_decode(*args, batch_invariant=batch_invariant)
    assert torch.isfinite(out).all()
    assert torch.equal(out, baseline)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
