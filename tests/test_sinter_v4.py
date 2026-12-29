"""Comprehensive unit & integration tests for frozen BVT v4 (``bvt_v4_n32k64``) support in Sinter.

Runnable via ``pytest`` or directly via ``PYTHONPATH=... python3 tests/test_sinter_v4.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from sinter import (
    CANONICAL_V4_P1_4K_D4_SHA256,
    CANONICAL_V4_P1_8K_D2_SHA256,
    CANONICAL_V4_P2_4K_D4_SHA256,
    SCHEMA_BVT_V4_STANDALONE,
    SINTER_PRESETS,
    V4_P1_4K_D4_F32,
    V4_P1_4K_D4_RMS,
    V4_P1_4K_D4_U16,
    V4_P1_8K_D2_F32,
    V4_P1_8K_D2_RMS,
    V4_P1_8K_D2_U16,
    V4_P2_4K_D4_F32,
    V4_P2_4K_D4_RMS,
    V4_P2_4K_D4_U16,
    V4_RATE_IDS,
    V4_RESONANT_PERM_MUL,
    V4_SIGN_XOR_HASH_MSB_D2,
    V4_SIGN_XOR_PAIR_MSB_SWAP,
    V4_S_BITS_FAST,
    V4_S_BITS_FLAGSHIP,
    V4_TILE_LAYOUT,
    build_v4_hyb_lut,
    decode_v4_windows_f32,
    decode_v4_windows_i8,
    encode_sinter_v4_matrix,
    encode_sinter_v4_vernier_matrix,
    expand_v4_lut_to_half2,
    extract_v4_windows_u32,
    fwht128_np,
    pack_block32_to_v4_rings,
    pack_v4_ring_u32,
    plan_mac_budget,
    quant_ring64_v4_wava,
    quantize_v4_lut_to_int8,
    resolve_v4_rate_id,
    save_sinter_v4_checkpoint,
    shard_v4_tp1_moe_to_tp2,
    unpack_v4_rings_to_block32,
    unpack_v4_superblocks_to_f32,
    unshard_v4_tp2_moe_to_tp1,
    v4_default_s_bits,
    v4_matrix_slab_bytes,
    v4_rate_spec,
    validate_v4_lut_u16,
    validate_v4_sign_xor_mode,
    verify_sinter_checkpoint,
    verify_sinter_v4_checkpoint,
)


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_canonical_v4_luts_sha256_and_fail_closed_validation() -> None:
    # Exact canonical MUL_0xCB622CEC SHA-256 digests
    sha_p1_8k = hashlib.sha256(V4_P1_8K_D2_U16.astype("<u2", copy=False).tobytes()).hexdigest()
    sha_p1_4k = hashlib.sha256(V4_P1_4K_D4_U16.astype("<u2", copy=False).tobytes()).hexdigest()
    sha_p2_4k = hashlib.sha256(V4_P2_4K_D4_U16.astype("<u2", copy=False).tobytes()).hexdigest()

    assert sha_p1_8k == CANONICAL_V4_P1_8K_D2_SHA256 == "40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49"
    assert sha_p1_4k == CANONICAL_V4_P1_4K_D4_SHA256 == "89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62"
    assert sha_p2_4k == CANONICAL_V4_P2_4K_D4_SHA256 == "2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4"

    assert V4_P1_8K_D2_U16.shape == (4096,)
    assert V4_P1_4K_D4_U16.shape == (2048,)
    assert V4_P2_4K_D4_U16.shape == (2048,)

    # Strict non-negative & zero-NaN byte checks
    for lut, mode, sha in [
        (V4_P1_8K_D2_U16, V4_SIGN_XOR_HASH_MSB_D2, CANONICAL_V4_P1_8K_D2_SHA256),
        (V4_P1_4K_D4_U16, V4_SIGN_XOR_PAIR_MSB_SWAP, CANONICAL_V4_P1_4K_D4_SHA256),
        (V4_P2_4K_D4_U16, V4_SIGN_XOR_PAIR_MSB_SWAP, CANONICAL_V4_P2_4K_D4_SHA256),
    ]:
        validated = validate_v4_lut_u16(lut, mode, expected_sha256=sha)
        assert np.array_equal(validated, lut)
        lo = lut & np.uint16(0xFF)
        hi = (lut >> np.uint16(8)) & np.uint16(0xFF)
        assert bool((lo < np.uint16(0x80)).all() and (hi < np.uint16(0x80)).all())
        assert not bool(((lo & np.uint16(0x7F)) == np.uint16(0x7F)).any())
        assert not bool(((hi & np.uint16(0x7F)) == np.uint16(0x7F)).any())

    # Fail-closed: reject legacy "pair_msb"
    _assert_raises(ValueError, validate_v4_sign_xor_mode, "pair_msb")
    _assert_raises(ValueError, validate_v4_lut_u16, V4_P1_8K_D2_U16, "pair_msb")
    _assert_raises(ValueError, validate_v4_lut_u16, V4_P1_4K_D4_U16, "pair_msb")

    # Fail-closed: reject buggy golden-ratio resonant 0x9E3779B1 LUTs
    res_8k, _, _ = build_v4_hyb_lut(12, is_d4=False, sigma=16.0, perm_mul=V4_RESONANT_PERM_MUL)
    res_4k, _, _ = build_v4_hyb_lut(11, is_d4=True, sigma=16.0, perm_mul=V4_RESONANT_PERM_MUL)
    _assert_raises(ValueError, validate_v4_lut_u16, res_8k, V4_SIGN_XOR_HASH_MSB_D2)
    _assert_raises(ValueError, validate_v4_lut_u16, res_4k, V4_SIGN_XOR_PAIR_MSB_SWAP)

    # Fail-closed: reject NaN bytes, negative bytes, wrong length, wrong SHA
    bad_nan = V4_P1_8K_D2_U16.copy()
    bad_nan[7] = np.uint16(0x007F)
    _assert_raises(ValueError, validate_v4_lut_u16, bad_nan, V4_SIGN_XOR_HASH_MSB_D2)
    bad_neg = V4_P1_8K_D2_U16.copy()
    bad_neg[7] = np.uint16(0x8000)
    _assert_raises(ValueError, validate_v4_lut_u16, bad_neg, V4_SIGN_XOR_HASH_MSB_D2)
    _assert_raises(ValueError, validate_v4_lut_u16, V4_P1_4K_D4_U16, V4_SIGN_XOR_HASH_MSB_D2)
    _assert_raises(
        ValueError,
        validate_v4_lut_u16,
        V4_P1_8K_D2_U16,
        V4_SIGN_XOR_HASH_MSB_D2,
        expected_sha256="0" * 64,
    )

    # Fail-closed: reject reserved rate_ids 2 and 4
    _assert_raises(ValueError, resolve_v4_rate_id, 2)
    _assert_raises(ValueError, resolve_v4_rate_id, 4)
    _assert_raises(ValueError, resolve_v4_rate_id, 99)
    assert tuple(v4_rate_spec(r).s_bits_fast for r in V4_RATE_IDS) == V4_S_BITS_FAST
    assert tuple(v4_rate_spec(r).s_bits_flagship for r in V4_RATE_IDS) == V4_S_BITS_FLAGSHIP


def test_apple10_v4_lut_expanders_half2_and_unsigned_int8() -> None:
    for name, lut_u16, lut_f32, mode, min_sqnr in [
        ("P1_8K_D2", V4_P1_8K_D2_U16, V4_P1_8K_D2_F32, V4_SIGN_XOR_HASH_MSB_D2, 46.0),
        ("P1_4K_D4", V4_P1_4K_D4_U16, V4_P1_4K_D4_F32, V4_SIGN_XOR_PAIR_MSB_SWAP, 46.0),
        ("P2_4K_D4", V4_P2_4K_D4_U16, V4_P2_4K_D4_F32, V4_SIGN_XOR_PAIR_MSB_SWAP, 40.5),
    ]:
        h2 = expand_v4_lut_to_half2(lut_u16)
        assert h2.dtype == np.float16
        assert h2.shape == lut_f32.shape
        assert bool((h2 >= 0).all())
        assert float(np.max(np.abs(h2.astype(np.float32) - lut_f32))) == 0.0

        q_i8, scale = quantize_v4_lut_to_int8(lut_u16)
        assert q_i8.dtype == np.int8
        assert q_i8.shape == lut_f32.shape
        assert int(q_i8.min()) >= 0 and int(q_i8.max()) <= 127
        recon = q_i8.astype(np.float64) * scale
        sig = float(np.mean(lut_f32.astype(np.float64) ** 2))
        err = float(np.mean((lut_f32.astype(np.float64) - recon) ** 2))
        sqnr = 10.0 * math.log10(sig / err)
        print(f"  [V4 LUT i8] {name}: scale={scale:.6f}, SQNR={sqnr:.2f} dB")
        assert sqnr >= min_sqnr, f"{name} i8 SQNR {sqnr:.2f} dB < {min_sqnr}"

        # Verify decode_v4_windows_i8 never overflows -128 when negated by h[30..31]
        wins = np.arange(4096, dtype=np.uint32)
        dec_i8 = decode_v4_windows_i8(wins, q_i8, mode)
        dec_i8_from_u16 = decode_v4_windows_i8(wins, lut_u16, mode)
        assert np.array_equal(dec_i8, dec_i8_from_u16)
        assert dec_i8.dtype == np.int8
        assert int(dec_i8.min()) >= -127 and int(dec_i8.max()) <= 127


def test_bit_exact_roundtrip_all_rates_modes_schedules_and_L17_L18() -> None:
    rng = np.random.default_rng(2026)

    # 1. Exact circular bit-packing roundtrip across all 6 rates (Fast & Flagship) + L=17, L=18
    configs = []
    for rid in V4_RATE_IDS:
        sp = v4_rate_spec(rid)
        configs.append((sp.name + "_FAST", sp.k_step, sp.s_bits_fast))
        if sp.s_bits_flagship != sp.s_bits_fast:
            configs.append((sp.name + "_FLAGSHIP", sp.k_step, sp.s_bits_flagship))
    # Future-proof L=17 and L=18 window extraction checks
    configs.extend([
        ("L17_k6_s11", 6, 11),
        ("L18_k6_s12", 6, 12),
        ("L18_k8_s10", 8, 10),
    ])
    for label, ks, sb in configs:
        v = rng.integers(0, 1 << ks, size=(12, 64), dtype=np.uint32)
        words = pack_v4_ring_u32(v, ks, sb)
        assert words.dtype == np.uint32 and words.shape == (12, 2 * ks)
        wins = extract_v4_windows_u32(words, ks, sb, D=64)
        assert wins.dtype == np.uint32 and wins.shape == (12, 64)
        assert np.array_equal(wins >> np.uint32(sb), v), f"v mismatch {label}"
        s_cur = wins & np.uint32((1 << sb) - 1)
        s_prev_next = np.roll(wins >> np.uint32(ks), 1, axis=-1)
        assert np.array_equal(s_cur, s_prev_next), f"circular closure mismatch {label}"

    # 2. Full WAVA encode -> pack_v4_ring_u32 -> extract_v4_windows_u32 -> decode_v4_windows_f32
    #    across all 6 rates, both modes, Fast & Flagship s_bits (0.0 max diff!)
    x_rings = rng.standard_normal((8, 128)).astype(np.float32)
    h_w = rng.uniform(0.5, 2.0, size=(128,)).astype(np.float32)
    for mode, lut, rms in [
        (V4_SIGN_XOR_HASH_MSB_D2, V4_P1_8K_D2_U16, V4_P1_8K_D2_RMS),
        (V4_SIGN_XOR_PAIR_MSB_SWAP, V4_P1_4K_D4_U16, V4_P1_4K_D4_RMS),
    ]:
        for rid in V4_RATE_IDS:
            sp = v4_rate_spec(rid)
            s_list = sorted({sp.s_bits_fast, sp.s_bits_flagship})
            for sb in s_list:
                q_u, v_steps = quant_ring64_v4_wava(
                    x_rings, h_w, sp.k_step, sb, lut, mode, rms, wava_revs=2
                )
                assert v_steps is not None and v_steps.shape == (8, 64)
                words = pack_v4_ring_u32(v_steps, sp.k_step, sb)
                wins = extract_v4_windows_u32(words, sp.k_step, sb, D=64)
                q_dec = decode_v4_windows_f32(wins, lut, mode).reshape(8, 128) / np.float32(rms)
                max_diff = float(np.max(np.abs(q_u - q_dec)))
                assert max_diff == 0.0, f"WAVA roundtrip fail {mode} {sp.name} s_bits={sb}: {max_diff}"


def test_tp2_tp1_moe_resharding_and_k224_padding() -> None:
    rng = np.random.default_rng(777)

    # 1. Exact K % 64 == 32 (K=224, guard_k32_b=True) and N % 32 != 0 (N=45) padding roundtrip
    W_tail = rng.standard_normal((45, 224)).astype(np.float32)
    res_tail = encode_sinter_v4_matrix(
        W_tail, "R400", scale_iters=1, apply_h128=False
    )
    assert res_tail["guard_k32_b"] is True
    # N_pad=64 -> 2, K_pad=256 -> 8 (7 active + 1 zero-padded k32_b), 8 rings, 2*8=16 u32
    assert res_tail["superblocks_u32"].shape == (2, 8, 8, 16)
    assert np.all(res_tail["superblocks_u32"][:, 7, :, :] == 0)
    q_dec_tail = unpack_v4_superblocks_to_f32(
        res_tail["superblocks_u32"],
        "R400",
        sign_xor_mode=V4_SIGN_XOR_HASH_MSB_D2,
        rows=45,
        cols=224,
        guard_k32_b=True,
    )
    w_hat_rt = q_dec_tail * res_tail["row_scale_fp16"].astype(np.float32)[:, None]
    assert float(np.max(np.abs(w_hat_rt - res_tail["W_hat"]))) == 0.0

    # Block32 ring pack/unpack exactness for N % 32 != 0
    blk = rng.standard_normal((37, 32)).astype(np.float32)
    assert np.array_equal(unpack_v4_rings_to_block32(pack_block32_to_v4_rings(blk), rows=37), blk)

    # 2. Bit-exact TP2 <-> TP1 hyb_n32k64 MoE re-sharding (I_local = 128, multiple of 64)
    E, H, I_full = 4, 256, 256  # I_local = 128
    w1_rates = np.array([0, 1, 3, 5], dtype=np.uint8)
    w2_rates = np.array([1, 3, 6, 7], dtype=np.uint8)
    for gated in (True, False):
        fc1_full = 2 * I_full if gated else I_full
        w1_slabs, w2_slabs = [], []
        w1_offs = np.empty((E,), dtype=np.int64)
        w2_offs = np.empty((E,), dtype=np.int64)
        c1 = c2 = 0
        for e in range(E):
            b1 = v4_matrix_slab_bytes(fc1_full, H, int(w1_rates[e]))
            b2 = v4_matrix_slab_bytes(H, I_full, int(w2_rates[e]))
            w1_offs[e], w2_offs[e] = c1, c2
            c1 += b1
            c2 += b2
            w1_slabs.append(rng.integers(0, 256, size=(b1,), dtype=np.uint8))
            w2_slabs.append(rng.integers(0, 256, size=(b2,), dtype=np.uint8))

        tp1 = {
            "w1_codes": np.concatenate(w1_slabs),
            "w1_expert_offsets": w1_offs,
            "w1_expert_rates": w1_rates.copy(),
            "w1_row_scales": rng.uniform(0.05, 0.5, size=(E, fc1_full)).astype(np.float16),
            "w2_codes": np.concatenate(w2_slabs),
            "w2_expert_offsets": w2_offs,
            "w2_expert_rates": w2_rates.copy(),
            "w2_row_scales": rng.uniform(0.05, 0.5, size=(E, H)).astype(np.float16),
            "codebook_lut_u16": V4_P1_8K_D2_U16.copy(),
        }
        r0, r1 = shard_v4_tp1_moe_to_tp2(tp1, hidden_in=H, inter_full=I_full, gated=gated)
        merged = unshard_v4_tp2_moe_to_tp1(r0, r1, hidden_in=H, inter_local=I_full // 2, gated=gated)
        for key in tp1:
            assert np.array_equal(tp1[key], merged[key]), f"v4 TP2<->TP1 mismatch on {key} gated={gated}"

        # Also check 0.0 decoded W2 parity across rank0 + rank1 concat along K
        for e in range(E):
            rid2 = int(w2_rates[e])
            sp2 = v4_rate_spec(rid2)
            o_full = int(tp1["w2_expert_offsets"][e])
            n_full = v4_matrix_slab_bytes(H, I_full, rid2)
            sb_full = tp1["w2_codes"][o_full : o_full + n_full].view("<u4").reshape(H // 32, I_full // 32, 8, sp2.ring_words)
            w2_full = unpack_v4_superblocks_to_f32(sb_full, rid2)

            o_r0, o_r1 = int(r0["w2_expert_offsets"][e]), int(r1["w2_expert_offsets"][e])
            n_loc = v4_matrix_slab_bytes(H, I_full // 2, rid2)
            sb_r0 = r0["w2_codes"][o_r0 : o_r0 + n_loc].view("<u4").reshape(H // 32, (I_full // 2) // 32, 8, sp2.ring_words)
            sb_r1 = r1["w2_codes"][o_r1 : o_r1 + n_loc].view("<u4").reshape(H // 32, (I_full // 2) // 32, 8, sp2.ring_words)
            w2_cat = np.concatenate(
                [unpack_v4_superblocks_to_f32(sb_r0, rid2), unpack_v4_superblocks_to_f32(sb_r1, rid2)],
                axis=1,
            )
            assert float(np.max(np.abs(w2_full - w2_cat))) == 0.0

    # Fail-closed guards: I_local % 64 != 0 AND K % 128 != 0
    _assert_raises(ValueError, shard_v4_tp1_moe_to_tp2, tp1, hidden_in=256, inter_full=192)  # I_local=96
    _assert_raises(ValueError, shard_v4_tp1_moe_to_tp2, tp1, hidden_in=192, inter_full=256)  # K=192
    _assert_raises(ValueError, unshard_v4_tp2_moe_to_tp1, r0, r1, hidden_in=256, inter_local=96)
    _assert_raises(ValueError, unshard_v4_tp2_moe_to_tp1, r0, r1, hidden_in=192, inter_local=128)


def test_single_plane_and_coupled_vernier_ldlq_sqnr() -> None:
    rng = np.random.default_rng(123)
    W = rng.standard_normal((32, 256)).astype(np.float32)

    # 1. Single-plane N(0,1) SQNR across R200, R300, R400 + 0.0 superblock roundtrip
    rate_floors = [
        ("R200", 11.2),
        ("R300", 17.0),
        ("R400", 22.8),
    ]
    for rname, min_db in rate_floors:
        t0 = time.perf_counter()
        res = encode_sinter_v4_matrix(W, rname, scale_iters=2)
        dt = time.perf_counter() - t0
        print(f"  [V4 Single-Plane] {rname}: NMSE={res['nmse']:.6f}  SQNR={res['sqnr_db']:.2f} dB  ({dt:.2f}s)")
        assert res["sqnr_db"] >= min_db, f"{rname} SQNR={res['sqnr_db']:.2f} dB < {min_db} dB"

        q_dec = unpack_v4_superblocks_to_f32(
            res["superblocks_u32"],
            rname,
            sign_xor_mode=res["sign_xor_mode"],
            s_bits=res["s_bits"],
            rows=W.shape[0],
            cols=W.shape[1],
        )
        w_hat_rt = fwht128_np(q_dec * res["row_scale_fp16"].astype(np.float32)[:, None])
        assert float(np.max(np.abs(w_hat_rt - res["W_hat"]))) == 0.0

    # 2. Coupled Per-Block Vernier (R250+R250, delta=2) strictly beats naive sequential dual-plane
    #    on a strongly correlated Hessian (rank-deficient / spiked covariance)!
    W_v = rng.standard_normal((32, 128)).astype(np.float32)
    # Build strongly correlated Hessian H_in (effective rank << 128 so LDLQ feedback matters strongly!)
    A = rng.standard_normal((24, 128)).astype(np.float32)
    H_corr = (A.T @ A) / 24.0 + 0.005 * np.eye(128, dtype=np.float32)

    # Coupled per-block Vernier (5.0 bpw: R250 + R250, delta=2)
    res_coupled = encode_sinter_v4_vernier_matrix(
        W_v, "R250", "R250", delta=2, H_in=H_corr, scale_iters=2
    )
    # Verify 0.0 bit-exact Vernier decode parity
    q1_dec = unpack_v4_superblocks_to_f32(
        res_coupled["superblocks_u32"],
        "R250",
        lut_u16=V4_P1_4K_D4_U16,
        sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP,
        s_bits=res_coupled["s_bits"],
        rows=32,
        cols=128,
    )
    q2_dec = unpack_v4_superblocks_to_f32(
        res_coupled["superblocks_plane2_u32"],
        "R250",
        lut_u16=V4_P2_4K_D4_U16,
        sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP,
        s_bits=res_coupled["s_bits2"],
        rows=32,
        cols=128,
    )
    w_hat_v_rt = fwht128_np(
        res_coupled["row_scale_fp16"].astype(np.float32)[:, None] * (q1_dec + np.float32(2.0**-2) * q2_dec)
    )
    assert float(np.max(np.abs(w_hat_v_rt - res_coupled["W_hat"]))) == 0.0

    # Naive sequential dual-plane baseline: run full LDLQ for Plane 1 first, then quantize residual in Plane 2
    res_p1 = encode_sinter_v4_matrix(
        W_v, "R250", sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP, H_in=H_corr, scale_iters=2
    )
    # Quantize Plane 2 on residual using same shared FP16 row_scale * 2^-2 hardware contract
    W_rot = fwht128_np(W_v)
    rs1 = res_p1["row_scale_fp16"].astype(np.float32)
    res1_for_p2 = ((W_rot / rs1[:, None]) - res_p1["Q_e4m3"]) * np.float32(4.0)
    # Naive sequential LDLQ on Plane 2 residual (after Plane 1 already propagated its large error!)
    res_p2 = encode_sinter_v4_matrix(
        fwht128_np(res1_for_p2),
        "R250",
        sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP,
        lut_u16=V4_P2_4K_D4_U16,
        H_in=H_corr,
        scale_iters=1,
    )
    W_hat_seq = fwht128_np(rs1[:, None] * (res_p1["Q_e4m3"] + np.float32(0.25) * res_p2["Q_e4m3"]))

    e_coupled = W_v - res_coupled["W_hat"]
    e_seq = W_v - W_hat_seq
    sig_h = float(np.sum((W_v @ H_corr) * W_v))
    hsqnr_coupled = 10.0 * math.log10(sig_h / max(float(np.sum((e_coupled @ H_corr) * e_coupled)), 1e-18))
    hsqnr_seq = 10.0 * math.log10(sig_h / max(float(np.sum((e_seq @ H_corr) * e_seq)), 1e-18))
    gain_db = hsqnr_coupled - hsqnr_seq
    print(
        f"  [V4 Coupled Vernier 5.0bpw] coupled H-SQNR={hsqnr_coupled:.2f} dB vs "
        f"naive sequential={hsqnr_seq:.2f} dB (gain = +{gain_db:.2f} dB)"
    )
    assert hsqnr_coupled > hsqnr_seq + 0.5, (
        f"Expected coupled Vernier ({hsqnr_coupled:.2f} dB) to strictly beat naive sequential ({hsqnr_seq:.2f} dB)"
    )


def test_v4_checkpoint_io_preset_and_cli() -> None:
    # 1. muse-glimmer-400bpw preset check
    assert "muse-glimmer-400bpw" in SINTER_PRESETS
    plan = plan_mac_budget("muse-glimmer-400bpw")
    assert plan["target_bpw"] == 4.0
    assert plan["sinter_params_b"] == 25.16
    assert plan["non_sinter_gib"] == 8.6
    assert plan["fits_in_budget"] is True
    assert 19.5 <= plan["total_resident_gib"] <= 21.0
    print(
        f"  [Preset] muse-glimmer-400bpw: total={plan['total_resident_gib']:.2f} GiB, "
        f"headroom={plan['kv_headroom_gib']:.2f} GiB"
    )

    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(314)
        W = rng.standard_normal((32, 128)).astype(np.float32)
        w_npy = tmp / "w.npy"
        np.save(w_npy, W)

        # 2. CLI encode-matrix --abi v4 (single-plane R400, hash_msb_d2)
        ckpt_v4 = tmp / "ckpt_v4_r400"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sinter",
                "encode-matrix",
                "--abi",
                "v4",
                "--input",
                str(w_npy),
                "--output",
                str(ckpt_v4),
                "--rate",
                "R400",
                "--scale-iters",
                "1",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )

        # CLI verify (auto-dispatches to verify_sinter_v4_checkpoint)
        proc_ver = subprocess.run(
            [sys.executable, "-m", "sinter", "verify", str(ckpt_v4), "--json"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        ver_json = json.loads(proc_ver.stdout)
        assert ver_json["ok"] is True
        assert ver_json["schema"] == SCHEMA_BVT_V4_STANDALONE
        assert ver_json["tile_layout"] == V4_TILE_LAYOUT
        assert ver_json["sign_xor_mode"] == V4_SIGN_XOR_HASH_MSB_D2
        assert ver_json["lut_sha256"] == CANONICAL_V4_P1_8K_D2_SHA256

        # CLI inspect
        proc_ins = subprocess.run(
            [sys.executable, "-m", "sinter", "inspect", str(ckpt_v4), "--json"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        ins_json = json.loads(proc_ins.stdout)
        assert ins_json["verification"]["ok"] is True

        # 3. CLI encode-matrix --abi v4 with Coupled Vernier (--vernier-rate2 R250 --vernier-delta 2)
        ckpt_vernier = tmp / "ckpt_v4_vernier"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sinter",
                "encode-matrix",
                "--abi",
                "v4",
                "--input",
                str(w_npy),
                "--output",
                str(ckpt_vernier),
                "--rate",
                "R250",
                "--vernier-rate2",
                "R250",
                "--vernier-delta",
                "2",
                "--scale-iters",
                "1",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        ver_v = verify_sinter_checkpoint(ckpt_vernier)
        assert ver_v["ok"] is True
        assert ver_v["sign_xor_mode"] == V4_SIGN_XOR_PAIR_MSB_SWAP
        assert ver_v["lut_sha256"] == CANONICAL_V4_P1_4K_D4_SHA256
        assert ver_v["lut_plane2_sha256"] == CANONICAL_V4_P2_4K_D4_SHA256

        # 4. Fail-closed verification: tamper manifest sign_xor_mode -> "pair_msb" must FAIL!
        m_path = ckpt_v4 / "bvt_manifest.json"
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["sign_xor_mode"] = "pair_msb"
        m_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        bad_rep = verify_sinter_v4_checkpoint(ckpt_v4)
        assert bad_rep["ok"] is False
        assert any("pair_msb" in e for e in bad_rep["errors"])

        # Direct API save_sinter_v4_checkpoint rejects legacy "pair_msb" fail-closed
        _assert_raises(
            ValueError,
            save_sinter_v4_checkpoint,
            tmp / "ckpt_bad",
            tensors={"row_scale_fp16": np.ones((32,), dtype=np.float16)},
            sign_xor_mode="pair_msb",
        )


def _run_all() -> None:
    tests = [
        test_canonical_v4_luts_sha256_and_fail_closed_validation,
        test_apple10_v4_lut_expanders_half2_and_unsigned_int8,
        test_bit_exact_roundtrip_all_rates_modes_schedules_and_L17_L18,
        test_tp2_tp1_moe_resharding_and_k224_padding,
        test_single_plane_and_coupled_vernier_ldlq_sqnr,
        test_v4_checkpoint_io_preset_and_cli,
    ]
    t_start = time.perf_counter()
    for fn in tests:
        t0 = time.perf_counter()
        print(f"RUN  {fn.__name__} ...")
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.2f}s)")
    print(f"\nALL {len(tests)}/{len(tests)} BVT v4 TESTS PASSED in {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    _run_all()
