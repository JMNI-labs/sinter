"""Comprehensive unit & integration tests for BVT v4 ``HYB-INT8`` (``bvt_pair_int8_v1``) in Sinter.

Runnable via ``pytest`` or directly via ``PYTHONPATH=... python3 tests/test_sinter_v4_int8.py``
(and under ``python3 -O``: all checks use explicit raises rather than stripped ``assert``).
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
    CANONICAL_V4_INT8_2K_D4_SHA256,
    CANONICAL_V4_INT8_4K_D4_SHA256,
    CANONICAL_V4_INT8_8K_D2_POC_SHA256,
    CANONICAL_V4_INT8_8K_D2_SHA256,
    CODEC_CONTRACT_V4,
    CODEC_CONTRACT_V4_INT8,
    HYB_HADD,
    HYB_HMUL,
    SCHEMA_BVT_V4_STANDALONE,
    V4_E4M3_CODEC_TOKEN,
    V4_INT8_2K_D4_RMS,
    V4_INT8_2K_D4_S8,
    V4_INT8_2K_D4_SHA256,
    V4_INT8_2K_D4_U16,
    V4_INT8_4K_D4_RMS,
    V4_INT8_4K_D4_S8,
    V4_INT8_4K_D4_SHA256,
    V4_INT8_4K_D4_U16,
    V4_INT8_8K_D2_POC_RMS,
    V4_INT8_8K_D2_POC_S8,
    V4_INT8_8K_D2_POC_SHA256,
    V4_INT8_8K_D2_POC_U16,
    V4_INT8_8K_D2_RMS,
    V4_INT8_8K_D2_S8,
    V4_INT8_8K_D2_SHA256,
    V4_INT8_8K_D2_U16,
    V4_INT8_CODEC_CONTRACT,
    V4_INT8_CODEC_TOKEN,
    V4_INT8_ROW_SCALE_MODE,
    V4_P1_8K_D2_U16,
    V4_P1_SIGMA,
    V4_RATE_IDS,
    V4_RESONANT_PERM_MUL,
    V4_SIGN_XOR_HASH_MSB_D2,
    V4_SIGN_XOR_PAIR_MSB_SWAP,
    V4_S_BITS_FAST,
    V4_S_BITS_FLAGSHIP,
    V4_TILE_LAYOUT,
    build_v4_hyb_lut,
    build_v4_int8_lut,
    build_v4_int8_poc_lut,
    decode_v4_int8_lut_u16_to_s8,
    decode_v4_int8_windows_f32,
    decode_v4_int8_windows_s8,
    default_v4_int8_lut_for_mode,
    expand_v4_int8_lut_half2,
    extract_v4_windows_u32,
    fwht128_np,
    inspect_sinter_path,
    load_safetensors,
    pack_v4_ring_u32,
    quant_ring64_v4_int8_wava,
    quantize_matrix_v4_int8,
    resolve_v4_rate_id,
    save_safetensors,
    save_sinter_v4_checkpoint,
    shard_v4_tp1_moe_to_tp2,
    unpack_v4_int8_superblocks_to_f32,
    unpack_v4_int8_superblocks_to_s8,
    unshard_v4_tp2_moe_to_tp1,
    v4_int8_lut_rms,
    v4_int8_manifest_metadata,
    v4_matrix_slab_bytes,
    v4_rate_spec,
    validate_v4_int8_lut,
    verify_sinter_checkpoint,
    verify_sinter_v4_checkpoint,
)


def _check(cond: bool, msg: str = "check failed") -> None:
    if not cond:
        raise AssertionError(msg)


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_canonical_int8_luts_sha256_rms_and_fail_closed_validation() -> None:
    # 1. Exact pinned SHA-256 digests & shapes for all 4 canonical HYB-INT8 LUTs
    expected = [
        (
            "8K_D2_POC",
            V4_INT8_8K_D2_POC_U16,
            V4_INT8_8K_D2_POC_S8,
            V4_INT8_8K_D2_POC_RMS,
            V4_INT8_8K_D2_POC_SHA256,
            CANONICAL_V4_INT8_8K_D2_POC_SHA256,
            "ec42bc5c6c6898350a8e83744d0d9cb9bb51ca7fd7b904ea600035bdc7c9ba4a",
            4096,
            V4_SIGN_XOR_HASH_MSB_D2,
        ),
        (
            "8K_D2",
            V4_INT8_8K_D2_U16,
            V4_INT8_8K_D2_S8,
            V4_INT8_8K_D2_RMS,
            V4_INT8_8K_D2_SHA256,
            CANONICAL_V4_INT8_8K_D2_SHA256,
            "a34cf997d569b32ca3ebe7ab69b4033eb8944c8fc383949f8c49e9938352bc68",
            4096,
            V4_SIGN_XOR_HASH_MSB_D2,
        ),
        (
            "4K_D4",
            V4_INT8_4K_D4_U16,
            V4_INT8_4K_D4_S8,
            V4_INT8_4K_D4_RMS,
            V4_INT8_4K_D4_SHA256,
            CANONICAL_V4_INT8_4K_D4_SHA256,
            "e24f4af1fb1b4037b21b320d2adca57383646806b24d935e41e9ecffd5e72fe5",
            2048,
            V4_SIGN_XOR_PAIR_MSB_SWAP,
        ),
        (
            "2K_D4",
            V4_INT8_2K_D4_U16,
            V4_INT8_2K_D4_S8,
            V4_INT8_2K_D4_RMS,
            V4_INT8_2K_D4_SHA256,
            CANONICAL_V4_INT8_2K_D4_SHA256,
            "1d04bd3a1e3c347530c909e6c78a778104806376d05625b7da2552ed7c0af0fd",
            1024,
            V4_SIGN_XOR_PAIR_MSB_SWAP,
        ),
    ]

    for name, lut_u16, lut_s8, rms, sha_alias, sha_const, sha_lit, n_entries, mode in expected:
        actual_sha = hashlib.sha256(lut_u16.astype("<u2", copy=False).tobytes()).hexdigest()
        _check(actual_sha == sha_alias == sha_const == sha_lit, f"{name} SHA-256 mismatch: {actual_sha}")
        _check(lut_u16.dtype == np.uint16 and lut_u16.shape == (n_entries,), f"{name} u16 shape/dtype")
        _check(lut_s8.dtype == np.int8 and lut_s8.shape == (n_entries, 2), f"{name} s8 shape/dtype")
        # Strict u7|u7 invariant: bit-7 == 0 on every byte
        _check(not bool((lut_u16 & np.uint16(0x8080)).any()), f"{name} violated (lut & 0x8080) == 0")
        _check(int(lut_s8.min()) >= 0 and int(lut_s8.max()) <= 127, f"{name} s8 out of [0..127]")
        _check(np.array_equal(decode_v4_int8_lut_u16_to_s8(lut_u16), lut_s8), f"{name} decode mismatch")
        _check(abs(v4_int8_lut_rms(lut_u16) - rms) < 1e-12, f"{name} RMS mismatch")
        validated = validate_v4_int8_lut(lut_u16, mode, expected_sha256=sha_lit)
        _check(np.array_equal(validated, lut_u16), f"{name} validate roundtrip")

        # Lossless FP16 expansion across [0..127] and signed [-127..127]
        h2 = expand_v4_int8_lut_half2(lut_u16)
        _check(h2.dtype == np.float16 and h2.shape == (n_entries, 2), f"{name} half2 shape/dtype")
        _check(float(np.max(np.abs(h2.astype(np.float32) - lut_s8.astype(np.float32)))) == 0.0, f"{name} half2 error")
        neg_h2 = (h2.view(np.uint16) ^ np.uint16(0x8000)).view(np.float16)
        _check(
            float(np.max(np.abs(neg_h2.astype(np.float32) - (-lut_s8.astype(np.float32))))) == 0.0,
            f"{name} signed half2 error",
        )
        print(f"  [HYB-INT8 LUT] {name:9s}: N={n_entries:4d}  RMS={rms:.8f}  SHA256={actual_sha}")

    # Exact upstream bvt5_codec.py PoC RMS and SHA-256 prefix check
    _check(f"{V4_INT8_8K_D2_POC_RMS:.8f}" == "33.41075522", f"PoC RMS got {V4_INT8_8K_D2_POC_RMS:.8f}")
    _check(V4_INT8_8K_D2_POC_SHA256.startswith("ec42bc5c6c689835"), "PoC SHA prefix mismatch")
    poc_u16_rt, _, poc_rms_rt = build_v4_int8_poc_lut(3.8)
    _check(np.array_equal(poc_u16_rt, V4_INT8_8K_D2_POC_U16) and poc_rms_rt == V4_INT8_8K_D2_POC_RMS)

    # Default LUT selector checks
    _check(np.array_equal(default_v4_int8_lut_for_mode(V4_SIGN_XOR_HASH_MSB_D2)[0], V4_INT8_8K_D2_U16))
    _check(np.array_equal(default_v4_int8_lut_for_mode(V4_SIGN_XOR_HASH_MSB_D2, poc=True)[0], V4_INT8_8K_D2_POC_U16))
    _check(np.array_equal(default_v4_int8_lut_for_mode(V4_SIGN_XOR_PAIR_MSB_SWAP)[0], V4_INT8_4K_D4_U16))
    _check(np.array_equal(default_v4_int8_lut_for_mode(V4_SIGN_XOR_PAIR_MSB_SWAP, lut_size=1024)[0], V4_INT8_2K_D4_U16))

    # Fail-closed rejection: bit-7 set in lo, hi, or both
    for bad_mask in (0x0080, 0x8000, 0x8080):
        bad = V4_INT8_8K_D2_U16.copy()
        bad[13] |= np.uint16(bad_mask)
        _assert_raises(ValueError, validate_v4_int8_lut, bad, V4_SIGN_XOR_HASH_MSB_D2)
        _assert_raises(ValueError, validate_v4_int8_lut, bad)

    # Fail-closed rejection: invalid lengths, legacy pair_msb, mode/size mismatch, resonant LUTs, bad SHA
    _assert_raises(ValueError, validate_v4_int8_lut, np.zeros(512, dtype=np.uint16))
    _assert_raises(ValueError, validate_v4_int8_lut, np.zeros(3000, dtype=np.uint16))
    _assert_raises(ValueError, validate_v4_int8_lut, V4_INT8_8K_D2_U16, "pair_msb")
    _assert_raises(ValueError, validate_v4_int8_lut, V4_INT8_8K_D2_U16, V4_SIGN_XOR_PAIR_MSB_SWAP)
    _assert_raises(ValueError, validate_v4_int8_lut, V4_INT8_4K_D4_U16, V4_SIGN_XOR_HASH_MSB_D2)
    _assert_raises(ValueError, validate_v4_int8_lut, V4_INT8_2K_D4_U16, V4_SIGN_XOR_HASH_MSB_D2)
    _assert_raises(
        ValueError,
        validate_v4_int8_lut,
        V4_INT8_8K_D2_U16,
        V4_SIGN_XOR_HASH_MSB_D2,
        expected_sha256="0" * 64,
    )
    for bits, is_d4, mode in [
        (12, False, V4_SIGN_XOR_HASH_MSB_D2),
        (11, True, V4_SIGN_XOR_PAIR_MSB_SWAP),
        (10, True, V4_SIGN_XOR_PAIR_MSB_SWAP),
    ]:
        res_lut, _, _ = build_v4_int8_lut(bits, is_d4=is_d4, perm_mul=V4_RESONANT_PERM_MUL)
        _assert_raises(ValueError, validate_v4_int8_lut, res_lut, mode)


def test_exhaustive_swar_s8_negation_and_window_decoder() -> None:
    # 1. Exhaustive proof over ALL 128 x 128 (p0, p1) in [0..127]^2 x ALL 4 sign combos (s0, s1) in {0, 1}^2
    p0 = np.arange(128, dtype=np.uint32)[:, None]
    p1 = np.arange(128, dtype=np.uint32)[None, :]
    p = p0 | (p1 << np.uint32(8))  # [128, 128] u7|u7

    for s_bits in range(4):
        s0 = s_bits & 1
        s1 = (s_bits >> 1) & 1
        m01 = ((np.uint32(s_bits) * np.uint32(0x0081)) & np.uint32(0x0101))
        bias = np.uint32(0x8080) - m01
        # Verify zero carry between low byte and high byte during p + bias
        lo_sum = (p & np.uint32(0xFF)) + (bias & np.uint32(0xFF))
        _check(bool((lo_sum <= np.uint32(0xFF)).all()), f"carry out of low byte for s={s_bits}")
        s8x2 = ((p + bias) ^ bias) & np.uint32(0xFFFF)
        w0 = (s8x2 & np.uint32(0xFF)).astype(np.uint8).view(np.int8)
        w1 = ((s8x2 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8).view(np.int8)

        exp0 = (-p0.astype(np.int16) if s0 else p0.astype(np.int16)).astype(np.int8)
        exp1 = (-p1.astype(np.int16) if s1 else p1.astype(np.int16)).astype(np.int8)
        _check(np.array_equal(w0, np.broadcast_to(exp0, (128, 128))), f"SWAR w0 mismatch for s={s_bits}")
        _check(np.array_equal(w1, np.broadcast_to(exp1, (128, 128))), f"SWAR w1 mismatch for s={s_bits}")
        _check(int(w0.min()) >= -127 and int(w1.min()) >= -127, f"unexpected -128 for s={s_bits}")
        # Explicit -0 == 0 verification
        _check(int(w0[0, 0]) == 0 and int(w1[0, 0]) == 0, f"-0 != 0 for s={s_bits}")

    # 2. Verify decode_v4_int8_windows_s8 and decode_v4_int8_windows_f32 against scalar reference
    wins = np.arange(4096, dtype=np.uint32)
    h_u32 = ((wins.astype(np.uint64) * np.uint64(HYB_HMUL) + np.uint64(HYB_HADD)) & np.uint64(0xFFFFFFFF)).astype(
        np.uint32
    )
    for name, lut_u16, mode, rms in [
        ("8K_D2_POC", V4_INT8_8K_D2_POC_U16, V4_SIGN_XOR_HASH_MSB_D2, V4_INT8_8K_D2_POC_RMS),
        ("8K_D2", V4_INT8_8K_D2_U16, V4_SIGN_XOR_HASH_MSB_D2, V4_INT8_8K_D2_RMS),
        ("4K_D4", V4_INT8_4K_D4_U16, V4_SIGN_XOR_PAIR_MSB_SWAP, V4_INT8_4K_D4_RMS),
        ("2K_D4", V4_INT8_2K_D4_U16, V4_SIGN_XOR_PAIR_MSB_SWAP, V4_INT8_2K_D4_RMS),
    ]:
        dec_s8 = decode_v4_int8_windows_s8(wins, lut_u16, mode)
        dec_f32_raw = decode_v4_int8_windows_f32(wins, lut_u16, mode)
        dec_f32_unit = decode_v4_int8_windows_f32(wins, lut_u16, mode, unit_rms=True)
        _check(dec_s8.dtype == np.int8 and dec_s8.shape == (4096, 2), f"{name} shape/dtype")
        _check(int(dec_s8.min()) >= -127 and int(dec_s8.max()) <= 127, f"{name} range")
        _check(np.array_equal(dec_f32_raw, dec_s8.astype(np.float32)), f"{name} raw f32 mismatch")
        _check(
            np.array_equal(dec_f32_unit, dec_s8.astype(np.float32) / np.float32(rms)),
            f"{name} unit f32 mismatch",
        )

        # Scalar reference check
        n_lut = int(lut_u16.shape[0])
        ref = np.empty((4096, 2), dtype=np.int8)
        for i in range(4096):
            hv = int(h_u32[i])
            idx = (hv >> 18) & (n_lut - 1)
            pv = int(lut_u16[idx])
            b0 = pv & 0xFF
            b1 = (pv >> 8) & 0xFF
            if mode == V4_SIGN_XOR_PAIR_MSB_SWAP and ((hv >> 29) & 1):
                b0, b1 = b1, b0
            if (hv >> 30) & 1:
                b0 = -b0
            if (hv >> 31) & 1:
                b1 = -b1
            ref[i, 0] = np.int8(b0)
            ref[i, 1] = np.int8(b1)
        _check(np.array_equal(dec_s8, ref), f"{name} SWAR vs scalar reference mismatch")


def test_bit_exact_pack_unpack_all_rates_and_lut_sizes() -> None:
    rng = np.random.default_rng(202612)
    x_rings = rng.standard_normal((8, 128)).astype(np.float32)
    h_w = rng.uniform(0.5, 2.0, size=(128,)).astype(np.float32)

    lut_configs = [
        ("4096_D2_POC", V4_INT8_8K_D2_POC_U16, V4_SIGN_XOR_HASH_MSB_D2, V4_INT8_8K_D2_POC_RMS),
        ("4096_D2", V4_INT8_8K_D2_U16, V4_SIGN_XOR_HASH_MSB_D2, V4_INT8_8K_D2_RMS),
        ("2048_D4", V4_INT8_4K_D4_U16, V4_SIGN_XOR_PAIR_MSB_SWAP, V4_INT8_4K_D4_RMS),
        ("1024_D4", V4_INT8_2K_D4_U16, V4_SIGN_XOR_PAIR_MSB_SWAP, V4_INT8_2K_D4_RMS),
    ]

    # 1. Ring-level WAVA -> pack_v4_ring_u32 -> extract_v4_windows_u32 -> decode_v4_int8_windows_s8
    #    across ALL 6 rates R150..R400 (k_step=[3..8], s_bits=[11,11,11,10,9,8]) and ALL 3 LUT sizes
    for lname, lut_u16, mode, rms in lut_configs:
        for rid, expected_sb in zip(V4_RATE_IDS, V4_S_BITS_FLAGSHIP):
            sp = v4_rate_spec(rid)
            _check(sp.s_bits_flagship == expected_sb, f"s_bits schedule mismatch for {sp.name}")
            q_s8, v_steps = quant_ring64_v4_int8_wava(
                x_rings, h_w, sp.k_step, sp.s_bits_flagship, lut_u16, mode, rms, wava_revs=2
            )
            _check(q_s8.dtype == np.int8 and q_s8.shape == (8, 128))
            _check(v_steps is not None and v_steps.shape == (8, 64))
            words = pack_v4_ring_u32(v_steps, sp.k_step, sp.s_bits_flagship)
            wins = extract_v4_windows_u32(words, sp.k_step, sp.s_bits_flagship, D=64)
            q_dec_s8 = decode_v4_int8_windows_s8(wins, lut_u16, mode).reshape(8, 128)
            _check(
                np.array_equal(q_s8, q_dec_s8),
                f"Ring WAVA bit-exact mismatch for {lname} {sp.name}",
            )

            # Superblock unpack parity for 1 superblock [1, 2, 8, 2*k_step]
            sb = np.zeros((1, 2, 8, sp.ring_words), dtype=np.uint32)
            sb[0, 0] = words
            sb[0, 1] = words
            unpacked_s8 = unpack_v4_int8_superblocks_to_s8(
                sb, rid, lut_u16=lut_u16, sign_xor_mode=mode
            )
            unpacked_f32_unit = unpack_v4_int8_superblocks_to_f32(
                sb, rid, lut_u16=lut_u16, sign_xor_mode=mode, unit_rms=True
            )
            unpacked_f32_raw = unpack_v4_int8_superblocks_to_f32(
                sb, rid, lut_u16=lut_u16, sign_xor_mode=mode, unit_rms=False
            )
            _check(unpacked_s8.dtype == np.int8 and unpacked_s8.shape == (32, 64))
            _check(np.array_equal(unpacked_s8[:, :32], unpacked_s8[:, 32:]))
            _check(np.array_equal(unpacked_f32_raw, unpacked_s8.astype(np.float32)))
            _check(
                np.array_equal(unpacked_f32_unit, unpacked_s8.astype(np.float32) / np.float32(rms))
            )

    # 2. Odd-N (N=45) and K % 64 == 32 (K=224, guard_k32_b=True) for pad_k64=True and pad_k64=False
    W_tail = rng.standard_normal((45, 224)).astype(np.float32)
    for pad_k64 in (True, False):
        res_t = quantize_matrix_v4_int8(
            W_tail,
            "R400",
            sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP,
            lut_size=1024,
            scale_iters=1,
            apply_h128=False,
            pad_k64=pad_k64,
        )
        _check(res_t["guard_k32_b"] is pad_k64)
        exp_k32 = 8 if pad_k64 else 7
        _check(res_t["superblocks_u32"].shape == (2, exp_k32, 8, 16))
        s8_rt = unpack_v4_int8_superblocks_to_s8(
            res_t["superblocks_u32"],
            "R400",
            lut_u16=V4_INT8_2K_D4_U16,
            sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP,
            rows=45,
            cols=224,
            guard_k32_b=pad_k64,
            pad_k64=pad_k64,
        )
        _check(np.array_equal(s8_rt, res_t["Q_s8"]))
        w_hat_rt = s8_rt.astype(np.float32) * (
            res_t["row_scale_fp16"].astype(np.float32) / np.float32(res_t["lut_rms"])
        )[:, None]
        _check(float(np.max(np.abs(w_hat_rt - res_t["W_hat"]))) == 0.0)


def test_quantize_matrix_v4_int8_sqnr_unit_rms_tiny_weights_and_checkpoints() -> None:
    rng = np.random.default_rng(4242)
    W = rng.standard_normal((32, 256)).astype(np.float32)

    # 1. Gaussian SQNR across R200, R300, R400 + exact dequant parity
    for rname, min_db in [("R200", 11.2), ("R300", 17.0), ("R400", 22.8)]:
        res = quantize_matrix_v4_int8(W, rname, scale_iters=2)
        print(f"  [HYB-INT8 8K_D2] {rname}: NMSE={res['nmse']:.6f}  SQNR={res['sqnr_db']:.2f} dB")
        _check(res["codec_token"] == V4_INT8_CODEC_TOKEN == "HYB-INT8")
        _check(res["codec_contract"] == V4_INT8_CODEC_CONTRACT == "bvt_pair_int8_v1")
        _check(res["row_scale_mode"] == V4_INT8_ROW_SCALE_MODE == "unit_rms_fp16")
        _check(res["sqnr_db"] >= min_db, f"{rname} SQNR={res['sqnr_db']:.2f} dB < {min_db}")
        # Verify row_scale_fp16 stores unit-RMS (~1.0), NOT pre-divided by lut_rms (~0.03)
        rs_mean = float(np.mean(res["row_scale_fp16"].astype(np.float32)))
        _check(0.85 <= rs_mean <= 1.15, f"Expected unit_rms_fp16 scale ~1.0, got {rs_mean}")

        s8_dec = unpack_v4_int8_superblocks_to_s8(
            res["superblocks_u32"],
            rname,
            lut_u16=V4_INT8_8K_D2_U16,
            sign_xor_mode=res["sign_xor_mode"],
            s_bits=res["s_bits"],
            rows=W.shape[0],
            cols=W.shape[1],
        )
        _check(np.array_equal(s8_dec, res["Q_s8"]), f"{rname} Q_s8 mismatch")
        w_hat_rt = fwht128_np(
            s8_dec.astype(np.float32)
            * (res["row_scale_fp16"].astype(np.float32) / np.float32(res["lut_rms"]))[:, None]
        )
        _check(float(np.max(np.abs(w_hat_rt - res["W_hat"]))) == 0.0, f"{rname} W_hat parity failed")

    # 2. Check PoC 8K_D2, 4K_D4, and 2K_D4 at R400
    for label, kwargs, min_db in [
        ("8K_D2_POC", {"sign_xor_mode": V4_SIGN_XOR_HASH_MSB_D2, "poc": True}, 22.8),
        ("4K_D4", {"sign_xor_mode": V4_SIGN_XOR_PAIR_MSB_SWAP, "lut_size": 2048}, 22.8),
        ("2K_D4", {"sign_xor_mode": V4_SIGN_XOR_PAIR_MSB_SWAP, "lut_size": 1024}, 22.5),
    ]:
        res_l = quantize_matrix_v4_int8(W, "R400", scale_iters=2, **kwargs)
        print(f"  [HYB-INT8 {label:9s}] R400: SQNR={res_l['sqnr_db']:.2f} dB  lut_rms={res_l['lut_rms']:.6f}")
        _check(res_l["sqnr_db"] >= min_db, f"{label} R400 SQNR={res_l['sqnr_db']:.2f} < {min_db}")

    # 3. Tiny-magnitude weights (1e-4) where pre-dividing by 33.41 would collapse into FP16 subnormals!
    fp16_min_normal = float(np.finfo(np.float16).tiny)  # 2^-14 ~= 6.1035e-5
    W_tiny = (W * np.float32(1e-4)).astype(np.float32)
    res_tiny = quantize_matrix_v4_int8(W_tiny, "R400", scale_iters=2)
    rs_tiny = res_tiny["row_scale_fp16"].astype(np.float32)
    print(
        f"  [HYB-INT8 Tiny 1e-4] R400: SQNR={res_tiny['sqnr_db']:.2f} dB  "
        f"min(rs)={float(rs_tiny.min()):.6e}  (fp16_tiny={fp16_min_normal:.6e})"
    )
    # Every row scale remains strictly a NORMAL FP16 (no subnormal collapse!)
    _check(bool((rs_tiny >= fp16_min_normal).all()), "unit_rms_fp16 collapsed to FP16 subnormal at 1e-4")
    _check(res_tiny["sqnr_db"] >= 22.8, f"Tiny 1e-4 SQNR={res_tiny['sqnr_db']:.2f} < 22.8 dB")
    # Demonstrate that pre-dividing by lut_rms (~33.41) WOULD have been strictly subnormal!
    _check(float(rs_tiny.max()) / res_tiny["lut_rms"] < fp16_min_normal)

    # 4. Correlated Hessian LDLQ improves H-SQNR over identity
    A = rng.standard_normal((24, 128)).astype(np.float32)
    H_corr = (A.T @ A) / 24.0 + 0.005 * np.eye(128, dtype=np.float32)
    W_h = rng.standard_normal((32, 128)).astype(np.float32)
    res_id = quantize_matrix_v4_int8(W_h, "R300", scale_iters=2)
    res_hd = quantize_matrix_v4_int8(W_h, "R300", H_in=H_corr, scale_iters=2)
    sig_h = float(np.sum((W_h @ H_corr) * W_h))
    e_id = W_h - res_id["W_hat"]
    e_hd = W_h - res_hd["W_hat"]
    hsqnr_id = 10.0 * math.log10(sig_h / max(float(np.sum((e_id @ H_corr) * e_id)), 1e-18))
    hsqnr_hd = 10.0 * math.log10(sig_h / max(float(np.sum((e_hd @ H_corr) * e_hd)), 1e-18))
    print(f"  [HYB-INT8 LDLQ H_corr] R300: H-SQNR={hsqnr_hd:.2f} dB vs id={hsqnr_id:.2f} dB")
    _check(hsqnr_hd > hsqnr_id + 0.5, f"Expected H_in LDLQ ({hsqnr_hd:.2f}) > id ({hsqnr_id:.2f})")

    # 5. Fail-closed non-finite rejection on W, H_in, U_chol
    for bad_val in (np.nan, np.inf, -np.inf):
        W_bad = W_h.copy()
        W_bad[0, 0] = np.float32(bad_val)
        _assert_raises(ValueError, quantize_matrix_v4_int8, W_bad, "R300")
        H_bad = H_corr.copy()
        H_bad[3, 4] = np.float32(bad_val)
        _assert_raises(ValueError, quantize_matrix_v4_int8, W_h, "R300", H_in=H_bad)
        U_bad = np.eye(128, dtype=np.float32)
        U_bad[1, 2] = np.float32(bad_val)
        _assert_raises(ValueError, quantize_matrix_v4_int8, W_h, "R300", U_chol=U_bad)

    # 6. Manifest metadata helper + standalone HYB-INT8 checkpoint save/verify/inspect + tamper rejection
    meta = v4_int8_manifest_metadata(V4_INT8_8K_D2_POC_U16, V4_SIGN_XOR_HASH_MSB_D2)
    _check(meta["codec_token"] == "HYB-INT8")
    _check(meta["codec_contract"] == "bvt_pair_int8_v1")
    _check(meta["row_scale_mode"] == "unit_rms_fp16")
    _check(meta["tile_layout"] == V4_TILE_LAYOUT)
    _check(meta["lut_sha256"] == CANONICAL_V4_INT8_8K_D2_POC_SHA256)
    _check(f"{meta['lut_rms']:.8f}" == "33.41075522")
    _check(tuple(meta["rate_s_bits"]) == V4_S_BITS_FLAGSHIP)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        res_ckpt = quantize_matrix_v4_int8(W_h, "R400", scale_iters=1)
        ckpt_dir = tmp / "ckpt_hyb_int8"
        save_sinter_v4_checkpoint(
            ckpt_dir,
            tensors={
                "superblocks_u32": res_ckpt["superblocks_u32"],
                "row_scale_fp16": res_ckpt["row_scale_fp16"],
            },
            sign_xor_mode=V4_SIGN_XOR_HASH_MSB_D2,
            lut_u16=V4_INT8_8K_D2_U16,
            rate_ids=V4_RATE_IDS,
            rate_s_bits=V4_S_BITS_FLAGSHIP,
            codec_token=V4_INT8_CODEC_TOKEN,
            manifest_extra={
                "matrix": {
                    "rows": int(W_h.shape[0]),
                    "cols": int(W_h.shape[1]),
                    "rate_id": res_ckpt["rate_id"],
                    "rate_name": res_ckpt["rate_name"],
                }
            },
        )
        rep = verify_sinter_checkpoint(ckpt_dir)
        _check(rep["ok"] is True, f"HYB-INT8 checkpoint verify failed: {rep.get('errors')}")
        _check(rep["schema"] == SCHEMA_BVT_V4_STANDALONE)
        _check(rep["codec_contract"] == CODEC_CONTRACT_V4_INT8)
        _check(rep["codec_token"] == V4_INT8_CODEC_TOKEN)
        _check(rep["row_scale_mode"] == V4_INT8_ROW_SCALE_MODE)
        _check(rep["lut_sha256"] == CANONICAL_V4_INT8_8K_D2_SHA256)
        _check(abs(float(rep["lut_rms"]) - V4_INT8_8K_D2_RMS) < 1e-8)

        ins_st = inspect_sinter_path(ckpt_dir / "model.safetensors")
        _check(ins_st["lut_sha256"] == CANONICAL_V4_INT8_8K_D2_SHA256)

        # Reject HYB-INT8 with Vernier
        _assert_raises(
            ValueError,
            save_sinter_v4_checkpoint,
            tmp / "ckpt_bad_vernier",
            tensors={"row_scale_fp16": res_ckpt["row_scale_fp16"]},
            sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP,
            codec_token=V4_INT8_CODEC_TOKEN,
            vernier_delta=2,
        )

        # Tamper row_scale_mode -> must fail verification
        m_path = ckpt_dir / "bvt_manifest.json"
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["row_scale_mode"] = "raw_pre_divided_fp16"
        m_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        bad_rep = verify_sinter_v4_checkpoint(ckpt_dir)
        _check(bad_rep["ok"] is False)
        _check(any("row_scale_mode" in e for e in bad_rep["errors"]))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rewrite_sums(ckpt_dir: Path, names: list[str]) -> None:
    lines = [f"{_sha256_file(ckpt_dir / rel)}  {rel}" for rel in sorted(names)]
    (ckpt_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_anvil_blockers_should_fixes_and_adversarial_tamper_regressions() -> None:
    rng = np.random.default_rng(9001)
    W = rng.standard_normal((32, 128)).astype(np.float32)

    # S1 & N1: Boolean rejection, duplicate rate_ids, zero-RMS LUT, lut_bits bounds, explicit lut_u16 + lut_size/poc
    _assert_raises(ValueError, resolve_v4_rate_id, True)
    _assert_raises(ValueError, resolve_v4_rate_id, False)
    _assert_raises(ValueError, build_v4_int8_lut, True, is_d4=False)
    _assert_raises(ValueError, build_v4_int8_lut, 0, is_d4=False)
    _assert_raises(ValueError, build_v4_int8_lut, 21, is_d4=False)
    _assert_raises(ValueError, default_v4_int8_lut_for_mode, V4_SIGN_XOR_PAIR_MSB_SWAP, lut_size=True)
    _assert_raises(
        ValueError,
        v4_int8_manifest_metadata,
        V4_INT8_8K_D2_U16,
        V4_SIGN_XOR_HASH_MSB_D2,
        lut_size=4096,
    )
    _assert_raises(
        ValueError,
        v4_int8_manifest_metadata,
        V4_INT8_8K_D2_U16,
        V4_SIGN_XOR_HASH_MSB_D2,
        poc=True,
    )
    _assert_raises(
        ValueError,
        v4_int8_manifest_metadata,
        np.zeros(4096, dtype=np.uint16),
        V4_SIGN_XOR_HASH_MSB_D2,
    )
    _assert_raises(
        ValueError,
        v4_int8_manifest_metadata,
        rate_ids=[True],
        rate_s_bits=[11],
    )
    _assert_raises(
        ValueError,
        v4_int8_manifest_metadata,
        rate_ids=[0],
        rate_s_bits=[True],
    )
    _assert_raises(
        ValueError,
        v4_int8_manifest_metadata,
        rate_ids=[0, 0],
        rate_s_bits=[11, 11],
    )
    _assert_raises(
        ValueError,
        quantize_matrix_v4_int8,
        W,
        "R400",
        lut_u16=V4_INT8_8K_D2_U16,
        lut_size=4096,
    )
    _assert_raises(
        ValueError,
        quantize_matrix_v4_int8,
        W,
        "R400",
        lut_u16=V4_INT8_8K_D2_U16,
        poc=True,
    )

    # S3: Reject PoC u7|u7 LUT derived from buggy golden-ratio resonant 0x9E3779B1 E4M3 8K_D2 LUT
    _, res_e4m3_f32, res_e4m3_rms = build_v4_hyb_lut(
        12, is_d4=False, sigma=V4_P1_SIGMA, perm_mul=V4_RESONANT_PERM_MUL
    )
    q_res_poc = np.clip(
        np.rint((res_e4m3_f32.astype(np.float64) / res_e4m3_rms) * (127.0 / 3.8)), 0.0, 127.0
    ).astype(np.uint8)
    res_poc_u16 = (q_res_poc[:, 0].astype(np.uint16) | (q_res_poc[:, 1].astype(np.uint16) << np.uint16(8)))
    _assert_raises(ValueError, validate_v4_int8_lut, res_poc_u16, V4_SIGN_XOR_HASH_MSB_D2)
    _assert_raises(ValueError, validate_v4_int8_lut, res_poc_u16)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # B1: R250 save/verify/decode roundtrip with DEFAULT rate_s_bits=None (must write Flagship s_bits=11!)
        res_r250 = quantize_matrix_v4_int8(W, "R250", scale_iters=1)
        _check(res_r250["s_bits"] == 11, f"Expected R250 s_bits=11, got {res_r250['s_bits']}")
        ckpt_r250 = tmp / "ckpt_r250_default_sbits"
        m_r250 = save_sinter_v4_checkpoint(
            ckpt_r250,
            tensors={
                "superblocks_u32": res_r250["superblocks_u32"],
                "row_scale_fp16": res_r250["row_scale_fp16"],
            },
            sign_xor_mode=V4_SIGN_XOR_HASH_MSB_D2,
            codec_token=V4_INT8_CODEC_TOKEN,
            manifest_extra={
                "matrix": {
                    "rows": int(W.shape[0]),
                    "cols": int(W.shape[1]),
                    "rate_id": res_r250["rate_id"],
                }
            },
        )
        _check(tuple(m_r250["rate_s_bits"]) == V4_S_BITS_FLAGSHIP, f"Got {m_r250['rate_s_bits']}")
        r250_idx = m_r250["rate_ids"].index(res_r250["rate_id"])
        sb_from_manifest = m_r250["rate_s_bits"][r250_idx]
        _check(sb_from_manifest == 11, f"Manifest R250 s_bits={sb_from_manifest} != 11")
        rep_r250 = verify_sinter_v4_checkpoint(ckpt_r250)
        _check(rep_r250["ok"] is True, f"R250 verify failed: {rep_r250['errors']}")
        loaded_t, _ = load_safetensors(ckpt_r250 / "model.safetensors")
        s8_rt = unpack_v4_int8_superblocks_to_s8(
            loaded_t["superblocks_u32"],
            res_r250["rate_id"],
            lut_u16=loaded_t["codebook_lut_u16"],
            sign_xor_mode=m_r250["sign_xor_mode"],
            s_bits=sb_from_manifest,
            rows=W.shape[0],
            cols=W.shape[1],
        )
        _check(np.array_equal(s8_rt, res_r250["Q_s8"]), "R250 manifest-driven unpack mismatch!")

        # Confirm HYB-E4M3 default rate_s_bits remains V4_S_BITS_FAST (100% backwards compat)
        ckpt_e4m3 = tmp / "ckpt_e4m3_default"
        m_e4m3 = save_sinter_v4_checkpoint(
            ckpt_e4m3,
            tensors={"row_scale_fp16": np.ones((32,), dtype=np.float16)},
            sign_xor_mode=V4_SIGN_XOR_HASH_MSB_D2,
        )
        _check(tuple(m_e4m3["rate_s_bits"]) == V4_S_BITS_FAST)
        _check(verify_sinter_v4_checkpoint(ckpt_e4m3)["ok"] is True)

        # 4K_D4 and 2K_D4 checkpoint roundtrips + N3 top-level inspect & non-JSON CLI inspect
        repo_root = Path(__file__).resolve().parents[1]
        cli_env = {**os.environ, "PYTHONPATH": str(repo_root)}
        for tag, lut_arr, exp_sha, exp_rms in [
            ("4k_d4", V4_INT8_4K_D4_U16, CANONICAL_V4_INT8_4K_D4_SHA256, V4_INT8_4K_D4_RMS),
            ("2k_d4", V4_INT8_2K_D4_U16, CANONICAL_V4_INT8_2K_D4_SHA256, V4_INT8_2K_D4_RMS),
        ]:
            res_d4 = quantize_matrix_v4_int8(
                W, "R400", sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP, lut_u16=lut_arr, scale_iters=1
            )
            cdir = tmp / f"ckpt_int8_{tag}"
            save_sinter_v4_checkpoint(
                cdir,
                tensors={
                    "superblocks_u32": res_d4["superblocks_u32"],
                    "row_scale_fp16": res_d4["row_scale_fp16"],
                },
                sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP,
                lut_u16=lut_arr,
                codec_token=V4_INT8_CODEC_TOKEN,
                manifest_extra={
                    "matrix": {
                        "rows": int(W.shape[0]),
                        "cols": int(W.shape[1]),
                        "rate_id": res_d4["rate_id"],
                    }
                },
            )
            rep_d4 = verify_sinter_checkpoint(cdir)
            _check(rep_d4["ok"] is True, f"{tag} verify failed: {rep_d4['errors']}")
            _check(rep_d4["lut_sha256"] == exp_sha)
            _check(abs(float(rep_d4["lut_rms"]) - exp_rms) < 1e-8)

            ins_dir = inspect_sinter_path(cdir)
            _check(ins_dir["codec_token"] == V4_INT8_CODEC_TOKEN)
            _check(ins_dir["row_scale_mode"] == V4_INT8_ROW_SCALE_MODE)
            _check(abs(float(ins_dir["lut_rms"]) - exp_rms) < 1e-8)

            ins_st = inspect_sinter_path(cdir / "model.safetensors")
            _check(ins_st["codec_token"] == V4_INT8_CODEC_TOKEN)
            _check(ins_st["row_scale_mode"] == V4_INT8_ROW_SCALE_MODE)
            _check(abs(float(ins_st["lut_rms"]) - exp_rms) < 1e-8)

            if tag == "2k_d4":
                for target in (cdir, cdir / "model.safetensors"):
                    proc = subprocess.run(
                        [sys.executable, "-m", "sinter", "inspect", str(target)],
                        capture_output=True,
                        text=True,
                        env=cli_env,
                        check=True,
                    )
                    _check("Codec Token: HYB-INT8" in proc.stdout, proc.stdout)
                    _check("Row Scale Mode: unit_rms_fp16" in proc.stdout, proc.stdout)
                    _check("LUT RMS:" in proc.stdout, proc.stdout)

        # Path traversal guard for HYB-INT8 checkpoint writer
        _assert_raises(
            ValueError,
            save_sinter_v4_checkpoint,
            tmp / "ckpt_trav",
            tensors={"row_scale_fp16": res_r250["row_scale_fp16"]},
            codec_token=V4_INT8_CODEC_TOKEN,
            shard_name="../escape.safetensors",
        )

        # B2 & N2: Semantic tamper cases WITH rewritten SHA256SUMS.txt (so semantic verifier catches each!)
        base_manifest = json.loads((ckpt_r250 / "bvt_manifest.json").read_text(encoding="utf-8"))
        base_shard_bytes = (ckpt_r250 / "model.safetensors").read_bytes()

        def _make_tampered_ckpt(name: str, mutator) -> Path:
            d = tmp / f"tamper_{name}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "model.safetensors").write_bytes(base_shard_bytes)
            m = json.loads(json.dumps(base_manifest))
            mutator(m, d)
            (d / "bvt_manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _rewrite_sums(d, ["bvt_manifest.json", "model.safetensors"])
            return d

        tamper_cases = [
            ("codec_token", lambda m, d: m.__setitem__("codec_token", "HYB-BOGUS"), "codec_token"),
            ("codec_contract", lambda m, d: m.__setitem__("codec_contract", CODEC_CONTRACT_V4), "codec_contract"),
            ("row_scale_mode", lambda m, d: m.__setitem__("row_scale_mode", "raw"), "row_scale_mode"),
            ("lut_rms_drift_5e7", lambda m, d: m.__setitem__("lut_rms", float(m["lut_rms"]) + 5e-7), "lut_rms"),
            ("lut_nested_rms_5e7", lambda m, d: m["lut"].__setitem__("rms", float(m["lut"]["rms"]) + 5e-7), "lut.rms"),
            ("lut_entries", lambda m, d: m["lut"].__setitem__("entries", 2048), "lut.entries"),
            ("lut_tensor_name", lambda m, d: m["lut"].__setitem__("tensor_name", "evil_lut"), "tensor_name"),
            ("lut_sha256", lambda m, d: m["lut"].__setitem__("sha256", "a" * 64), "LUT SHA256"),
            ("mode_vs_lut_size", lambda m, d: m.__setitem__("sign_xor_mode", V4_SIGN_XOR_PAIR_MSB_SWAP), "must have 1024 or 2048"),
            ("vernier_on_int8", lambda m, d: m.__setitem__("vernier", {"delta": 2}), "forbids a vernier"),
        ]
        for label, mut, needle in tamper_cases:
            d_bad = _make_tampered_ckpt(label, mut)
            rep_bad = verify_sinter_v4_checkpoint(d_bad)
            _check(rep_bad["ok"] is False, f"Tamper {label} unexpectedly passed!")
            _check(
                any(needle in e for e in rep_bad["errors"]),
                f"Tamper {label} errors={rep_bad['errors']} did not mention {needle!r}",
            )

        # B2 on HYB-E4M3: tampered codec_token and unexpected row_scale_mode must fail closed
        e4m3_base_m = json.loads((ckpt_e4m3 / "bvt_manifest.json").read_text(encoding="utf-8"))
        e4m3_shard_bytes = (ckpt_e4m3 / "model.safetensors").read_bytes()
        for label, key, val, needle in [
            ("e4m3_bad_token", "codec_token", "HYB-BOGUS", "codec_token"),
            ("e4m3_bad_rsm", "row_scale_mode", "unit_rms_fp16", "row_scale_mode"),
        ]:
            d = tmp / f"tamper_{label}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "model.safetensors").write_bytes(e4m3_shard_bytes)
            m = json.loads(json.dumps(e4m3_base_m))
            m[key] = val
            (d / "bvt_manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _rewrite_sums(d, ["bvt_manifest.json", "model.safetensors"])
            rep_bad = verify_sinter_v4_checkpoint(d)
            _check(rep_bad["ok"] is False and any(needle in e for e in rep_bad["errors"]), f"{label}: {rep_bad}")

        # S2: Split-brain shard __metadata__ vs bvt_manifest.json (with valid shard sha256/size & SHA256SUMS!)
        orig_tensors, orig_meta = load_safetensors(ckpt_r250 / "model.safetensors")
        for key, bad_val in [
            ("codec_token", "HYB-E4M3"),
            ("codec_contract", CODEC_CONTRACT_V4),
            ("row_scale_mode", "raw"),
            ("sign_xor_mode", V4_SIGN_XOR_PAIR_MSB_SWAP),
            ("lut_sha256", "b" * 64),
            ("lut_rms", f"{V4_INT8_8K_D2_RMS + 5e-7:.10f}"),
        ]:
            d_sb = tmp / f"splitbrain_{key}"
            d_sb.mkdir(parents=True, exist_ok=True)
            sp = d_sb / "model.safetensors"
            bad_meta = dict(orig_meta)
            bad_meta[key] = bad_val
            save_safetensors(orig_tensors, sp, metadata=bad_meta)
            m_sb = json.loads(json.dumps(base_manifest))
            m_sb["shards"][0]["size_bytes"] = int(sp.stat().st_size)
            m_sb["shards"][0]["sha256"] = _sha256_file(sp)
            (d_sb / "bvt_manifest.json").write_text(json.dumps(m_sb, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _rewrite_sums(d_sb, ["bvt_manifest.json", "model.safetensors"])
            rep_sb = verify_sinter_v4_checkpoint(d_sb)
            _check(rep_sb["ok"] is False, f"Split-brain {key} unexpectedly passed!")
            _check(
                any(f"__metadata__.{key}" in e for e in rep_sb["errors"]),
                f"Split-brain {key} errors={rep_sb['errors']}",
            )

        # B3: inspect_sinter_path fails closed on tampered standalone HYB-INT8 .safetensors
        def _write_st(name: str, tensors_d: dict[str, np.ndarray], meta_d: dict[str, str]) -> Path:
            p = tmp / f"bad_st_{name}.safetensors"
            save_safetensors(tensors_d, p, metadata=meta_d)
            return p

        _assert_raises(
            ValueError,
            inspect_sinter_path,
            _write_st("token_with_v4_contract", orig_tensors, {**orig_meta, "codec_contract": CODEC_CONTRACT_V4}),
        )
        _assert_raises(
            ValueError,
            inspect_sinter_path,
            _write_st("contract_with_e4m3_token", orig_tensors, {**orig_meta, "codec_token": V4_E4M3_CODEC_TOKEN}),
        )
        _assert_raises(
            ValueError,
            inspect_sinter_path,
            _write_st("bad_rsm", orig_tensors, {**orig_meta, "row_scale_mode": "raw"}),
        )
        _assert_raises(
            ValueError,
            inspect_sinter_path,
            _write_st(
                "plane2_present",
                {**orig_tensors, "codebook_lut_plane2_u16": V4_INT8_4K_D4_U16},
                orig_meta,
            ),
        )
        _assert_raises(
            ValueError,
            inspect_sinter_path,
            _write_st(
                "bad_mode_no_lut",
                {"row_scale_fp16": orig_tensors["row_scale_fp16"]},
                {**orig_meta, "sign_xor_mode": "pair_msb"},
            ),
        )
        _assert_raises(
            ValueError,
            inspect_sinter_path,
            _write_st("bad_lut_sha", orig_tensors, {**orig_meta, "lut_sha256": "c" * 64}),
        )
        _assert_raises(
            ValueError,
            inspect_sinter_path,
            _write_st("bad_lut_rms_drift", orig_tensors, {**orig_meta, "lut_rms": f"{V4_INT8_8K_D2_RMS + 5e-7:.10f}"}),
        )
        _assert_raises(
            ValueError,
            inspect_sinter_path,
            _write_st("bad_lut_rms_nan", orig_tensors, {**orig_meta, "lut_rms": "nan"}),
        )
        non_canon_lut = V4_INT8_8K_D2_U16.copy()
        non_canon_lut[0] ^= np.uint16(1)
        non_canon_sha = hashlib.sha256(non_canon_lut.astype("<u2").tobytes()).hexdigest()
        _assert_raises(
            ValueError,
            inspect_sinter_path,
            _write_st(
                "non_canon_lut",
                {**orig_tensors, "codebook_lut_u16": non_canon_lut},
                {**orig_meta, "lut_sha256": non_canon_sha, "lut_rms": f"{v4_int8_lut_rms(non_canon_lut):.10f}"},
            ),
        )

        # S4: HYB-INT8 TP1 <-> TP2 MoE sharding/unsharding with 8K_D2 (contains 0x7F=127!) and 2K_D4 (1024 entries!)
        E, H, I_full = 2, 256, 256
        w1_rates = np.array([1, 7], dtype=np.uint8)
        w2_rates = np.array([3, 5], dtype=np.uint8)
        fc1_full = 2 * I_full
        for lut_label, lut_arr, mode_str, lut_sha, lut_rms in [
            ("8K_D2", V4_INT8_8K_D2_U16, V4_SIGN_XOR_HASH_MSB_D2, CANONICAL_V4_INT8_8K_D2_SHA256, V4_INT8_8K_D2_RMS),
            ("2K_D4", V4_INT8_2K_D4_U16, V4_SIGN_XOR_PAIR_MSB_SWAP, CANONICAL_V4_INT8_2K_D4_SHA256, V4_INT8_2K_D4_RMS),
        ]:
            # Confirm 8K_D2 actually contains 0x7F (127) bytes that E4M3 validator would reject!
            if lut_label == "8K_D2":
                _check(bool((((lut_arr & np.uint16(0xFF)) == 0x7F) | ((lut_arr >> np.uint16(8)) == 0x7F)).any()))
            w1_slabs, w2_slabs = [], []
            w1_offs, w2_offs = np.empty((E,), dtype=np.int64), np.empty((E,), dtype=np.int64)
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
                "codebook_lut_u16": lut_arr.copy(),
            }
            # E4M3 default must still reject HYB-INT8 LUTs (0x7F in 8K_D2, len=1024 in 2K_D4)
            _assert_raises(
                ValueError, shard_v4_tp1_moe_to_tp2, tp1, hidden_in=H, inter_full=I_full
            )
            r0, r1 = shard_v4_tp1_moe_to_tp2(
                tp1, hidden_in=H, inter_full=I_full, codec_token=V4_INT8_CODEC_TOKEN
            )
            merged = unshard_v4_tp2_moe_to_tp1(
                r0, r1, hidden_in=H, inter_local=I_full // 2, codec_token=V4_INT8_CODEC_TOKEN
            )
            for k in tp1:
                _check(np.array_equal(tp1[k], merged[k]), f"HYB-INT8 TP2<->TP1 {lut_label} mismatch on {k}")

            # CLI sinter unshard --abi v4 auto-detects & propagates HYB-INT8 metadata
            st_meta = {
                "codec_contract": CODEC_CONTRACT_V4_INT8,
                "codec_token": V4_INT8_CODEC_TOKEN,
                "row_scale_mode": V4_INT8_ROW_SCALE_MODE,
                "sign_xor_mode": mode_str,
                "lut_sha256": lut_sha,
                "lut_rms": f"{lut_rms:.10f}",
            }
            p_r0 = tmp / f"moe_{lut_label}_r0.safetensors"
            p_r1 = tmp / f"moe_{lut_label}_r1.safetensors"
            p_out = tmp / f"moe_{lut_label}_tp1.safetensors"
            save_safetensors(r0, p_r0, metadata=st_meta)
            save_safetensors(r1, p_r1, metadata=st_meta)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sinter",
                    "unshard",
                    "--abi",
                    "v4",
                    "--rank0",
                    str(p_r0),
                    "--rank1",
                    str(p_r1),
                    "--output",
                    str(p_out),
                    "--hidden",
                    str(H),
                    "--inter-local",
                    str(I_full // 2),
                ],
                capture_output=True,
                text=True,
                env=cli_env,
                check=True,
            )
            cli_t, cli_m = load_safetensors(p_out)
            for k in tp1:
                _check(np.array_equal(tp1[k], cli_t[k]), f"CLI unshard {lut_label} mismatch on {k}")
            _check(cli_m.get("codec_token") == V4_INT8_CODEC_TOKEN)
            _check(cli_m.get("codec_contract") == CODEC_CONTRACT_V4_INT8)
            _check(inspect_sinter_path(p_out)["lut_sha256"] == lut_sha)

            # CLI unshard fails closed when rank0/rank1 disagree on codec_token
            if lut_label == "2K_D4":
                p_r1_bad = tmp / "moe_2k_r1_mismatch.safetensors"
                save_safetensors(r1, p_r1_bad, metadata={**st_meta, "codec_token": V4_E4M3_CODEC_TOKEN, "codec_contract": CODEC_CONTRACT_V4})
                proc_bad = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "sinter",
                        "unshard",
                        "--abi",
                        "v4",
                        "--rank0",
                        str(p_r0),
                        "--rank1",
                        str(p_r1_bad),
                        "--output",
                        str(tmp / "should_not_exist.safetensors"),
                        "--hidden",
                        str(H),
                        "--inter-local",
                        str(I_full // 2),
                    ],
                    capture_output=True,
                    text=True,
                    env=cli_env,
                    check=False,
                )
                _check(proc_bad.returncode != 0, "Expected CLI unshard to reject mismatched rank metadata")


def _run_all() -> None:
    tests = [
        test_canonical_int8_luts_sha256_rms_and_fail_closed_validation,
        test_exhaustive_swar_s8_negation_and_window_decoder,
        test_bit_exact_pack_unpack_all_rates_and_lut_sizes,
        test_quantize_matrix_v4_int8_sqnr_unit_rms_tiny_weights_and_checkpoints,
        test_anvil_blockers_should_fixes_and_adversarial_tamper_regressions,
    ]
    t_start = time.perf_counter()
    for fn in tests:
        t0 = time.perf_counter()
        print(f"RUN  {fn.__name__} ...")
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.2f}s)")
    print(f"\nALL {len(tests)}/{len(tests)} HYB-INT8 TESTS PASSED in {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    _run_all()
