"""Comprehensive unit & integration tests for the standalone Sinter toolkit.

Runnable via ``pytest`` or directly via ``PYTHONPATH=... python3 tests/test_sinter_toolkit.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from sinter import (
    CANONICAL_PAIR8K_LUT_SHA256,
    PAIR8K_F32,
    PAIR8K_LUT_SHA256,
    PAIR8K_U16,
    QMMA_H128_TO_LANE128,
    QMMA_LANE128_TO_H128,
    SCHEMA_DENSE_DUAL2_STANDALONE,
    SCHEMA_HF_STANDALONE,
    SINTER_A1D32_600,
    SINTER_ALL_RATES,
    SINTER_LUT_DUAL4K,
    SINTER_LUT_HYB4K,
    SINTER_LUT_PAIR8K,
    SINTER_PRESETS,
    SINTER_R150,
    SINTER_R200,
    SINTER_R250,
    SINTER_R300,
    SINTER_R350,
    SINTER_R400,
    SINTER_R500_D2,
    SINTER_R550_D2,
    SINTER_R600_D2,
    SINTER_RATE_SPECS,
    build_canonical_pair8k_lut,
    compact_dead_neurons_safe256,
    compute_sinter_byte_ledger,
    encode_sinter_matrix,
    expand_lut_to_half2,
    fold_expert_gain_beta,
    fwht128_np,
    load_safetensors,
    pack_v_steps_to_tile_bytes,
    permute_h128_to_lane128_np,
    plan_mac_budget,
    quant_blk32_sinter_wava,
    quantize_lut_to_int8,
    repack_bvt_sb_to_sinter_tiles,
    repack_sinter_tiles_to_bvt_sb,
    save_safetensors,
    save_sinter_checkpoint,
    shard_tp1_moe_to_tp2,
    sinter_sb_bytes,
    sinter_tile_bytes,
    solve_sinter_rate_allocation,
    unpack_tile_bytes_to_f32,
    unpack_tile_bytes_to_i8,
    unpermute_lane128_to_h128_np,
    unshard_tp2_moe_to_tp1,
    validate_codebook_lut_u16,
    verify_sinter_checkpoint,
)


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_rate_table_matches_wire_abi() -> None:
    expected = {
        SINTER_R150: (0, 6, 3, 11),
        SINTER_R200: (1, 8, 4, 12),
        SINTER_R250: (3, 10, 5, 13),
        SINTER_R300: (5, 12, 6, 14),
        SINTER_R350: (6, 14, 7, 14),
        SINTER_R400: (7, 16, 8, 14),
        SINTER_R500_D2: (8, 20, 6, 14),
        SINTER_R550_D2: (9, 22, 7, 14),
        SINTER_R600_D2: (10, 24, 8, 14),
        SINTER_A1D32_600: (11, 24, 6, 14),
    }
    assert set(SINTER_RATE_SPECS.keys()) == set(expected.keys())
    assert len(SINTER_ALL_RATES) == 10
    for rid, (exp_id, exp_tb, exp_k, exp_l) in expected.items():
        sp = SINTER_RATE_SPECS[rid]
        assert sp.rate_id == exp_id
        assert sp.tile_bytes == exp_tb == sinter_tile_bytes(rid)
        assert sp.sb_bytes == 64 * exp_tb == sinter_sb_bytes(rid)
        assert sp.k_step == exp_k
        assert sp.L == exp_l


def test_canonical_pair8k_lut_sha256_and_validation() -> None:
    lut = build_canonical_pair8k_lut()
    assert lut.dtype == np.uint16
    assert lut.shape == (4096,)
    sha = hashlib.sha256(lut.astype("<u2", copy=False).tobytes()).hexdigest()
    assert sha == CANONICAL_PAIR8K_LUT_SHA256
    assert sha == PAIR8K_LUT_SHA256
    assert np.array_equal(lut, PAIR8K_U16)

    # Zero E4M3 NaN/Inf bytes (0x7F / 0xFF)
    lo = lut & np.uint16(0xFF)
    hi = (lut >> np.uint16(8)) & np.uint16(0xFF)
    assert not bool(((lo & np.uint16(0x7F)) == np.uint16(0x7F)).any())
    assert not bool(((hi & np.uint16(0x7F)) == np.uint16(0x7F)).any())

    # Fail-closed validation checks
    _assert_raises(ValueError, validate_codebook_lut_u16, np.zeros((3000,), dtype=np.uint16))
    _assert_raises(ValueError, validate_codebook_lut_u16, np.zeros((8,), dtype=np.uint16))
    _assert_raises(ValueError, validate_codebook_lut_u16, np.zeros((4096,), dtype=np.int16))
    bad_lo = lut.copy()
    bad_lo[17] = np.uint16(0x007F)
    _assert_raises(ValueError, validate_codebook_lut_u16, bad_lo)
    bad_hi = lut.copy()
    bad_hi[99] = np.uint16(0xFF00)
    _assert_raises(ValueError, validate_codebook_lut_u16, bad_hi)


def test_preexpanded_apple10_luts_half2_and_int8_sqnr() -> None:
    h2 = expand_lut_to_half2(PAIR8K_U16)
    assert h2.dtype == np.float16
    assert h2.shape == (4096, 2)
    # Every finite OCP E4M3 value is exactly representable in FP16
    assert float(np.max(np.abs(h2.astype(np.float32) - PAIR8K_F32))) == 0.0

    q_i8, lut_scale = quantize_lut_to_int8(PAIR8K_U16)
    assert q_i8.dtype == np.int8
    assert q_i8.shape == (4096, 2)
    assert lut_scale > 0.0
    recon = q_i8.astype(np.float32) * np.float32(lut_scale)
    sig_pow = float(np.mean(PAIR8K_F32.astype(np.float64) ** 2))
    err_pow = float(np.mean((PAIR8K_F32.astype(np.float64) - recon.astype(np.float64)) ** 2))
    sqnr_db = 10.0 * math.log10(sig_pow / err_pow)
    assert sqnr_db > 43.0, f"Expected >43.0 dB INT8 LUT SQNR, got {sqnr_db:.2f} dB"
    print(f"  [LUT] canonical PAIR8K INT8 SQNR = {sqnr_db:.2f} dB (scale={lut_scale:.6f})")


def test_fwht128_and_qmma_permutations() -> None:
    rng = np.random.default_rng(1234)
    x = rng.standard_normal((16, 256)).astype(np.float32)
    # Orthonormal involution: H128 @ H128 == I
    y = fwht128_np(fwht128_np(x))
    assert float(np.max(np.abs(y - x))) < 1e-5
    # Permutation exact invertibility
    xp = permute_h128_to_lane128_np(x)
    xu = unpermute_lane128_to_h128_np(xp)
    assert np.array_equal(xu, x)
    assert np.array_equal(QMMA_LANE128_TO_H128[QMMA_H128_TO_LANE128], np.arange(128))


def test_bit_exact_roundtrip_all_10_rates_and_3_lut_modes() -> None:
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((24, 32)).astype(np.float32) * 2.2
    h_diag = rng.uniform(0.5, 2.0, size=(32,)).astype(np.float32)

    # All 10 rates with PAIR8K
    for rid in SINTER_ALL_RATES:
        q_enc, v_steps = quant_blk32_sinter_wava(x, h_diag, rid, return_v_steps=True)
        assert v_steps is not None
        tile_bytes = pack_v_steps_to_tile_bytes(v_steps, rid)
        assert tile_bytes.shape == (24, sinter_tile_bytes(rid))
        q_dec = unpack_tile_bytes_to_f32(tile_bytes, rid)
        max_diff = float(np.max(np.abs(q_enc - q_dec)))
        assert max_diff == 0.0, f"Rate {rid} PAIR8K round-trip max_diff={max_diff}"

    # HYB4K (2048 entries) across single & dual rates
    hyb_lut = PAIR8K_U16[:2048].copy()
    for rid in (SINTER_R150, SINTER_R200, SINTER_R250, SINTER_R300, SINTER_R500_D2):
        q_enc, v_steps = quant_blk32_sinter_wava(
            x[:8], h_diag, rid, lut_u16=hyb_lut, lut_mode=SINTER_LUT_HYB4K, return_v_steps=True
        )
        assert v_steps is not None
        tb = pack_v_steps_to_tile_bytes(v_steps, rid)
        q_dec = unpack_tile_bytes_to_f32(tb, rid, lut_u16=hyb_lut, lut_mode=SINTER_LUT_HYB4K)
        assert float(np.max(np.abs(q_enc - q_dec))) == 0.0

    # DUAL4K (2 x 2048 entries) with A1D32_600
    dual_lut = PAIR8K_U16.copy()  # [0..2047] plane 0, [2048..4095] plane 1
    q_enc, v_steps = quant_blk32_sinter_wava(
        x[:8], h_diag, SINTER_A1D32_600, lut_u16=dual_lut, lut_mode=SINTER_LUT_DUAL4K, return_v_steps=True
    )
    assert v_steps is not None
    tb = pack_v_steps_to_tile_bytes(v_steps, SINTER_A1D32_600)
    q_dec = unpack_tile_bytes_to_f32(tb, SINTER_A1D32_600, lut_u16=dual_lut, lut_mode=SINTER_LUT_DUAL4K)
    assert float(np.max(np.abs(q_enc - q_dec))) == 0.0

    # Sanity-check INT8 NAX tile decoder runs cleanly for single and dual plane
    q_i8_single = unpack_tile_bytes_to_i8(tb[:, :12], SINTER_R300, lut_u16=dual_lut, lut_mode=SINTER_LUT_DUAL4K)
    q_i8_dual = unpack_tile_bytes_to_i8(tb, SINTER_A1D32_600, lut_u16=dual_lut, lut_mode=SINTER_LUT_DUAL4K)
    assert q_i8_single.dtype == np.int8 and q_i8_single.shape == (8, 32)
    assert q_i8_dual.dtype == np.int8 and q_i8_dual.shape == (8, 32)


def test_bit_exact_bvt_sb_and_sinter_tiles_repack_all_rates() -> None:
    rng = np.random.default_rng(77)
    N, K = 32, 256
    for rid in SINTER_ALL_RATES:
        tb = sinter_tile_bytes(rid)
        tiles_orig = rng.integers(0, 256, size=(N, K // 32, tb), dtype=np.uint8)
        sb = repack_sinter_tiles_to_bvt_sb(tiles_orig, rid)
        assert sb.shape == ((N // 16) * (K // 128) * sinter_sb_bytes(rid),)
        tiles_rt = repack_bvt_sb_to_sinter_tiles(sb, rid, N, K)
        assert np.array_equal(tiles_orig, tiles_rt), f"SB<->tiles mismatch for rate {rid}"

        # Also check 2D [N, W_row_bytes] input
        sb_2d = repack_sinter_tiles_to_bvt_sb(tiles_orig.reshape(N, -1), rid)
        assert np.array_equal(sb, sb_2d)

        # Decoded FP32 must match identically (0.0 max diff)
        f32_a = unpack_tile_bytes_to_f32(tiles_orig, rid)
        f32_b = unpack_tile_bytes_to_f32(tiles_rt, rid)
        assert float(np.max(np.abs(f32_a - f32_b))) == 0.0


def test_bit_exact_tp2_tp1_moe_resharding() -> None:
    rng = np.random.default_rng(999)
    E, H, I_full = 4, 256, 512  # I_local = 256 (multiple of 128!)
    w1_rates = np.array([SINTER_R200, SINTER_R300, SINTER_R400, SINTER_R500_D2], dtype=np.uint8)
    w2_rates = np.array([SINTER_R150, SINTER_R250, SINTER_R350, SINTER_R600_D2], dtype=np.uint8)

    for layout in ("sinter_tiles", "bvt_sb"):
        for gated in (True, False):
            fc1_full = 2 * I_full if gated else I_full
            w1_slabs, w2_slabs = [], []
            w1_offs = np.empty((E,), dtype=np.int64)
            w2_offs = np.empty((E,), dtype=np.int64)
            c1 = c2 = 0
            for e in range(E):
                r1, r2 = int(w1_rates[e]), int(w2_rates[e])
                if layout == "sinter_tiles":
                    b1 = fc1_full * (H // 32) * sinter_tile_bytes(r1)
                    b2 = H * (I_full // 32) * sinter_tile_bytes(r2)
                else:
                    b1 = (fc1_full // 16) * (H // 128) * sinter_sb_bytes(r1)
                    b2 = (H // 16) * (I_full // 128) * sinter_sb_bytes(r2)
                w1_offs[e], w2_offs[e] = c1, c2
                c1 += b1
                c2 += b2
                w1_slabs.append(rng.integers(0, 256, size=(b1,), dtype=np.uint8))
                w2_slabs.append(rng.integers(0, 256, size=(b2,), dtype=np.uint8))

            tp1 = {
                "w1_codes": np.concatenate(w1_slabs),
                "w1_expert_offsets": w1_offs,
                "w1_expert_rates": w1_rates.copy(),
                "w1_row_scales": rng.uniform(0.1, 1.0, size=(E, fc1_full)).astype(np.float16),
                "w2_codes": np.concatenate(w2_slabs),
                "w2_expert_offsets": w2_offs,
                "w2_expert_rates": w2_rates.copy(),
                "w2_row_scales": rng.uniform(0.1, 1.0, size=(E, H)).astype(np.float16),
                "codebook_lut_u16": PAIR8K_U16.copy(),
            }
            r0, r1 = shard_tp1_moe_to_tp2(
                tp1, hidden_in=H, inter_full=I_full, gated=gated, layout=layout
            )
            merged = unshard_tp2_moe_to_tp1(
                r0, r1, hidden_in=H, inter_local=I_full // 2, gated=gated, layout=layout
            )
            for key in tp1:
                assert np.array_equal(tp1[key], merged[key]), f"TP2<->TP1 mismatch on {key} ({layout}, gated={gated})"

            # Verify decoded W1 & W2 equality (0.0 diff) for sinter_tiles
            if layout == "sinter_tiles":
                for e in range(E):
                    rid2 = int(w2_rates[e])
                    tb2 = sinter_tile_bytes(rid2)
                    o2_full = int(tp1["w2_expert_offsets"][e])
                    n2_full = H * (I_full // 32) * tb2
                    t_full = tp1["w2_codes"][o2_full : o2_full + n2_full].reshape(H, I_full // 32, tb2)
                    w2_full = unpack_tile_bytes_to_f32(t_full, rid2).reshape(H, I_full)

                    o2_r0 = int(r0["w2_expert_offsets"][e])
                    o2_r1 = int(r1["w2_expert_offsets"][e])
                    n2_loc = H * ((I_full // 2) // 32) * tb2
                    t_r0 = r0["w2_codes"][o2_r0 : o2_r0 + n2_loc].reshape(H, (I_full // 2) // 32, tb2)
                    t_r1 = r1["w2_codes"][o2_r1 : o2_r1 + n2_loc].reshape(H, (I_full // 2) // 32, tb2)
                    w2_cat = np.concatenate(
                        [
                            unpack_tile_bytes_to_f32(t_r0, rid2).reshape(H, I_full // 2),
                            unpack_tile_bytes_to_f32(t_r1, rid2).reshape(H, I_full // 2),
                        ],
                        axis=1,
                    )
                    assert float(np.max(np.abs(w2_full - w2_cat))) == 0.0

    # Fail-closed guard: I_local % 128 != 0 must raise ValueError
    _assert_raises(
        ValueError,
        shard_tp1_moe_to_tp2,
        tp1,
        hidden_in=H,
        inter_full=384,  # I_local = 192 != multiple of 128
        gated=True,
        layout="sinter_tiles",
    )


def test_ldlq_wava_gaussian_nmse_and_beta_folding() -> None:
    rng = np.random.default_rng(42)
    W = rng.standard_normal((64, 256)).astype(np.float32)

    targets = [
        (SINTER_R200, "R200", 0.060, 0.090),
        (SINTER_R300, "R300", 0.015, 0.025),
        (SINTER_R400, "R400", 0.0038, 0.0068),
        (SINTER_R600_D2, "R600_D2", 0.0001, 0.0006),
    ]
    for rid, label, lo, hi in targets:
        res = encode_sinter_matrix(W, rid, scale_iters=2)
        nmse = res["nmse"]
        sqnr = res["sqnr_db"]
        print(f"  [LDLQ+WAVA] {label:<8} NMSE={nmse:.6f}  SQNR={sqnr:.2f} dB")
        assert lo <= nmse <= hi, f"{label} NMSE={nmse:.6f} outside expected [{lo}, {hi}]"

        # Verify bit-exact decode of packed tiles matches W_hat
        q_dec = unpack_tile_bytes_to_f32(res["tiles_u8"], rid).reshape(W.shape)
        w_enc = q_dec * res["row_scale_fp16"].astype(np.float32)[:, None]
        w_hat_rt = fwht128_np(unpermute_lane128_to_h128_np(w_enc))
        assert float(np.max(np.abs(w_hat_rt - res["W_hat"]))) == 0.0

    # Non-identity Hessian LDLQ test (low-rank structured covariance)
    A = rng.standard_normal((64, 256)).astype(np.float32)
    H_in = (A.T @ A) / 64.0
    res_id = encode_sinter_matrix(W[:32], SINTER_R200, H_in=None, scale_iters=2)
    res_h = encode_sinter_matrix(W[:32], SINTER_R200, H_in=H_in, scale_iters=2)
    e_id = W[:32] - res_id["W_hat"]
    e_h = W[:32] - res_h["W_hat"]
    loss_id = float(np.sum((e_id @ H_in) * e_id))
    loss_h = float(np.sum((e_h @ H_in) * e_h))
    assert loss_h < loss_id, f"Expected Hessian LDLQ ({loss_h:.4f}) < identity ({loss_id:.4f})"

    # 1-scalar beta_e gain folding
    rs = res_id["row_scale_fp16"]
    y_ref = rng.standard_normal((16, 32)).astype(np.float32)
    y_q = y_ref / 1.15
    rs_new, beta = fold_expert_gain_beta(rs, y_ref=y_ref, y_quant=y_q)
    assert abs(beta - 1.15) < 1e-4
    assert rs_new.dtype == np.float16
    assert np.allclose(rs_new.astype(np.float32), rs.astype(np.float32) * 1.15, rtol=2e-3)


def test_safe256_dead_neuron_compaction() -> None:
    rng = np.random.default_rng(2025)
    E, H, I = 4, 128, 1024
    W1 = np.zeros((E, 2 * I, H), dtype=np.float32)
    W2 = np.zeros((E, H, I), dtype=np.float32)

    # Give experts 300, 410, 500, 350 live neurons at scattered indices -> max_live=500 -> Safe256=512
    live_targets = [300, 410, 500, 350]
    for e, n_live in enumerate(live_targets):
        idx = rng.choice(I, size=n_live, replace=False)
        W1[e, idx, :] = rng.standard_normal((n_live, H)).astype(np.float32) * 0.1
        W1[e, I + idx, :] = rng.standard_normal((n_live, H)).astype(np.float32) * 0.1
        W2[e, :, idx] = rng.standard_normal((H, n_live)).astype(np.float32).T * 0.1

    out = compact_dead_neurons_safe256(W1, W2, threshold=2.0**-15, gated=True)
    assert out["orig_inter"] == 1024
    assert out["new_inter"] == 512
    assert out["max_live"] == 500
    assert out["live_dropped"] == 0
    assert out["W1"].shape == (E, 2 * 512, H)
    assert out["W2"].shape == (E, H, 512)
    assert abs(out["saved_ratio"] - 0.5) < 1e-9

    # Verify exact functional equivalence for SwiGLU MoE forward pass on every expert
    x = rng.standard_normal((H,)).astype(np.float32)

    def _silu(v: np.ndarray) -> np.ndarray:
        return v / (1.0 + np.exp(-v))

    for e in range(E):
        g_ref = W1[e, :I] @ x
        u_ref = W1[e, I:] @ x
        y_ref = W2[e] @ (_silu(g_ref) * u_ref)

        In = out["new_inter"]
        g_c = out["W1"][e, :In] @ x
        u_c = out["W1"][e, In:] @ x
        y_c = out["W2"][e] @ (_silu(g_c) * u_c)
        assert float(np.max(np.abs(y_ref - y_c))) < 1e-5


def test_convex_hull_dp_allocation_and_byte_ledger() -> None:
    rng = np.random.default_rng(7)
    E, H, I = 64, 2048, 1024
    importance = rng.lognormal(mean=0.0, sigma=0.9, size=(E,))
    w1_w = 2 * I * H
    w2_w = H * I
    rs_b = (2 * I + H) * 2

    for target_bpw in (1.95, 2.30, 2.75, 3.60):
        w1_r, w2_r, stats = solve_sinter_rate_allocation(
            importance,
            target_bpw,
            w1_weights_per_exp=w1_w,
            w2_weights_per_exp=w2_w,
            row_scale_bytes_per_exp=rs_b,
        )
        assert stats["within_budget"] is True
        assert stats["effective_bpw"] <= target_bpw + 1e-6
        assert stats["effective_bpw"] >= target_bpw - 0.05

        ledger = compute_sinter_byte_ledger(E, H, I, w1_r, w2_r, gated_w1=True)
        assert ledger["total_resident_bytes"] == stats["total_bytes"]
        assert ledger["effective_bpw"] == stats["effective_bpw"]

        # Higher importance experts should receive >= rate on average than lowest importance experts
        order = np.argsort(importance)
        low_mean = float(np.mean([SINTER_RATE_SPECS[int(r)].bpw for r in w1_r[order[:16]]]))
        high_mean = float(np.mean([SINTER_RATE_SPECS[int(r)].bpw for r in w1_r[order[-16:]]]))
        assert high_mean >= low_mean


def test_checkpoint_io_presets_and_cli() -> None:
    # Verify all 6 required presets
    required_presets = {
        "hy41-1x96gb-quality",
        "hy41-2x96gb-flagship",
        "glm53-1x96gb",
        "ds41-2x96gb",
        "ds41-1x256gb",
        "nemochonk422-2x96gb",
    }
    assert required_presets.issubset(set(SINTER_PRESETS.keys()))
    for name in sorted(required_presets):
        plan = plan_mac_budget(name)
        assert plan["fits_in_budget"] is True, f"Preset {name} did not fit: {plan}"

    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}

    # CLI plan-budget
    proc_plan = subprocess.run(
        [sys.executable, "-m", "sinter", "plan-budget", "--preset", "hy41-1x96gb-quality", "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    plan_json = json.loads(proc_plan.stdout)
    assert plan_json["preset"] == "hy41-1x96gb-quality"
    assert plan_json["target_bpw"] == 3.80

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(11)
        W = rng.standard_normal((32, 128)).astype(np.float32)
        w_npy = tmp / "w.npy"
        np.save(w_npy, W)

        # CLI encode-matrix (v3 single-plane -> bvt_hf_standalone_v1)
        ckpt_dir = tmp / "ckpt_r300"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sinter",
                "encode-matrix",
                "--abi",
                "v3",
                "--input",
                str(w_npy),
                "--output",
                str(ckpt_dir),
                "--rate",
                "R300",
                "--scale-iters",
                "1",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )

        # CLI verify (PASS)
        proc_ver = subprocess.run(
            [sys.executable, "-m", "sinter", "verify", str(ckpt_dir), "--json"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        ver_json = json.loads(proc_ver.stdout)
        assert ver_json["ok"] is True
        assert ver_json["schema"] == SCHEMA_HF_STANDALONE
        assert ver_json["lut_sha256"] == CANONICAL_PAIR8K_LUT_SHA256

        # CLI inspect
        proc_ins = subprocess.run(
            [sys.executable, "-m", "sinter", "inspect", str(ckpt_dir), "--json"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        ins_json = json.loads(proc_ins.stdout)
        assert ins_json["verification"]["ok"] is True

        # Dual-plane checkpoint schema
        res_d2 = encode_sinter_matrix(W, SINTER_R500_D2, scale_iters=1)
        d2_dir = tmp / "ckpt_d2"
        save_sinter_checkpoint(
            d2_dir,
            tensors={"tiles_u8": res_d2["tiles_u8"], "row_scale_fp16": res_d2["row_scale_fp16"]},
            schema=SCHEMA_DENSE_DUAL2_STANDALONE,
            manifest_extra={"matrix": {"rows": 32, "cols": 128, "rate_id": SINTER_R500_D2}},
        )
        assert verify_sinter_checkpoint(d2_dir)["ok"] is True

        # Tamper detection: corrupt one byte of shard -> verify MUST fail
        shard_path = ckpt_dir / "model.safetensors"
        raw = bytearray(shard_path.read_bytes())
        raw[-1] ^= 0x01
        shard_path.write_bytes(bytes(raw))
        bad_report = verify_sinter_checkpoint(ckpt_dir)
        assert bad_report["ok"] is False
        assert bad_report["errors"]

        # Pure-Python safetensors round-trip check across dtypes
        st_file = tmp / "rt.safetensors"
        t_in = {
            "u8": np.arange(16, dtype=np.uint8),
            "u16": PAIR8K_U16[:32].copy(),
            "f16": np.linspace(-1, 1, 16, dtype=np.float16),
            "i64": np.array([0, 1024, 2048], dtype=np.int64),
        }
        save_safetensors(t_in, st_file, metadata={"origin": "test"})
        t_out, meta_out = load_safetensors(st_file)
        assert meta_out["origin"] == "test"
        for k, v in t_in.items():
            assert np.array_equal(t_out[k], v)


def _run_all() -> None:
    tests = [
        test_rate_table_matches_wire_abi,
        test_canonical_pair8k_lut_sha256_and_validation,
        test_preexpanded_apple10_luts_half2_and_int8_sqnr,
        test_fwht128_and_qmma_permutations,
        test_bit_exact_roundtrip_all_10_rates_and_3_lut_modes,
        test_bit_exact_bvt_sb_and_sinter_tiles_repack_all_rates,
        test_bit_exact_tp2_tp1_moe_resharding,
        test_ldlq_wava_gaussian_nmse_and_beta_folding,
        test_safe256_dead_neuron_compaction,
        test_convex_hull_dp_allocation_and_byte_ledger,
        test_checkpoint_io_presets_and_cli,
    ]
    for fn in tests:
        print(f"RUN  {fn.__name__} ...")
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} TESTS PASSED.")


if __name__ == "__main__":
    _run_all()
