"""Adversarial security, math, codec, and CLI regression tests for Sinter.

Covers every finding from the Adversarial Security & Math Audit and Open-Source Code Review
(C1-C4, H1-H7, M1-M7, L3-L5).

Runnable via ``pytest`` or directly via ``PYTHONPATH=... python3 tests/test_sinter_adversarial.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from sinter import (
    CANONICAL_V4_P1_8K_D2_SHA256,
    PAIR8K_U16,
    SCHEMA_BVT_V4_STANDALONE,
    SCHEMA_HF_STANDALONE,
    SINTER_A1D32_600,
    SINTER_ALL_RATES,
    SINTER_R300,
    SINTER_R600_D2,
    V4_P1_8K_D2_RMS,
    V4_P1_8K_D2_U16,
    V4_SIGN_XOR_HASH_MSB_D2,
    V4_SIGN_XOR_PAIR_MSB_SWAP,
    compact_dead_neurons_safe256,
    decode_v4_windows_f32,
    encode_sinter_matrix,
    encode_sinter_v4_matrix,
    encode_sinter_v4_vernier_matrix,
    expand_window_lut_i8,
    extract_v4_windows_u32,
    fold_expert_gain_beta,
    inspect_sinter_path,
    load_safetensors,
    pack_v4_ring_u32,
    pad_v4_k64_superblocks,
    prepare_sinter_hpack_chol,
    prepare_v4_ldlq_chol,
    quant_blk32_sinter_wava,
    quant_ring64_v4_wava,
    repack_sinter_tiles_to_bvt_sb,
    save_safetensors,
    save_sinter_checkpoint,
    save_sinter_v4_checkpoint,
    shard_tp1_moe_to_tp2,
    shard_v4_tp1_moe_to_tp2,
    shard_v4_tp1_w2,
    sinter_tile_bytes,
    solve_sinter_rate_allocation,
    strip_v4_k64_padding,
    unpack_tile_bytes_to_f32,
    unpack_v4_superblocks_to_f32,
    unshard_tp2_moe_to_tp1,
    unshard_v4_tp2_moe_to_tp1,
    unshard_v4_tp2_w2,
    v4_matrix_slab_bytes,
    verify_sinter_checkpoint,
    verify_sinter_v4_checkpoint,
)


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _cli_env() -> dict[str, str]:
    repo_root = Path(__file__).resolve().parents[1]
    return {**os.environ, "PYTHONPATH": str(repo_root)}


def _run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "sinter", *args],
        capture_output=True,
        text=True,
        env=_cli_env(),
        check=check,
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _rewrite_sums(ckpt_dir: Path, names: list[str]) -> None:
    lines = [f"{_sha256_file(ckpt_dir / rel)}  {rel}" for rel in sorted(names)]
    (ckpt_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_raw_safetensors(path: Path, header: object, payload: bytes, header_len_override: int | None = None) -> Path:
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hlen = len(hdr_bytes) if header_len_override is None else header_len_override
    path.write_bytes(struct.pack("<Q", hlen) + hdr_bytes + payload)
    return path


# ---------------------------------------------------------------------------
# C1: CLI repack, unshard (v3 & v4), encode-matrix flag validation & defaults
# ---------------------------------------------------------------------------


def test_c1_cli_repack_unshard_and_flag_validation() -> None:
    rng = np.random.default_rng(101)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. CLI repack: tiles-to-sb and sb-to-tiles roundtrip (.npy and .safetensors with default tensor names)
        N, K = 32, 256
        tiles_orig = rng.integers(0, 256, size=(N, K // 32, sinter_tile_bytes(SINTER_R300)), dtype=np.uint8)
        tiles_npy = tmp / "tiles.npy"
        sb_st = tmp / "sb.safetensors"
        tiles_rt_st = tmp / "tiles_rt.safetensors"
        np.save(tiles_npy, tiles_orig)

        _run_cli(
            "repack",
            "--input", str(tiles_npy),
            "--output", str(sb_st),
            "--direction", "tiles-to-sb",
            "--rate", "R300",
        )
        _run_cli(
            "repack",
            "--input", str(sb_st),
            "--output", str(tiles_rt_st),
            "--direction", "sb-to-tiles",
            "--rate", "R300",
            "--rows", str(N),
            "--cols", str(K),
        )
        loaded_tiles, _ = load_safetensors(tiles_rt_st)
        assert np.array_equal(loaded_tiles["tiles_u8"], tiles_orig)

        # Also test tiles-to-sb reading .safetensors with default tensor name ("tiles_u8")
        sb_rt_npy = tmp / "sb_rt.npy"
        _run_cli(
            "repack",
            "--input", str(tiles_rt_st),
            "--output", str(sb_rt_npy),
            "--direction", "tiles-to-sb",
            "--rate", "R300",
        )
        assert np.array_equal(
            np.load(sb_rt_npy, allow_pickle=False),
            repack_sinter_tiles_to_bvt_sb(tiles_orig, SINTER_R300),
        )

        # Missing tensor name raises clean ValueError (exit != 0, no KeyError)
        bad_rep = _run_cli(
            "repack",
            "--input", str(sb_st),
            "--output", str(tmp / "bad.npy"),
            "--direction", "sb-to-tiles",
            "--rate", "R300",
            "--rows", str(N),
            "--cols", str(K),
            "--tensor-name", "nonexistent",
            check=False,
        )
        assert bad_rep.returncode != 0
        assert "ValueError" in bad_rep.stderr and "KeyError" not in bad_rep.stderr

        # 2. CLI unshard for BOTH --abi v3 and --abi v4
        E, H, I_full = 2, 128, 256
        w1_rates_v3 = np.array([SINTER_R300, SINTER_R300], dtype=np.uint8)
        w2_rates_v3 = np.array([SINTER_R300, SINTER_R300], dtype=np.uint8)
        b1_v3 = (2 * I_full) * (H // 32) * sinter_tile_bytes(SINTER_R300)
        b2_v3 = H * (I_full // 32) * sinter_tile_bytes(SINTER_R300)
        tp1_v3 = {
            "w1_codes": rng.integers(0, 256, size=(E * b1_v3,), dtype=np.uint8),
            "w1_expert_offsets": np.array([0, b1_v3], dtype=np.int64),
            "w1_expert_rates": w1_rates_v3,
            "w1_row_scales": rng.uniform(0.1, 1.0, size=(E, 2 * I_full)).astype(np.float16),
            "w2_codes": rng.integers(0, 256, size=(E * b2_v3,), dtype=np.uint8),
            "w2_expert_offsets": np.array([0, b2_v3], dtype=np.int64),
            "w2_expert_rates": w2_rates_v3,
            "w2_row_scales": rng.uniform(0.1, 1.0, size=(E, H)).astype(np.float16),
            "codebook_lut_u16": PAIR8K_U16.copy(),
        }
        v3_r0, v3_r1 = shard_tp1_moe_to_tp2(tp1_v3, hidden_in=H, inter_full=I_full)
        save_safetensors(v3_r0, tmp / "v3_r0.safetensors")
        save_safetensors(v3_r1, tmp / "v3_r1.safetensors")
        _run_cli(
            "unshard",
            "--abi", "v3",
            "--rank0", str(tmp / "v3_r0.safetensors"),
            "--rank1", str(tmp / "v3_r1.safetensors"),
            "--output", str(tmp / "v3_tp1.safetensors"),
            "--hidden", str(H),
            "--inter-local", str(I_full // 2),
        )
        v3_merged, _ = load_safetensors(tmp / "v3_tp1.safetensors")
        for k in tp1_v3:
            assert np.array_equal(v3_merged[k], tp1_v3[k])

        w1_rates_v4 = np.array([5, 7], dtype=np.uint8)
        w2_rates_v4 = np.array([3, 6], dtype=np.uint8)
        w1_slabs = [rng.integers(0, 256, size=(v4_matrix_slab_bytes(2 * I_full, H, int(r)),), dtype=np.uint8) for r in w1_rates_v4]
        w2_slabs = [rng.integers(0, 256, size=(v4_matrix_slab_bytes(H, I_full, int(r)),), dtype=np.uint8) for r in w2_rates_v4]
        tp1_v4 = {
            "w1_codes": np.concatenate(w1_slabs),
            "w1_expert_offsets": np.array([0, w1_slabs[0].size], dtype=np.int64),
            "w1_expert_rates": w1_rates_v4,
            "w1_expert_s_bits": np.array([10, 8], dtype=np.uint8),
            "w1_row_scales": rng.uniform(0.1, 1.0, size=(E, 2 * I_full)).astype(np.float16),
            "w2_codes": np.concatenate(w2_slabs),
            "w2_expert_offsets": np.array([0, w2_slabs[0].size], dtype=np.int64),
            "w2_expert_rates": w2_rates_v4,
            "w2_expert_s_bits": np.array([11, 9], dtype=np.uint8),
            "w2_row_scales": rng.uniform(0.1, 1.0, size=(E, H)).astype(np.float16),
            "codebook_lut_u16": V4_P1_8K_D2_U16.copy(),
        }
        v4_r0, v4_r1 = shard_v4_tp1_moe_to_tp2(tp1_v4, hidden_in=H, inter_full=I_full)
        save_safetensors(v4_r0, tmp / "v4_r0.safetensors")
        save_safetensors(v4_r1, tmp / "v4_r1.safetensors")
        _run_cli(
            "unshard",
            "--abi", "v4",
            "--rank0", str(tmp / "v4_r0.safetensors"),
            "--rank1", str(tmp / "v4_r1.safetensors"),
            "--output", str(tmp / "v4_tp1.safetensors"),
            "--hidden", str(H),
            "--inter-local", str(I_full // 2),
        )
        v4_merged, _ = load_safetensors(tmp / "v4_tp1.safetensors")
        for k in tp1_v4:
            assert np.array_equal(v4_merged[k], tp1_v4[k])

        # 3. encode-matrix defaults to --abi v4 and rejects incompatible v3 flags
        W = rng.standard_normal((32, 128)).astype(np.float32)
        w_npy = tmp / "w.npy"
        np.save(w_npy, W)

        proc_def = _run_cli(
            "encode-matrix", "--input", str(w_npy), "--output", str(tmp / "ckpt_def"),
            "--rate", "R400", "--scale-iters", "1", "--json",
        )
        assert json.loads(proc_def.stdout)["abi"] == "v4"

        for bad_flag in (["--layout", "bvt_sb"], ["--no-qmma"], ["--torch"]):
            proc_bad = _run_cli(
                "encode-matrix", "--abi", "v4", "--input", str(w_npy),
                "--output", str(tmp / "ckpt_bad"), "--rate", "R400", *bad_flag,
                check=False,
            )
            assert proc_bad.returncode != 0
            assert "ValueError" in proc_bad.stderr

        # 4. plan-budget --all does not truncate tier names mid-word
        proc_plan = _run_cli("plan-budget", "--all")
        assert "2x Mac Studio M5 Ultra 96 GB (TB5 RDMA) + NVMe SSD" in proc_plan.stdout

        # 5. inspect prints sign_xor_mode and lut_plane2_sha256 for Vernier checkpoint
        _run_cli(
            "encode-matrix", "--input", str(w_npy), "--output", str(tmp / "ckpt_ver"),
            "--rate", "R250", "--vernier-rate2", "R250", "--vernier-delta", "2", "--scale-iters", "1",
        )
        proc_ins = _run_cli("inspect", str(tmp / "ckpt_ver"))
        assert "Sign-XOR Mode: pair_msb_swap" in proc_ins.stdout
        assert "LUT Plane-2 SHA-256:" in proc_ins.stdout


# ---------------------------------------------------------------------------
# C2: Path traversal & symlink escape rejected fail-closed
# ---------------------------------------------------------------------------


def test_c2_path_traversal_and_symlink_escape() -> None:
    rng = np.random.default_rng(102)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        outside_file = tmp / "secret.txt"
        outside_file.write_text("top-secret-content", encoding="utf-8")
        outside_sha = _sha256_file(outside_file)

        # Reject path traversal in save_sinter_checkpoint & save_sinter_v4_checkpoint
        for bad_name in ("../escape.safetensors", "/tmp/abs.safetensors", "sub/../escape.safetensors", ""):
            _assert_raises(
                ValueError,
                save_sinter_checkpoint,
                tmp / "s_v3",
                tensors={"x": np.zeros((4,), dtype=np.uint8)},
                shard_name=bad_name,
            )
            _assert_raises(
                ValueError,
                save_sinter_v4_checkpoint,
                tmp / "s_v4",
                tensors={"x": np.zeros((4,), dtype=np.uint8)},
                shard_name=bad_name,
            )

        # Build a valid v4 checkpoint to tamper with
        W = rng.standard_normal((32, 128)).astype(np.float32)
        res = encode_sinter_v4_matrix(W, "R400", scale_iters=1)
        ckpt = tmp / "ckpt_v4"
        save_sinter_v4_checkpoint(
            ckpt,
            tensors={"superblocks_u32": res["superblocks_u32"], "row_scale_fp16": res["row_scale_fp16"]},
            manifest_extra={"matrix": {"rows": 32, "cols": 128, "rate_id": 7}},
        )
        assert verify_sinter_checkpoint(ckpt)["ok"] is True

        # 1. Path traversal in SHA256SUMS.txt MUST be rejected WITHOUT leaking outside SHA-256!
        sums_orig = (ckpt / "SHA256SUMS.txt").read_text(encoding="utf-8")
        (ckpt / "SHA256SUMS.txt").write_text(
            sums_orig + f"{'0' * 64}  ../secret.txt\n", encoding="utf-8"
        )
        rep = verify_sinter_v4_checkpoint(ckpt)
        assert rep["ok"] is False
        assert all(outside_sha not in e for e in rep["errors"]), "Leaked SHA-256 of outside file!"

        # Absolute path in SHA256SUMS.txt
        (ckpt / "SHA256SUMS.txt").write_text(
            sums_orig + f"{'0' * 64}  /etc/passwd\n", encoding="utf-8"
        )
        rep_abs = verify_sinter_v4_checkpoint(ckpt)
        assert rep_abs["ok"] is False
        assert any("Absolute" in e or "Unsafe" in e for e in rep_abs["errors"])

        # Restore sums, test symlink in checkpoint dir referenced by SHA256SUMS.txt
        sym_path = ckpt / "link.txt"
        sym_path.symlink_to(outside_file)
        (ckpt / "SHA256SUMS.txt").write_text(
            sums_orig + f"{outside_sha}  link.txt\n", encoding="utf-8"
        )
        rep_sym = verify_sinter_v4_checkpoint(ckpt)
        assert rep_sym["ok"] is False
        assert any("Symlink" in e for e in rep_sym["errors"])
        sym_path.unlink()
        (ckpt / "SHA256SUMS.txt").write_text(sums_orig, encoding="utf-8")

        # 2. Path traversal in manifest.shards
        m_path = ckpt / "bvt_manifest.json"
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["shards"][0]["path"] = "../secret.txt"
        m_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        rep_m = verify_sinter_v4_checkpoint(ckpt)
        assert rep_m["ok"] is False
        assert any("Unsafe shard path" in e for e in rep_m["errors"])


# ---------------------------------------------------------------------------
# C3: Integrity bypass hardening (empty/partial SHA256SUMS, tensor tamper, extra shard)
# ---------------------------------------------------------------------------


def test_c3_integrity_bypass_hardening() -> None:
    rng = np.random.default_rng(103)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        W = rng.standard_normal((32, 128)).astype(np.float32)
        res = encode_sinter_v4_matrix(W, "R400", scale_iters=1)

        def _fresh_ckpt(name: str) -> Path:
            d = tmp / name
            save_sinter_v4_checkpoint(
                d,
                tensors={"superblocks_u32": res["superblocks_u32"], "row_scale_fp16": res["row_scale_fp16"]},
                manifest_extra={"matrix": {"rows": 32, "cols": 128, "rate_id": 7}},
            )
            return d

        # 1. Empty SHA256SUMS.txt rejected
        d1 = _fresh_ckpt("empty_sums")
        (d1 / "SHA256SUMS.txt").write_text("", encoding="utf-8")
        rep1 = verify_sinter_checkpoint(d1)
        assert rep1["ok"] is False
        assert any("empty" in e.lower() for e in rep1["errors"])

        # 2. SHA256SUMS.txt missing shard entry (covers only manifest) rejected
        d2 = _fresh_ckpt("missing_shard_sum")
        _rewrite_sums(d2, ["bvt_manifest.json"])
        rep2 = verify_sinter_checkpoint(d2)
        assert rep2["ok"] is False
        assert any("model.safetensors" in e for e in rep2["errors"])

        # 3. Duplicate path in SHA256SUMS.txt rejected
        d2b = _fresh_ckpt("dup_sums")
        txt = (d2b / "SHA256SUMS.txt").read_text(encoding="utf-8")
        (d2b / "SHA256SUMS.txt").write_text(txt + txt, encoding="utf-8")
        rep2b = verify_sinter_checkpoint(d2b)
        assert rep2b["ok"] is False
        assert any("Duplicate" in e for e in rep2b["errors"])

        # 4. Tampered tensor WITH updated shard hash & SHA256SUMS (but stale manifest.tensors sha256) rejected!
        d3 = _fresh_ckpt("tampered_tensor")
        st_tensors, st_meta = load_safetensors(d3 / "model.safetensors")
        st_tensors["row_scale_fp16"] = st_tensors["row_scale_fp16"].copy()
        st_tensors["row_scale_fp16"][0] = np.float16(9.5)
        save_safetensors(st_tensors, d3 / "model.safetensors", metadata=st_meta)
        m3 = json.loads((d3 / "bvt_manifest.json").read_text(encoding="utf-8"))
        m3["shards"][0]["sha256"] = _sha256_file(d3 / "model.safetensors")
        m3["shards"][0]["size_bytes"] = (d3 / "model.safetensors").stat().st_size
        (d3 / "bvt_manifest.json").write_text(json.dumps(m3, indent=2), encoding="utf-8")
        _rewrite_sums(d3, ["bvt_manifest.json", "model.safetensors"])
        rep3 = verify_sinter_checkpoint(d3)
        assert rep3["ok"] is False
        assert any("row_scale_fp16" in e and "SHA256" in e for e in rep3["errors"])

        # 5. Extra unverified .safetensors file in root rejected!
        d4 = _fresh_ckpt("extra_shard")
        save_safetensors({"rogue": np.zeros((4,), dtype=np.uint8)}, d4 / "rogue.safetensors")
        rep4 = verify_sinter_checkpoint(d4)
        assert rep4["ok"] is False
        assert any("rogue.safetensors" in e for e in rep4["errors"])


# ---------------------------------------------------------------------------
# C4 & H5: Safetensors DoS/zip-bomb hardening & BF16 -> float32 decode
# ---------------------------------------------------------------------------


def test_c4_and_h5_safetensors_hardening_and_bf16() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Overlapping offsets zip-bomb rejected
        p_overlap = _make_raw_safetensors(
            tmp / "overlap.safetensors",
            {
                "a": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
                "b": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
            },
            b"\x00" * 8,
        )
        _assert_raises(ValueError, load_safetensors, p_overlap)

        # 2. Giant header_len rejected BEFORE reading payload
        p_giant = tmp / "giant_hdr.safetensors"
        p_giant.write_bytes(struct.pack("<Q", 1 << 50) + b"{}")
        _assert_raises(ValueError, load_safetensors, p_giant)

        # 3. Negative shape rejected
        p_neg = _make_raw_safetensors(
            tmp / "neg_shape.safetensors",
            {"a": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 0]}},
            b"",
        )
        _assert_raises(ValueError, load_safetensors, p_neg)

        # 4. Trailing unreferenced garbage bytes rejected
        p_trail = _make_raw_safetensors(
            tmp / "trailing.safetensors",
            {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}},
            b"\x01\x02\x03\x04GARBAGE",
        )
        _assert_raises(ValueError, load_safetensors, p_trail)

        # 5. Malformed JSON root (list instead of dict) rejected
        p_list = _make_raw_safetensors(tmp / "list_root.safetensors", [1, 2, 3], b"")
        _assert_raises(ValueError, load_safetensors, p_list)

        # 6. H5: BF16 tensor decodes to exact float32(1.0) by default and raw uint16 when bf16_as_u16=True
        bf16_one = np.array([0x3F80, 0xBF80, 0x4000, 0x0000], dtype="<u2")  # 1.0, -1.0, 2.0, 0.0
        p_bf16 = _make_raw_safetensors(
            tmp / "bf16.safetensors",
            {"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}},
            bf16_one.tobytes(),
        )
        t_f32, _ = load_safetensors(p_bf16)
        assert t_f32["w"].dtype == np.float32
        assert np.array_equal(t_f32["w"], np.array([1.0, -1.0, 2.0, 0.0], dtype=np.float32))

        t_u16, _ = load_safetensors(p_bf16, bf16_as_u16=True)
        assert t_u16["w"].dtype == np.uint16
        assert np.array_equal(t_u16["w"], bf16_one)


# ---------------------------------------------------------------------------
# H1-H7, M1-M7, L3-L5: Math, Codec, Manifest, and Edge-Case Regressions
# ---------------------------------------------------------------------------


def test_h1_v4_k64_padding_bridge() -> None:
    rng = np.random.default_rng(201)
    W = rng.standard_normal((45, 224)).astype(np.float32)  # K % 64 == 32, N % 32 != 0

    res_pad = encode_sinter_v4_matrix(W, "R400", scale_iters=1, apply_h128=False, pad_k64=True)
    res_cmp = encode_sinter_v4_matrix(W, "R400", scale_iters=1, apply_h128=False, pad_k64=False)
    assert res_pad["superblocks_u32"].shape == (2, 8, 8, 16)
    assert res_cmp["superblocks_u32"].shape == (2, 7, 8, 16)
    assert res_pad["guard_k32_b"] is True
    assert res_cmp["guard_k32_b"] is False

    # Explicit bridge helpers produce bit-exact equivalence
    stripped = strip_v4_k64_padding(res_pad["superblocks_u32"], 224)
    repadded = pad_v4_k64_superblocks(res_cmp["superblocks_u32"], 224)
    assert np.array_equal(stripped, res_cmp["superblocks_u32"])
    assert np.array_equal(repadded, res_pad["superblocks_u32"])

    # Unpacking compact with pad_k64=False matches W_hat exactly; pad_k64=True rejects odd stride
    q_cmp = unpack_v4_superblocks_to_f32(res_cmp["superblocks_u32"], "R400", rows=45, cols=224, pad_k64=False)
    w_hat_cmp = q_cmp * res_cmp["row_scale_fp16"].astype(np.float32)[:, None]
    assert float(np.max(np.abs(w_hat_cmp - res_cmp["W_hat"]))) == 0.0
    _assert_raises(ValueError, unpack_v4_superblocks_to_f32, res_cmp["superblocks_u32"], "R400", rows=45, cols=224, pad_k64=True)


def test_h2_and_m6_v4_tp2_fwht128_s_bits_and_bounds() -> None:
    rng = np.random.default_rng(202)
    H = 128
    I_full_64 = 128  # I_local = 64 (valid ONLY when apply_h128=False)
    b2_64 = v4_matrix_slab_bytes(H, I_full_64, 7)
    w2_codes = rng.integers(0, 256, size=(b2_64,), dtype=np.uint8)
    w2_rs = np.ones((H,), dtype=np.float16)

    # I_local % 128 == 64 rejected by default (apply_h128=True), allowed with apply_h128=False
    _assert_raises(ValueError, shard_v4_tp1_w2, w2_codes, w2_rs, rate_id=7, hidden_out=H, inter_full=I_full_64)
    (c0, s0), (c1, s1) = shard_v4_tp1_w2(
        w2_codes, w2_rs, rate_id=7, hidden_out=H, inter_full=I_full_64, apply_h128=False
    )
    _assert_raises(ValueError, unshard_v4_tp2_w2, c0, s0, c1, s1, rate_id=7, hidden_out=H, inter_local=64)
    c_rt, s_rt = unshard_v4_tp2_w2(c0, s0, c1, s1, rate_id=7, hidden_out=H, inter_local=64, apply_h128=False)
    assert np.array_equal(c_rt, w2_codes) and np.array_equal(s_rt, w2_rs)

    # s_bits preservation & mismatch rejection, plus M6 bounds checks (E==0, negative offsets, one-sided LUT)
    E, I_full = 2, 256
    r1s = np.array([3, 5], dtype=np.uint8)
    r2s = np.array([6, 7], dtype=np.uint8)
    w1_slabs = [rng.integers(0, 256, size=(v4_matrix_slab_bytes(2 * I_full, H, int(r)),), dtype=np.uint8) for r in r1s]
    w2_slabs = [rng.integers(0, 256, size=(v4_matrix_slab_bytes(H, I_full, int(r)),), dtype=np.uint8) for r in r2s]
    tp1 = {
        "w1_codes": np.concatenate(w1_slabs),
        "w1_expert_offsets": np.array([0, w1_slabs[0].size], dtype=np.int64),
        "w1_expert_rates": r1s,
        "w1_expert_s_bits": np.array([11, 10], dtype=np.uint8),
        "w1_row_scales": np.ones((E, 2 * I_full), dtype=np.float16),
        "w2_codes": np.concatenate(w2_slabs),
        "w2_expert_offsets": np.array([0, w2_slabs[0].size], dtype=np.int64),
        "w2_expert_rates": r2s,
        "w2_expert_s_bits": np.array([9, 8], dtype=np.uint8),
        "w2_row_scales": np.ones((E, H), dtype=np.float16),
        "codebook_lut_u16": V4_P1_8K_D2_U16.copy(),
    }
    r0, r1 = shard_v4_tp1_moe_to_tp2(tp1, hidden_in=H, inter_full=I_full)
    assert np.array_equal(r0["w1_expert_s_bits"], tp1["w1_expert_s_bits"])
    assert np.array_equal(r1["w2_expert_s_bits"], tp1["w2_expert_s_bits"])
    merged = unshard_v4_tp2_moe_to_tp1(r0, r1, hidden_in=H, inter_local=I_full // 2)
    assert np.array_equal(merged["w1_expert_s_bits"], tp1["w1_expert_s_bits"])
    assert np.array_equal(merged["w2_expert_s_bits"], tp1["w2_expert_s_bits"])

    # Mismatched s_bits across ranks rejected
    r1_bad_sb = dict(r1)
    r1_bad_sb["w1_expert_s_bits"] = np.array([10, 10], dtype=np.uint8)
    _assert_raises(ValueError, unshard_v4_tp2_moe_to_tp1, r0, r1_bad_sb, hidden_in=H, inter_local=I_full // 2)

    # One-sided codebook_lut_u16 rejected cleanly with ValueError (not KeyError)
    r1_no_lut = {k: v for k, v in r1.items() if k != "codebook_lut_u16"}
    _assert_raises(ValueError, unshard_v4_tp2_moe_to_tp1, r0, r1_no_lut, hidden_in=H, inter_local=I_full // 2)

    # Negative expert_offsets rejected (v4 & v3)
    tp1_neg = dict(tp1)
    tp1_neg["w1_expert_offsets"] = np.array([-16, w1_slabs[0].size], dtype=np.int64)
    _assert_raises(ValueError, shard_v4_tp1_moe_to_tp2, tp1_neg, hidden_in=H, inter_full=I_full)

    # E == 0 rejected (v4 & v3)
    tp1_empty = {
        "w1_codes": np.zeros((0,), dtype=np.uint8),
        "w1_expert_offsets": np.zeros((0,), dtype=np.int64),
        "w1_expert_rates": np.zeros((0,), dtype=np.uint8),
        "w1_row_scales": np.zeros((0, 2 * I_full), dtype=np.float16),
        "w2_codes": np.zeros((0,), dtype=np.uint8),
        "w2_expert_offsets": np.zeros((0,), dtype=np.int64),
        "w2_expert_rates": np.zeros((0,), dtype=np.uint8),
        "w2_row_scales": np.zeros((0, H), dtype=np.float16),
    }
    _assert_raises(ValueError, shard_v4_tp1_moe_to_tp2, tp1_empty, hidden_in=H, inter_full=I_full)
    _assert_raises(ValueError, shard_tp1_moe_to_tp2, tp1_empty, hidden_in=H, inter_full=I_full)


def test_h3_wava_extreme_magnitude_closure_and_nonfinite_rejection() -> None:
    rng = np.random.default_rng(203)
    # |x| = 1e16 MUST achieve 0.0 bit-exact circular closure (no 1e30 sentinel corruption or x^2 overflow)
    x_huge_v4 = rng.choice([-1.0, 1.0], size=(4, 128)).astype(np.float32) * np.float32(1e16)
    q_v4, v_v4 = quant_ring64_v4_wava(
        x_huge_v4, None, 6, 10, V4_P1_8K_D2_U16, V4_SIGN_XOR_HASH_MSB_D2, return_v_steps=True
    )
    assert v_v4 is not None
    words = pack_v4_ring_u32(v_v4, 6, 10)
    wins = extract_v4_windows_u32(words, 6, 10, D=64)
    q_dec_v4 = decode_v4_windows_f32(wins, V4_P1_8K_D2_U16, V4_SIGN_XOR_HASH_MSB_D2).reshape(4, 128) / np.float32(V4_P1_8K_D2_RMS)
    assert float(np.max(np.abs(q_v4 - q_dec_v4))) == 0.0

    # v3 WAVA with |x| = 1e16 also achieves 0.0 closure
    x_huge_v3 = rng.choice([-1.0, 1.0], size=(4, 32)).astype(np.float32) * np.float32(1e16)
    q_v3, v_v3 = quant_blk32_sinter_wava(x_huge_v3, None, SINTER_R300, return_v_steps=True)
    assert v_v3 is not None
    from sinter import pack_v_steps_to_tile_bytes
    tb = pack_v_steps_to_tile_bytes(v_v3, SINTER_R300)
    assert float(np.max(np.abs(q_v3 - unpack_tile_bytes_to_f32(tb, SINTER_R300)))) == 0.0

    # Non-finite targets or h_weights rejected fail-closed
    bad_x = np.zeros((2, 128), dtype=np.float32)
    bad_x[0, 5] = np.nan
    _assert_raises(ValueError, quant_ring64_v4_wava, bad_x, None, 6, 10, V4_P1_8K_D2_U16, V4_SIGN_XOR_HASH_MSB_D2)
    bad_h = np.ones((128,), dtype=np.float32)
    bad_h[0] = np.inf
    _assert_raises(ValueError, quant_ring64_v4_wava, np.zeros((2, 128), dtype=np.float32), bad_h, 6, 10, V4_P1_8K_D2_U16, V4_SIGN_XOR_HASH_MSB_D2)

    bad_x3 = np.zeros((2, 32), dtype=np.float32)
    bad_x3[0, 0] = np.inf
    _assert_raises(ValueError, quant_blk32_sinter_wava, bad_x3, None, SINTER_R300)


def test_h4_convex_hull_dp_prefers_a1d32_600_over_r600_d2() -> None:
    imp = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    w1_r, w2_r, stats = solve_sinter_rate_allocation(
        imp,
        target_bpw=6.5,
        allowed_rates=SINTER_ALL_RATES,
    )
    assert SINTER_A1D32_600 in stats["hull_rates"]
    assert SINTER_R600_D2 not in stats["hull_rates"]
    assert np.all(w1_r == SINTER_A1D32_600)
    assert np.all(w2_r == SINTER_A1D32_600)

    # Validation of non-finite / non-positive importance and zero weights
    _assert_raises(ValueError, solve_sinter_rate_allocation, np.array([1.0, np.nan]), 3.0)
    _assert_raises(ValueError, solve_sinter_rate_allocation, np.array([1.0, 0.0]), 3.0)
    _assert_raises(ValueError, solve_sinter_rate_allocation, np.array([1.0, -1.0]), 3.0)
    _assert_raises(
        ValueError,
        solve_sinter_rate_allocation,
        imp,
        3.0,
        w1_weights_per_exp=0,
        w2_weights_per_exp=0,
    )


def test_h6_m1_m2_m3_m4_m5_m7_and_l5_regressions() -> None:
    rng = np.random.default_rng(206)

    # H6: FP16 row_scale overflow clamping + NaN/Inf rejection
    W_giant = rng.standard_normal((32, 128)).astype(np.float32) * np.float32(1e7)
    res_v4_g = encode_sinter_v4_matrix(W_giant, "R400", scale_iters=1)
    assert bool(np.isfinite(res_v4_g["row_scale_fp16"]).all())
    assert float(np.max(res_v4_g["row_scale_fp16"])) <= 65504.0

    res_v3_g = encode_sinter_matrix(W_giant, SINTER_R300, scale_iters=1)
    assert bool(np.isfinite(res_v3_g["row_scale_fp16"]).all())
    assert float(np.max(res_v3_g["row_scale_fp16"])) <= 65504.0

    rs_max = np.array([60000.0], dtype=np.float16)
    rs_folded, _ = fold_expert_gain_beta(rs_max, beta=1.9)
    assert bool(np.isfinite(rs_folded).all())
    assert float(rs_folded[0]) == 65504.0

    W_nan = rng.standard_normal((32, 128)).astype(np.float32)
    W_nan[0, 0] = np.nan
    _assert_raises(ValueError, encode_sinter_matrix, W_nan, SINTER_R300)
    _assert_raises(ValueError, encode_sinter_v4_matrix, W_nan, "R400")
    _assert_raises(ValueError, encode_sinter_v4_vernier_matrix, W_nan, "R250", "R250")
    _assert_raises(ValueError, fold_expert_gain_beta, np.array([np.nan], dtype=np.float16), beta=1.0)

    # M1: Non-PSD (indefinite) H_in Cholesky fallback succeeds cleanly without LinAlgError
    H_indef = np.diag(np.concatenate([np.full(64, 2.0), np.full(64, -50.0)])).astype(np.float32)
    U_v4, H_rot_v4 = prepare_v4_ldlq_chol(H_indef, 128)
    assert bool(np.isfinite(U_v4).all()) and bool(np.isfinite(H_rot_v4).all())
    hp_v3 = prepare_sinter_hpack_chol(H_indef, 128)
    assert bool(np.isfinite(hp_v3["L_chol"]).all())
    H_nan = np.eye(128, dtype=np.float32)
    H_nan[0, 0] = np.nan
    _assert_raises(ValueError, prepare_v4_ldlq_chol, H_nan, 128)
    _assert_raises(ValueError, prepare_sinter_hpack_chol, H_nan, 128)

    # M2: L = 19 rejected in encode/unpack (R400 has k_step=8 -> s_bits=11 gives L=19)
    W_ok = rng.standard_normal((32, 128)).astype(np.float32)
    _assert_raises(ValueError, encode_sinter_v4_matrix, W_ok, "R400", s_bits=11, scale_iters=1)
    _assert_raises(ValueError, encode_sinter_v4_vernier_matrix, W_ok, "R400", "R250", s_bits1=11, scale_iters=1)
    _assert_raises(
        ValueError,
        unpack_v4_superblocks_to_f32,
        np.zeros((1, 4, 8, 16), dtype=np.uint32),
        "R400",
        s_bits=11,
    )

    # M3: Safe256 rejects NaN/Inf and zero dims
    w1_s = np.zeros((256, 128), dtype=np.float32)
    w2_s = np.zeros((128, 128), dtype=np.float32)
    w1_s[0, 0] = np.nan
    _assert_raises(ValueError, compact_dead_neurons_safe256, w1_s, w2_s)
    _assert_raises(
        ValueError,
        compact_dead_neurons_safe256,
        np.zeros((0, 128), dtype=np.float32),
        np.zeros((128, 0), dtype=np.float32),
    )

    # M4: save_sinter_checkpoint rejects v4 schema
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _assert_raises(
            ValueError,
            save_sinter_checkpoint,
            tmp / "bad_schema",
            tensors={"x": np.zeros((4,), dtype=np.uint8)},
            schema=SCHEMA_BVT_V4_STANDALONE,
        )

        # M5: inspect_sinter_path dispatches v4 safetensors LUT validation (rejects legacy pair_msb / negative LUT)
        ckpt_v4 = tmp / "ckpt_v4_m5"
        res_v4 = encode_sinter_v4_matrix(W_ok, "R400", scale_iters=1)
        save_sinter_v4_checkpoint(
            ckpt_v4,
            tensors={"superblocks_u32": res_v4["superblocks_u32"], "row_scale_fp16": res_v4["row_scale_fp16"]},
            manifest_extra={"matrix": {"rows": 32, "cols": 128, "rate_id": 7}},
        )
        info_st = inspect_sinter_path(ckpt_v4 / "model.safetensors")
        assert info_st["lut_sha256"] == CANONICAL_V4_P1_8K_D2_SHA256
        assert info_st["sign_xor_mode"] == V4_SIGN_XOR_HASH_MSB_D2

        # Tamper metadata to legacy pair_msb -> inspect_sinter_path MUST fail closed!
        t_st, m_st = load_safetensors(ckpt_v4 / "model.safetensors")
        m_st["sign_xor_mode"] = "pair_msb"
        bad_st = tmp / "bad_v4.safetensors"
        save_safetensors(t_st, bad_st, metadata=m_st)
        _assert_raises(ValueError, inspect_sinter_path, bad_st)

    # M7: expand_window_lut_i8 enforces L in [11..14] and table-length bounds
    _assert_raises(ValueError, expand_window_lut_i8, np.zeros((4096, 2), dtype=np.int8), 10)
    _assert_raises(ValueError, expand_window_lut_i8, np.zeros((4096, 2), dtype=np.int8), 15)
    _assert_raises(ValueError, expand_window_lut_i8, np.zeros((16, 2), dtype=np.int8), 12)

    # L5: scale_iters <= 0 rejected
    _assert_raises(ValueError, encode_sinter_matrix, W_ok, SINTER_R300, scale_iters=0)
    _assert_raises(ValueError, encode_sinter_v4_matrix, W_ok, "R400", scale_iters=0)
    _assert_raises(ValueError, encode_sinter_v4_vernier_matrix, W_ok, "R250", "R250", scale_iters=-1)


def test_h7_fail_closed_manifest_validation() -> None:
    rng = np.random.default_rng(207)
    W = rng.standard_normal((32, 128)).astype(np.float32)
    res_v = encode_sinter_v4_vernier_matrix(W, "R250", "R250", delta=2, scale_iters=1)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def _make_vernier_ckpt(name: str) -> Path:
            d = tmp / name
            save_sinter_v4_checkpoint(
                d,
                tensors={
                    "superblocks_u32": res_v["superblocks_u32"],
                    "superblocks_plane2_u32": res_v["superblocks_plane2_u32"],
                    "row_scale_fp16": res_v["row_scale_fp16"],
                },
                sign_xor_mode=V4_SIGN_XOR_PAIR_MSB_SWAP,
                vernier_delta=2,
                manifest_extra={
                    "matrix": {"rows": 32, "cols": 128, "rate_id": 3, "rate2_id": 3}
                },
            )
            return d

        # 1. JSON boolean delta: true rejected!
        d_bool = _make_vernier_ckpt("bool_delta")
        m = json.loads((d_bool / "bvt_manifest.json").read_text(encoding="utf-8"))
        m["vernier"]["delta"] = True
        (d_bool / "bvt_manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        _rewrite_sums(d_bool, ["bvt_manifest.json", "model.safetensors"])
        rep_bool = verify_sinter_v4_checkpoint(d_bool)
        assert rep_bool["ok"] is False
        assert any("delta" in e for e in rep_bool["errors"])

        # 2. Wrong vernier.sfb_u16 rejected!
        d_sfb = _make_vernier_ckpt("bad_sfb")
        m = json.loads((d_sfb / "bvt_manifest.json").read_text(encoding="utf-8"))
        m["vernier"]["sfb_u16"] = 9999
        (d_sfb / "bvt_manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        _rewrite_sums(d_sfb, ["bvt_manifest.json", "model.safetensors"])
        rep_sfb = verify_sinter_v4_checkpoint(d_sfb)
        assert rep_sfb["ok"] is False
        assert any("sfb_u16" in e for e in rep_sfb["errors"])

        # 3. Missing matrix.rate2_id when vernier + matrix present rejected!
        d_r2 = _make_vernier_ckpt("missing_rate2")
        m = json.loads((d_r2 / "bvt_manifest.json").read_text(encoding="utf-8"))
        del m["matrix"]["rate2_id"]
        (d_r2 / "bvt_manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        _rewrite_sums(d_r2, ["bvt_manifest.json", "model.safetensors"])
        rep_r2 = verify_sinter_v4_checkpoint(d_r2)
        assert rep_r2["ok"] is False
        assert any("rate2_id" in e for e in rep_r2["errors"])

        # 4. Empty lut.sha256 rejected!
        d_lut = _make_vernier_ckpt("empty_lut_sha")
        m = json.loads((d_lut / "bvt_manifest.json").read_text(encoding="utf-8"))
        m["lut"]["sha256"] = ""
        (d_lut / "bvt_manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        _rewrite_sums(d_lut, ["bvt_manifest.json", "model.safetensors"])
        rep_lut = verify_sinter_v4_checkpoint(d_lut)
        assert rep_lut["ok"] is False
        assert any("lut.sha256" in e for e in rep_lut["errors"])

        # 5. Corrupt JSON manifest fails closed (returns ok=False instead of raising JSONDecodeError)
        d_corrupt = _make_vernier_ckpt("corrupt_json")
        (d_corrupt / "bvt_manifest.json").write_text("{not valid json", encoding="utf-8")
        rep_corrupt = verify_sinter_checkpoint(d_corrupt)
        assert rep_corrupt["ok"] is False
        assert rep_corrupt["errors"]

        # 6. Duplicate rate_ids & matrix.rate_id not in rate_ids rejected
        d_dup = _make_vernier_ckpt("dup_rates")
        m = json.loads((d_dup / "bvt_manifest.json").read_text(encoding="utf-8"))
        m["rate_ids"] = [5, 5]
        m["rate_k_step"] = [6, 6]
        m["rate_s_bits"] = [10, 10]
        (d_dup / "bvt_manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        _rewrite_sums(d_dup, ["bvt_manifest.json", "model.safetensors"])
        rep_dup = verify_sinter_v4_checkpoint(d_dup)
        assert rep_dup["ok"] is False
        assert any("Duplicate rate_id" in e for e in rep_dup["errors"])
        assert any("not declared in manifest rate_ids" in e for e in rep_dup["errors"])

        # 7. v3 invalid layout rejected fail-closed
        d_v3 = tmp / "bad_v3_layout"
        res_v3 = encode_sinter_matrix(W, SINTER_R300, scale_iters=1)
        save_sinter_checkpoint(
            d_v3,
            tensors={"tiles_u8": res_v3["tiles_u8"], "row_scale_fp16": res_v3["row_scale_fp16"]},
            schema=SCHEMA_HF_STANDALONE,
            manifest_extra={"matrix": {"rows": 32, "cols": 128, "rate_id": SINTER_R300}},
        )
        m3 = json.loads((d_v3 / "bvt_manifest.json").read_text(encoding="utf-8"))
        m3["layout"] = "bogus_layout"
        (d_v3 / "bvt_manifest.json").write_text(json.dumps(m3, indent=2), encoding="utf-8")
        _rewrite_sums(d_v3, ["bvt_manifest.json", "model.safetensors"])
        rep_v3 = verify_sinter_checkpoint(d_v3)
        assert rep_v3["ok"] is False
        assert any("Unsupported layout" in e for e in rep_v3["errors"])


def _run_all() -> None:
    tests = [
        test_c1_cli_repack_unshard_and_flag_validation,
        test_c2_path_traversal_and_symlink_escape,
        test_c3_integrity_bypass_hardening,
        test_c4_and_h5_safetensors_hardening_and_bf16,
        test_h1_v4_k64_padding_bridge,
        test_h2_and_m6_v4_tp2_fwht128_s_bits_and_bounds,
        test_h3_wava_extreme_magnitude_closure_and_nonfinite_rejection,
        test_h4_convex_hull_dp_prefers_a1d32_600_over_r600_d2,
        test_h6_m1_m2_m3_m4_m5_m7_and_l5_regressions,
        test_h7_fail_closed_manifest_validation,
    ]
    for fn in tests:
        print(f"RUN  {fn.__name__} ...")
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} ADVERSARIAL REGRESSION TESTS PASSED.")


if __name__ == "__main__":
    _run_all()
