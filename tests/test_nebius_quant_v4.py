#!/usr/bin/env python3
"""Bit-exact & adversarial unit tests for scripts/nebius_quant_hy41_v4.py against sinter.v4."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "nebius_quant_hy41_v4.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sinter.codec import fwht128_np
from sinter.v4 import (
    CANONICAL_V4_P1_8K_D2_SHA256,
    V4_P1_8K_D2_U16,
    V4_SIGN_XOR_HASH_MSB_D2,
    pack_v4_ring_u32,
    unpack_v4_superblocks_to_f32,
)


def _load_script_module():
    spec = importlib.util.spec_from_file_location("nebius_quant_hy41_v4", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rounding) >> np.uint32(16)).astype(np.uint16))


def _write_bf16_safetensors(path: Path, tensors_f32: dict[str, np.ndarray]) -> None:
    hdr: dict[str, object] = {}
    blobs: list[bytes] = []
    off = 0
    for k in sorted(tensors_f32):
        bf16 = _f32_to_bf16_u16(tensors_f32[k])
        raw = np.ascontiguousarray(bf16, dtype="<u2").tobytes()
        hdr[k] = {"dtype": "BF16", "shape": list(bf16.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - (len(hb) % 8)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


class TestNebiusQuantHy41V4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_script_module()

    def test_script_size_under_60_kib(self) -> None:
        size_bytes = SCRIPT_PATH.stat().st_size
        size_kib = size_bytes / 1024.0
        self.assertLess(
            size_bytes,
            60 * 1024,
            f"Script size {size_kib:.2f} KiB exceeds 60 KiB target (64 KiB Nebius --inject-file limit)!",
        )

    def test_resolve_layout_handles_standard_transposed_and_square_down(self) -> None:
        self.assertEqual(self.mod.resolve_layout((512, 3072, 1536), True, 1536, 1536), (False, 3072, 1536))
        self.assertEqual(self.mod.resolve_layout((512, 1536, 3072), True, 1536, 1536), (True, 3072, 1536))
        self.assertEqual(self.mod.resolve_layout((512, 1536, 1536), False, 1536, 1536, prefer_transpose=False), (False, 1536, 1536))
        self.assertEqual(self.mod.resolve_layout((512, 1536, 1536), False, 1536, 1536, prefer_transpose=True), (True, 1536, 1536))
        self.assertEqual(self.mod.resolve_layout((512, 768, 1536), False, 1536, 768), (True, 1536, 768))

    def test_canonical_lut_sha256_and_exact_match(self) -> None:
        lut_u16, lut_f32, lut_h2, lut_rms = self.mod.build_canonical_p1_8k_d2_lut()
        sha = hashlib.sha256(np.ascontiguousarray(lut_u16, dtype="<u2").tobytes()).hexdigest()
        self.assertEqual(sha, CANONICAL_V4_P1_8K_D2_SHA256)
        self.assertTrue(np.array_equal(lut_u16, V4_P1_8K_D2_U16))
        self.assertEqual(float(np.max(np.abs(lut_h2.astype(np.float32) - lut_f32))), 0.0)
        self.assertAlmostEqual(lut_rms, 16.0, delta=0.5)

    def test_h128_matrix_matches_fwht128_np(self) -> None:
        H128 = self.mod.build_h128_matrix()
        eye = np.eye(128, dtype=np.float32)
        ref = fwht128_np(eye)
        self.assertLess(float(np.max(np.abs(H128 - ref))), 1e-6)
        with self.assertRaises(ValueError):
            self.mod.fwht128_np(np.zeros((2, 64), dtype=np.float32))

    def test_r400_ring_packer_bit_exact_with_sinter_v4(self) -> None:
        rng = np.random.default_rng(1234)
        v = rng.integers(0, 256, size=(2, 3, 4, 8, 64), dtype=np.uint8)
        got = self.mod.pack_r400_v_to_superblocks_u32(v)
        ref = pack_v4_ring_u32(v, k_step=8, s_bits=8)
        self.assertTrue(np.array_equal(got, ref))

    def test_parse_layers_spec_and_arg_validation(self) -> None:
        self.assertEqual(self.mod.parse_layers_spec("1..3,5,7-8"), [1, 2, 3, 5, 7, 8])
        for bad in ("", "5..1", "-1", "1.."):
            with self.assertRaises(ValueError):
                self.mod.parse_layers_spec(bad)
        with self.assertRaises(ValueError):
            self.mod.run_quantization(self.mod.parse_args(["--scale-iters", "0", "--cpu-test"]))
        with self.assertRaises(ValueError):
            self.mod.run_quantization(self.mod.parse_args(["--batch-experts", "0", "--cpu-test"]))

    def test_path_traversal_model_id_and_safetensors_guards(self) -> None:
        for bad_id in ("bad", "../etc", "org/..", "../etc/passwd", "a/b/c", "org/model?x=1"):
            with self.assertRaises(ValueError):
                self.mod._validate_model_id(bad_id)
        self.assertEqual(self.mod._validate_model_id("tencent/Hy4.1-flash"), "tencent/Hy4.1-flash")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for bad_rel in ("", "/etc/passwd", "../outside.safetensors", "sub/../../x", "a\\b"):
                with self.assertRaises(ValueError):
                    self.mod._safe_under(root, bad_rel)

            # Oversized safetensors header length must fail closed
            bogus = root / "huge_hdr.safetensors"
            bogus.write_bytes(struct.pack("<Q", 200 * 1024 * 1024) + b"{}")
            with self.assertRaises(ValueError):
                self.mod.read_safetensors_header(bogus)

            # Negative shape [-2, -2] must fail closed
            neg_st = root / "neg_shape.safetensors"
            hb = json.dumps({"w": {"dtype": "F32", "shape": [-2, -2], "data_offsets": [0, 16]}}).encode("utf-8")
            neg_st.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 16)
            with self.assertRaises(ValueError):
                self.mod.open_safetensors_tensor_mmap(neg_st, "w")

    def test_end_to_end_synthetic_hy41_layer_resumability_and_truncation_guard(self) -> None:
        rng = np.random.default_rng(777)
        E, N_w1, N_w2, K = 2, 64, 64, 128
        w1 = (rng.standard_normal((E, N_w1, K)).astype(np.float32)) * 0.03
        w2 = (rng.standard_normal((E, N_w2, K)).astype(np.float32)) * 0.03

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir, out_dir, work_dir = root / "mini_hy41", root / "out", root / "work"
            model_dir.mkdir()
            cfg = {"model_type": "hy_v4_flash", "text_config": {"n_routed_experts": E, "routed_expert_hidden_size": K, "moe_intermediate_size": N_w1 // 2}}
            (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            gu_key, dn_key = "model.layers.1.mlp.experts.gate_up_proj", "model.layers.1.mlp.experts.down_proj"
            _write_bf16_safetensors(model_dir / "shard_gu.safetensors", {gu_key: w1})
            _write_bf16_safetensors(model_dir / "shard_dn.safetensors", {dn_key: w2})
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {gu_key: "shard_gu.safetensors", dn_key: "shard_dn.safetensors"}}), encoding="utf-8"
            )

            args = self.mod.parse_args([
                "--model-id", "tencent/Hy4.1-flash", "--local-model-dir", str(model_dir),
                "--layers", "1..1", "--output-dir", str(out_dir), "--work-dir", str(work_dir),
                "--scale-iters", "2", "--batch-experts", "2", "--cpu-test",
            ])
            res1 = self.mod.run_quantization(args)
            self.assertEqual(res1["processed"], [1])
            self.assertEqual(res1["skipped"], [])

            layer_path = out_dir / "layer_01_sinter_v4_r400.safetensors"
            lut_path = out_dir / "codebook_lut_p1_8k_d2.safetensors"
            manifest_path = out_dir / "bvt_manifest.json"
            sums_path = out_dir / "SHA256SUMS.txt"
            for p in (layer_path, lut_path, manifest_path, sums_path):
                self.assertTrue(p.exists(), f"Missing output artifact {p}")

            lut_mm, lut_dt, lut_shape = self.mod.open_safetensors_tensor_mmap(lut_path, "codebook_lut_u16")
            self.assertEqual((lut_dt, lut_shape), ("U16", (4096,)))
            lut_disk = np.array(lut_mm, dtype=np.uint16)
            self.assertEqual(hashlib.sha256(lut_disk.astype("<u2").tobytes()).hexdigest(), CANONICAL_V4_P1_8K_D2_SHA256)

            for key, w_orig_f32, exp_n in ((gu_key, w1, N_w1), (dn_key, w2, N_w2)):
                sb_mm, sb_dt, sb_shape = self.mod.open_safetensors_tensor_mmap(layer_path, f"{key}.superblocks_u32")
                rs_mm, rs_dt, rs_shape = self.mod.open_safetensors_tensor_mmap(layer_path, f"{key}.row_scale_fp16")
                self.assertEqual((sb_dt, sb_shape), ("U32", (E, exp_n // 32, K // 32, 8, 16)))
                self.assertEqual((rs_dt, rs_shape), ("F16", (E, exp_n)))
                sb_np, rs_np = np.array(sb_mm, dtype=np.uint32), np.array(rs_mm, dtype=np.float16)
                w_bf16_f32 = (_f32_to_bf16_u16(w_orig_f32).astype(np.uint32) << np.uint32(16)).view(np.float32)
                sig_pow = err_pow = 0.0
                for e in range(E):
                    q_sinter_v4 = unpack_v4_superblocks_to_f32(sb_np[e], rate_id="R400", lut_u16=lut_disk, sign_xor_mode=V4_SIGN_XOR_HASH_MSB_D2, s_bits=8)
                    q_script = self.mod.unpack_r400_superblocks_to_f32(sb_np[e], lut_disk)
                    self.assertEqual(float(np.max(np.abs(q_sinter_v4 - q_script))), 0.0)
                    w_hat = fwht128_np(q_sinter_v4 * rs_np[e].astype(np.float32)[:, None])
                    sig_pow += float(np.sum(w_bf16_f32[e].astype(np.float64) ** 2))
                    err_pow += float(np.sum((w_bf16_f32[e].astype(np.float64) - w_hat.astype(np.float64)) ** 2))
                self.assertGreaterEqual(10.0 * math.log10(sig_pow / max(err_pow, 1e-30)), 22.5)

            for line in sums_path.read_text(encoding="utf-8").strip().splitlines():
                exp_sha, fname = line.split("  ", 1)
                self.assertEqual(self.mod.sha256_file(out_dir / fname), exp_sha)

            # Resumability: re-running skips layer 1 and keeps manifest populated even if manifest deleted
            manifest_path.unlink()
            res2 = self.mod.run_quantization(args)
            self.assertEqual(res2["processed"], [])
            self.assertEqual(res2["skipped"], [1])
            self.assertIn("1", res2["manifest"]["layers"])

            # Truncated shard must NOT be treated as completed (B2 regression)
            raw_bytes = layer_path.read_bytes()
            layer_path.write_bytes(raw_bytes[:-16])
            self.assertFalse(self.mod.is_valid_completed_layer_shard(layer_path, 1))

    def test_transposed_square_down_proj_and_nan_rejection(self) -> None:
        rng = np.random.default_rng(999)
        E, H = 1, 128
        # Store [E, K, N] transposed: gate_up=[E, 128, 256], down=[E, 128, 128] (square!)
        w_gu_nk = (rng.standard_normal((E, 256, H)).astype(np.float32)) * 0.03
        # Make down_proj strongly asymmetric (row-scaled vs col-scaled) so wrong transpose is unmistakable
        w_dn_nk = (rng.standard_normal((E, H, H)).astype(np.float32)) * np.linspace(0.01, 0.2, H, dtype=np.float32)[None, :, None]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir, out_dir = root / "m_tr", root / "out_tr"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps({"text_config": {"routed_expert_hidden_size": H, "moe_intermediate_size": H}}), encoding="utf-8"
            )
            gu_key, dn_key = "model.layers.1.mlp.experts.gate_up_proj", "model.layers.1.mlp.experts.down_proj"
            _write_bf16_safetensors(model_dir / "s.safetensors", {gu_key: np.ascontiguousarray(w_gu_nk.transpose(0, 2, 1)),
                                                                  dn_key: np.ascontiguousarray(w_dn_nk.transpose(0, 2, 1))})
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {gu_key: "s.safetensors", dn_key: "s.safetensors"}}), encoding="utf-8"
            )
            args = self.mod.parse_args([
                "--local-model-dir", str(model_dir), "--layers", "1", "--output-dir", str(out_dir),
                "--scale-iters", "1", "--batch-experts", "1", "--halo-wrap", "--cpu-test",
            ])
            res = self.mod.run_quantization(args)
            self.assertEqual(res["processed"], [1])

            # Verify decoded down_proj matches w_dn_nk (transposed), NOT untransposed w_dn_nk.T
            layer_path = out_dir / "layer_01_sinter_v4_r400.safetensors"
            lut_disk = np.array(self.mod.open_safetensors_tensor_mmap(out_dir / "codebook_lut_p1_8k_d2.safetensors", "codebook_lut_u16")[0], dtype=np.uint16)
            sb = np.array(self.mod.open_safetensors_tensor_mmap(layer_path, f"{dn_key}.superblocks_u32")[0], dtype=np.uint32)
            rs = np.array(self.mod.open_safetensors_tensor_mmap(layer_path, f"{dn_key}.row_scale_fp16")[0], dtype=np.float16)
            w_hat = fwht128_np(self.mod.unpack_r400_superblocks_to_f32(sb[0], lut_disk) * rs[0].astype(np.float32)[:, None])
            err_correct = float(np.mean((w_dn_nk[0] - w_hat) ** 2))
            err_wrong = float(np.mean((w_dn_nk[0].T - w_hat) ** 2))
            self.assertLess(err_correct * 20.0, err_wrong, "Square down_proj was NOT transposed consistently with gate_up_proj!")

            # NaN weight injection must fail closed (B3 regression)
            w_nan = w_gu_nk.copy()
            w_nan[0, 0, 0] = np.float32("nan")
            _write_bf16_safetensors(model_dir / "s.safetensors", {gu_key: np.ascontiguousarray(w_nan.transpose(0, 2, 1)),
                                                                  dn_key: np.ascontiguousarray(w_dn_nk.transpose(0, 2, 1))})
            args_nan = self.mod.parse_args([
                "--local-model-dir", str(model_dir), "--layers", "1", "--output-dir", str(root / "out_nan"),
                "--scale-iters", "1", "--batch-experts", "1", "--cpu-test",
            ])
            with self.assertRaises(ValueError):
                self.mod.run_quantization(args_nan)

    def test_cuda_source_sanity(self) -> None:
        src = self.mod.CUDA_R400_SOURCE
        self.assertNotIn("cvt.rn.f16x2.e4m3x2", src)
        self.assertNotIn("union {", src)
        self.assertNotIn("1e30f", src)
        self.assertNotIn("1e20f", src)
        self.assertIn("INFINITY", src)
        self.assertIn("__halves2half2", src)
        self.assertIn("bvt4_r400_encode_cuda", src)
        self.assertIn("0x61C86A4Du", src)
        self.assertIn("0x85EBCA6Bu", src)
        self.assertIn("swz_idx", src)
        self.assertEqual(src.count("{"), src.count("}"))
        self.assertEqual(src.count("("), src.count(")"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
