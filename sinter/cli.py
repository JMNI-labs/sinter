"""Command-line interface for the Sinter Quantization & Interchange Toolkit.

Usage: ``python -m sinter <plan-budget|verify|encode-matrix|repack|unshard|inspect> ...``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sinter.checkpoint import (
    CODEC_CONTRACT_V4_INT8,
    SCHEMA_DENSE_DUAL2_STANDALONE,
    SCHEMA_HF_STANDALONE,
    SINTER_PRESETS,
    inspect_sinter_path,
    load_safetensors,
    plan_mac_budget,
    save_safetensors,
    save_sinter_checkpoint,
    save_sinter_v4_checkpoint,
    verify_sinter_checkpoint,
)
from sinter.codec import (
    repack_bvt_sb_to_sinter_tiles,
    repack_sinter_tiles_to_bvt_sb,
    resolve_rate_id,
    sinter_rate_spec,
    unshard_tp2_moe_to_tp1,
)
from sinter.encoder import encode_sinter_matrix
from sinter.v4 import (
    V4_E4M3_CODEC_TOKEN,
    V4_INT8_CODEC_TOKEN,
    V4_RATE_IDS,
    V4_SIGN_XOR_HASH_MSB_D2,
    V4_SIGN_XOR_PAIR_MSB_SWAP,
    V4_S_BITS_FAST,
    V4_S_BITS_FLAGSHIP,
    encode_sinter_v4_matrix,
    encode_sinter_v4_vernier_matrix,
    resolve_v4_rate_id,
    unshard_v4_tp2_moe_to_tp1,
)


def _format_budget_table(plans: list[dict[str, Any]]) -> str:
    preset_w = max(len("PRESET"), *(len(str(p["preset"])) for p in plans))
    tier_w = max(len("TIER"), *(len(str(p["hardware_tier"])) for p in plans))
    header = (
        f"{'PRESET':<{preset_w}}  {'TIER':<{tier_w}}  {'BPW':>5}  {'WEIGHTS':>8}  "
        f"{'BUDGET':>7}  {'HEADROOM':>9}  {'FIT':>4}"
    )
    lines = [header, "-" * len(header)]
    for p in plans:
        lines.append(
            f"{p['preset']:<{preset_w}}  {p['hardware_tier']:<{tier_w}}  {p['target_bpw']:>5.2f}  "
            f"{p['total_resident_gib']:>6.1f}Gi  {p['usable_memory_gib']:>5.0f}Gi  "
            f"{p['kv_headroom_gib']:>7.1f}Gi  {'OK' if p['fits_in_budget'] else 'NO':>4}"
        )
    return "\n".join(lines)


def _load_array_input(in_path: Path, tensor_name: str | None) -> np.ndarray:
    if in_path.suffix == ".npy":
        return np.load(in_path, allow_pickle=False)
    if in_path.suffix == ".safetensors":
        tensors, _ = load_safetensors(in_path)
        if not tensors:
            raise ValueError(f"Safetensors file contains zero tensors: {in_path}")
        if tensor_name is None:
            key = sorted(tensors)[0]
        else:
            if tensor_name not in tensors:
                raise ValueError(
                    f"Tensor {tensor_name!r} not found in {in_path}; available: {sorted(tensors)}"
                )
            key = tensor_name
        return tensors[key]
    raise ValueError(f"Unsupported input format {in_path.suffix!r}; expected .npy or .safetensors")


def _cmd_plan_budget(args: argparse.Namespace) -> int:
    if args.all or not args.preset:
        names = list(SINTER_PRESETS.keys())
    else:
        names = [args.preset]
    plans = [
        plan_mac_budget(
            name,
            override_bpw=args.bpw,
            kv_reserve_gib=args.kv_reserve_gib,
        )
        for name in names
    ]
    if args.json:
        print(json.dumps(plans if len(plans) > 1 else plans[0], indent=2))
    else:
        print(_format_budget_table(plans))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    report = verify_sinter_checkpoint(args.dir)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(
            f"[{status}] {args.dir} schema={report.get('schema')} "
            f"lut_sha256={report.get('lut_sha256')} tensors={report.get('num_tensors', 0)}"
        )
        for err in report.get("errors", []):
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if report["ok"] else 1


def _cmd_encode_matrix(args: argparse.Namespace) -> int:
    if args.abi == "v4":
        if args.layout is not None:
            raise ValueError(
                f"--layout {args.layout!r} is only valid with --abi v3 (BVT v4 always uses hyb_n32k64)"
            )
        if args.no_qmma:
            raise ValueError("--no-qmma is only valid with --abi v3 (BVT v4 does not use QMMA permutation)")
        if args.torch:
            raise ValueError("--torch is only supported with --abi v3; BVT v4 uses vectorized NumPy")
    else:
        if args.sign_xor_mode is not None:
            raise ValueError("--sign-xor-mode is only valid with --abi v4")
        if args.vernier_rate2 is not None:
            raise ValueError("--vernier-rate2 is only valid with --abi v4")
        if args.vernier_delta is not None:
            raise ValueError("--vernier-delta is only valid with --abi v4")
        if args.flagship_s_bits:
            raise ValueError("--flagship-s-bits is only valid with --abi v4")

    W = _load_array_input(Path(args.input), args.tensor_name)

    if args.abi == "v4":
        rid1 = resolve_v4_rate_id(args.rate)
        rate_s_bits = V4_S_BITS_FLAGSHIP if args.flagship_s_bits else V4_S_BITS_FAST
        if args.vernier_rate2:
            vernier_delta = 2 if args.vernier_delta is None else int(args.vernier_delta)
            rid2 = resolve_v4_rate_id(args.vernier_rate2)
            mode = args.sign_xor_mode or V4_SIGN_XOR_PAIR_MSB_SWAP
            if mode != V4_SIGN_XOR_PAIR_MSB_SWAP:
                raise ValueError("BVT v4 Vernier mode requires --sign-xor-mode pair_msb_swap")
            res = encode_sinter_v4_vernier_matrix(
                W,
                rid1,
                rid2,
                delta=vernier_delta,
                scale_iters=args.scale_iters,
                damp=args.damp,
                flagship_s_bits=args.flagship_s_bits,
                apply_h128=not args.no_h128,
            )
            manifest = save_sinter_v4_checkpoint(
                args.output,
                tensors={
                    "superblocks_u32": res["superblocks_u32"],
                    "superblocks_plane2_u32": res["superblocks_plane2_u32"],
                    "row_scale_fp16": res["row_scale_fp16"],
                },
                sign_xor_mode=mode,
                rate_ids=V4_RATE_IDS,
                rate_s_bits=rate_s_bits,
                vernier_delta=vernier_delta,
                manifest_extra={
                    "matrix": {
                        "rows": int(W.shape[0]),
                        "cols": int(W.shape[1]),
                        "rate_id": rid1,
                        "rate_name": res["rate_name"],
                        "rate2_id": rid2,
                        "rate2_name": res["rate2_name"],
                        "delta": vernier_delta,
                        "nmse": round(res["nmse"], 8),
                        "sqnr_db": round(res["sqnr_db"], 4),
                    }
                },
            )
            summary = {
                "abi": "v4",
                "output": str(args.output),
                "rate": f"{res['rate_name']}+{res['rate2_name']} (delta={vernier_delta})",
                "shape": list(W.shape),
                "tile_layout": res["tile_layout"],
                "sign_xor_mode": mode,
                "nmse": round(res["nmse"], 8),
                "sqnr_db": round(res["sqnr_db"], 4),
                "lut_sha256": manifest["lut"]["sha256"],
                "lut_plane2_sha256": manifest["vernier"]["lut_plane2_sha256"],
            }
        else:
            if args.vernier_delta is not None:
                raise ValueError("--vernier-delta requires --vernier-rate2")
            mode = args.sign_xor_mode or V4_SIGN_XOR_HASH_MSB_D2
            res = encode_sinter_v4_matrix(
                W,
                rid1,
                sign_xor_mode=mode,
                scale_iters=args.scale_iters,
                damp=args.damp,
                flagship_s_bits=args.flagship_s_bits,
                apply_h128=not args.no_h128,
            )
            manifest = save_sinter_v4_checkpoint(
                args.output,
                tensors={
                    "superblocks_u32": res["superblocks_u32"],
                    "row_scale_fp16": res["row_scale_fp16"],
                },
                sign_xor_mode=mode,
                rate_ids=V4_RATE_IDS,
                rate_s_bits=rate_s_bits,
                manifest_extra={
                    "matrix": {
                        "rows": int(W.shape[0]),
                        "cols": int(W.shape[1]),
                        "rate_id": rid1,
                        "rate_name": res["rate_name"],
                        "s_bits": int(res["s_bits"]),
                        "nmse": round(res["nmse"], 8),
                        "sqnr_db": round(res["sqnr_db"], 4),
                    }
                },
            )
            summary = {
                "abi": "v4",
                "output": str(args.output),
                "rate": res["rate_name"],
                "shape": list(W.shape),
                "tile_layout": res["tile_layout"],
                "sign_xor_mode": mode,
                "nmse": round(res["nmse"], 8),
                "sqnr_db": round(res["sqnr_db"], 4),
                "lut_sha256": manifest["lut"]["sha256"],
            }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"Encoded {list(W.shape)} @ {summary['rate']} (v4 {summary['tile_layout']} {mode}) -> "
                f"{args.output} [NMSE={res['nmse']:.6f}, SQNR={res['sqnr_db']:.2f} dB]"
            )
        return 0

    if args.no_h128:
        raise ValueError("--no-h128 is only valid with --abi v4")
    layout = args.layout or "sinter_tiles"
    rid = resolve_rate_id(args.rate)
    sp = sinter_rate_spec(rid)
    res = encode_sinter_matrix(
        W,
        rid,
        apply_h128=not args.no_h128,
        qmma_col_order=not args.no_qmma,
        scale_iters=args.scale_iters,
        damp=args.damp,
        use_torch=args.torch,
        include_bvt_sb=(layout == "bvt_sb"),
    )
    schema = SCHEMA_DENSE_DUAL2_STANDALONE if sp.is_dual2 else SCHEMA_HF_STANDALONE
    tensors_out: dict[str, np.ndarray] = {
        "row_scale_fp16": res["row_scale_fp16"],
    }
    if layout == "sinter_tiles":
        tensors_out["tiles_u8"] = res["tiles_u8"]
    else:
        assert res["codes_sb"] is not None
        tensors_out["codes_sb"] = res["codes_sb"]

    manifest = save_sinter_checkpoint(
        args.output,
        tensors=tensors_out,
        schema=schema,
        layout=layout,
        manifest_extra={
            "matrix": {
                "rows": int(W.shape[0]),
                "cols": int(W.shape[1]),
                "rate_id": rid,
                "rate_name": sp.name,
                "nmse": round(res["nmse"], 8),
                "sqnr_db": round(res["sqnr_db"], 4),
            }
        },
    )
    summary = {
        "abi": "v3",
        "output": str(args.output),
        "rate": sp.name,
        "shape": list(W.shape),
        "layout": layout,
        "nmse": round(res["nmse"], 8),
        "sqnr_db": round(res["sqnr_db"], 4),
        "lut_sha256": manifest["lut"]["sha256"],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Encoded {list(W.shape)} @ {sp.name} ({layout}) -> {args.output} "
            f"[NMSE={res['nmse']:.6f}, SQNR={res['sqnr_db']:.2f} dB]"
        )
    return 0


def _cmd_repack(args: argparse.Namespace) -> int:
    rid = resolve_rate_id(args.rate)
    in_path = Path(args.input)
    out_path = Path(args.output)
    if out_path.suffix not in (".npy", ".safetensors"):
        raise ValueError(
            f"Unsupported output format {out_path.suffix!r}; expected .npy or .safetensors"
        )

    default_key = "codes_sb" if args.direction == "sb-to-tiles" else "tiles_u8"
    tensor_key = args.tensor_name if args.tensor_name is not None else default_key
    arr = _load_array_input(in_path, tensor_key if in_path.suffix == ".safetensors" else None)

    if args.direction == "sb-to-tiles":
        if args.rows is None or args.cols is None:
            raise ValueError("--rows and --cols are required for sb-to-tiles")
        out = repack_bvt_sb_to_sinter_tiles(arr, rid, args.rows, args.cols)
        out_key = "tiles_u8"
    else:
        out = repack_sinter_tiles_to_bvt_sb(arr, rid)
        out_key = "codes_sb"

    if out_path.suffix == ".npy":
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, out)
    else:
        save_safetensors({out_key: out}, out_path)
    print(f"Repacked ({args.direction}, rate={sinter_rate_spec(rid).name}) -> {out_path} shape={list(out.shape)}")
    return 0


def _cmd_unshard(args: argparse.Namespace) -> int:
    if args.abi == "v4":
        if args.layout is not None:
            raise ValueError(
                f"--layout {args.layout!r} is only valid with --abi v3 (BVT v4 always uses hyb_n32k64)"
            )
        t0, m0 = load_safetensors(args.rank0)
        t1, m1 = load_safetensors(args.rank1)
        is_int8_0 = (
            m0.get("codec_token") == V4_INT8_CODEC_TOKEN
            or m0.get("codec_contract") == CODEC_CONTRACT_V4_INT8
        )
        is_int8_1 = (
            m1.get("codec_token") == V4_INT8_CODEC_TOKEN
            or m1.get("codec_contract") == CODEC_CONTRACT_V4_INT8
        )
        if is_int8_0 != is_int8_1:
            raise ValueError("Rank 0 and rank 1 shards disagree on HYB-INT8 vs HYB-E4M3 codec metadata")
        codec_token = V4_INT8_CODEC_TOKEN if is_int8_0 else V4_E4M3_CODEC_TOKEN
        out_meta: dict[str, str] | None = None
        if is_int8_0:
            prop_keys = (
                "codec_contract",
                "codec_token",
                "row_scale_mode",
                "sign_xor_mode",
                "lut_sha256",
                "lut_rms",
            )
            out_meta = {}
            for k in prop_keys:
                if (k in m0) != (k in m1) or m0.get(k) != m1.get(k):
                    raise ValueError(f"Rank 0 and rank 1 shards disagree on metadata key {k!r}")
                if k in m0:
                    out_meta[k] = m0[k]
        merged = unshard_v4_tp2_moe_to_tp1(
            t0,
            t1,
            hidden_in=args.hidden,
            inter_local=args.inter_local,
            gated=not args.ungated,
            apply_h128=not args.no_h128,
            codec_token=codec_token,
        )
        save_safetensors(merged, args.output, metadata=out_meta or None)
        print(
            f"Unsharded TP2 -> TP1 (v4 hyb_n32k64 {codec_token}, H={args.hidden}, I_full={2 * args.inter_local}) -> {args.output}"
        )
        return 0

    if args.no_h128:
        raise ValueError("--no-h128 is only valid with --abi v4")
    layout = args.layout or "sinter_tiles"
    t0, _ = load_safetensors(args.rank0)
    t1, _ = load_safetensors(args.rank1)
    merged = unshard_tp2_moe_to_tp1(
        t0,
        t1,
        hidden_in=args.hidden,
        inter_local=args.inter_local,
        gated=not args.ungated,
        layout=layout,
    )
    save_safetensors(merged, args.output)
    print(
        f"Unsharded TP2 -> TP1 (v3 {layout}, H={args.hidden}, I_full={2 * args.inter_local}) -> {args.output}"
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_sinter_path(args.path)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"Kind: {info['kind']}  Path: {info['path']}")
        if info["kind"] == "checkpoint_dir":
            v = info["verification"]
            print(
                f"  Verified: {v['ok']}  Schema: {v.get('schema')}  "
                f"Layout: {v.get('layout')}  Tensors: {v.get('num_tensors')}"
            )
            if v.get("codec_token"):
                print(f"  Codec Token: {v['codec_token']}")
            if v.get("row_scale_mode"):
                print(f"  Row Scale Mode: {v['row_scale_mode']}")
            if v.get("lut_rms") is not None:
                print(f"  LUT RMS: {v['lut_rms']:.8f}")
            if v.get("sign_xor_mode"):
                print(f"  Sign-XOR Mode: {v['sign_xor_mode']}")
            print(f"  LUT SHA-256: {v.get('lut_sha256')}")
            if v.get("lut_plane2_sha256"):
                print(f"  LUT Plane-2 SHA-256: {v['lut_plane2_sha256']}")
        else:
            print(f"  Size: {info['size_bytes']} B  Tensors: {len(info['tensors'])}")
            if info.get("codec_token"):
                print(f"  Codec Token: {info['codec_token']}")
            if info.get("row_scale_mode"):
                print(f"  Row Scale Mode: {info['row_scale_mode']}")
            if info.get("lut_rms") is not None:
                print(f"  LUT RMS: {info['lut_rms']:.8f}")
            if info.get("sign_xor_mode"):
                print(f"  Sign-XOR Mode: {info['sign_xor_mode']}")
            if info.get("lut_sha256"):
                print(f"  LUT SHA-256: {info['lut_sha256']}")
            if info.get("lut_plane2_sha256"):
                print(f"  LUT Plane-2 SHA-256: {info['lut_plane2_sha256']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sinter",
        description=(
            "Sinter Quantization & Interchange Toolkit "
            "(BVT v4 bvt_v4_n32k64 primary & BVT v3.3 bvt_pair_e4m3_v1 legacy interchange)"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan-budget", help="Plan Apple Silicon unified-memory budgets")
    p_plan.add_argument("--preset", type=str, default=None, choices=sorted(SINTER_PRESETS))
    p_plan.add_argument("--all", action="store_true", help="Show all hardware-tier presets")
    p_plan.add_argument("--bpw", type=float, default=None, help="Override target bits/weight")
    p_plan.add_argument("--kv-reserve-gib", type=float, default=8.0, help="Minimum KV headroom GiB")
    p_plan.add_argument("--json", action="store_true", help="Emit JSON output")
    p_plan.set_defaults(func=_cmd_plan_budget)

    p_ver = sub.add_parser(
        "verify",
        help="Verify a standalone BVT v4 (bvt_v4_n32k64) or BVT v3.3 (bvt_pair_e4m3_v1) checkpoint",
    )
    p_ver.add_argument("dir", type=str, help="Checkpoint directory containing bvt_manifest.json")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ver.set_defaults(func=_cmd_verify)

    p_enc = sub.add_parser("encode-matrix", help="Encode a weight matrix (.npy/.safetensors) to Sinter")
    p_enc.add_argument("--input", required=True, help="Input .npy or .safetensors path")
    p_enc.add_argument("--output", required=True, help="Output checkpoint directory")
    p_enc.add_argument(
        "--abi",
        default="v4",
        choices=["v4", "v3"],
        help="Wire ABI version: v4 (hyb_n32k64, default) or v3 (legacy PAIR8K)",
    )
    p_enc.add_argument("--rate", default="R300", help="Sinter rate name or ID (e.g. R200, R300, R400, R600_D2)")
    p_enc.add_argument(
        "--sign-xor-mode",
        default=None,
        choices=[V4_SIGN_XOR_HASH_MSB_D2, V4_SIGN_XOR_PAIR_MSB_SWAP],
        help="BVT v4 sign-XOR unpack mode (default: hash_msb_d2, or pair_msb_swap with --vernier-rate2)",
    )
    p_enc.add_argument("--vernier-rate2", default=None, help="BVT v4 Plane-2 rate for coupled Vernier (e.g. R250, R300)")
    p_enc.add_argument("--vernier-delta", type=int, default=None, help="BVT v4 Vernier UE8M0 shift delta (default: 2)")
    p_enc.add_argument("--flagship-s-bits", action="store_true", help="Use BVT v4 Flagship s_bits schedule")
    p_enc.add_argument("--tensor-name", default=None, help="Tensor name when reading .safetensors")
    p_enc.add_argument(
        "--layout",
        default=None,
        choices=["sinter_tiles", "bvt_sb"],
        help="BVT v3 output layout (only valid with --abi v3; default: sinter_tiles)",
    )
    p_enc.add_argument("--scale-iters", type=int, default=2)
    p_enc.add_argument("--damp", type=float, default=0.03)
    p_enc.add_argument("--no-h128", action="store_true")
    p_enc.add_argument("--no-qmma", action="store_true", help="Disable QMMA column permutation (--abi v3 only)")
    p_enc.add_argument("--torch", action="store_true", help="Use optional PyTorch MPS/CUDA accelerator (--abi v3 only)")
    p_enc.add_argument("--json", action="store_true")
    p_enc.set_defaults(func=_cmd_encode_matrix)

    p_rep = sub.add_parser("repack", help="Convert between Blackwell BVT v3.3 super-blocks and Apple10 tiles")
    p_rep.add_argument("--input", required=True)
    p_rep.add_argument("--output", required=True)
    p_rep.add_argument("--direction", required=True, choices=["sb-to-tiles", "tiles-to-sb"])
    p_rep.add_argument("--rate", required=True)
    p_rep.add_argument("--rows", type=int, default=None)
    p_rep.add_argument("--cols", type=int, default=None)
    p_rep.add_argument(
        "--tensor-name",
        default=None,
        help="Tensor name in .safetensors input (defaults to 'codes_sb' for sb-to-tiles, 'tiles_u8' for tiles-to-sb)",
    )
    p_rep.set_defaults(func=_cmd_repack)

    p_un = sub.add_parser("unshard", help="Unshard TP2 MoE layer safetensors shards into TP1 (v4 or v3)")
    p_un.add_argument("--rank0", required=True)
    p_un.add_argument("--rank1", required=True)
    p_un.add_argument("--output", required=True)
    p_un.add_argument("--abi", default="v4", choices=["v4", "v3"], help="Wire ABI version (default: v4)")
    p_un.add_argument("--hidden", type=int, required=True)
    p_un.add_argument("--inter-local", type=int, required=True)
    p_un.add_argument("--ungated", action="store_true")
    p_un.add_argument("--no-h128", action="store_true", help="Allow I_local %% 64 == 0 without FWHT128 (--abi v4)")
    p_un.add_argument(
        "--layout",
        default=None,
        choices=["sinter_tiles", "bvt_sb"],
        help="BVT v3 layout (only valid with --abi v3; default: sinter_tiles)",
    )
    p_un.set_defaults(func=_cmd_unshard)

    p_ins = sub.add_parser("inspect", help="Inspect a Sinter checkpoint directory or .safetensors file")
    p_ins.add_argument("path", type=str)
    p_ins.add_argument("--json", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


__all__ = ["build_parser", "main"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
