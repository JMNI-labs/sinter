"""Standalone BVT v4 (``bvt_v4_n32k64``) and v3.3 (``bvt_pair_e4m3_v1``) checkpoint I/O,
pure-Python safetensors codec, fail-closed SHA-256 verification, and Apple Silicon
hardware-tier budget planning presets.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from sinter.codec import (
    CANONICAL_PAIR8K_LUT_SHA256,
    PAIR8K_U16,
    SINTER_LUT_PAIR8K,
    SINTER_RATE_SPECS,
    SINTER_VALID_LUT_MODES,
    sinter_sb_bytes,
    sinter_tile_bytes,
    validate_codebook_lut_u16,
)
from sinter.v4 import (
    CANONICAL_V4_INT8_LUT_SHA256S_BY_MODE,
    CANONICAL_V4_P1_4K_D4_SHA256,
    CANONICAL_V4_P1_8K_D2_SHA256,
    CANONICAL_V4_P2_4K_D4_SHA256,
    V4_ABI_VERSION,
    V4_E4M3_CODEC_TOKEN,
    V4_INT8_CODEC_CONTRACT,
    V4_INT8_CODEC_TOKEN,
    V4_INT8_ROW_SCALE_MODE,
    V4_RATE_IDS,
    V4_RATE_SPECS,
    V4_RESERVED_RATE_IDS,
    V4_SIGN_XOR_HASH_MSB_D2,
    V4_SIGN_XOR_PAIR_MSB_SWAP,
    V4_S_BITS_FAST,
    V4_S_BITS_FLAGSHIP,
    V4_TILE_LAYOUT,
    default_v4_int8_lut_for_mode,
    default_v4_lut_for_mode,
    v4_int8_lut_rms,
    validate_v4_int8_lut,
    validate_v4_lut_u16,
    validate_v4_sign_xor_mode,
)

SCHEMA_HF_STANDALONE: Final[str] = "bvt_hf_standalone_v1"
SCHEMA_DENSE_DUAL2_STANDALONE: Final[str] = "bvt_dense_dual2_hf_standalone.v1"
SCHEMA_BVT_V4_STANDALONE: Final[str] = "bvt_v4_n32k64_standalone_v1"
_V3_CHECKPOINT_SCHEMAS: Final[frozenset[str]] = frozenset(
    {SCHEMA_HF_STANDALONE, SCHEMA_DENSE_DUAL2_STANDALONE}
)
SUPPORTED_CHECKPOINT_SCHEMAS: Final[frozenset[str]] = frozenset(
    {SCHEMA_HF_STANDALONE, SCHEMA_DENSE_DUAL2_STANDALONE, SCHEMA_BVT_V4_STANDALONE}
)
_V3_VALID_LAYOUTS: Final[frozenset[str]] = frozenset({"sinter_tiles", "bvt_sb"})
CODEC_CONTRACT: Final[str] = "bvt_pair_e4m3_v1"
CODEC_CONTRACT_V4: Final[str] = V4_ABI_VERSION
CODEC_CONTRACT_V4_INT8: Final[str] = V4_INT8_CODEC_CONTRACT
MAX_SAFETENSORS_HEADER_BYTES: Final[int] = 100 * 1024 * 1024

# ---------------------------------------------------------------------------
# 1. Pure-Python / NumPy Safetensors Reader & Writer (zero external dependency)
# ---------------------------------------------------------------------------

_NP_TO_ST_DTYPE: Final[dict[np.dtype[Any], str]] = {
    np.dtype("bool"): "BOOL",
    np.dtype("uint8"): "U8",
    np.dtype("int8"): "I8",
    np.dtype("uint16"): "U16",
    np.dtype("int16"): "I16",
    np.dtype("uint32"): "U32",
    np.dtype("int32"): "I32",
    np.dtype("uint64"): "U64",
    np.dtype("int64"): "I64",
    np.dtype("float16"): "F16",
    np.dtype("float32"): "F32",
    np.dtype("float64"): "F64",
}

_ST_TO_NP_DTYPE: Final[dict[str, np.dtype[Any]]] = {
    "BOOL": np.dtype("bool"),
    "U8": np.dtype("uint8"),
    "I8": np.dtype("int8"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "BF16": np.dtype("<u2"),  # raw uint16 view for bfloat16 when numpy has no native bf16
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
}


def save_safetensors(
    tensors: Mapping[str, np.ndarray],
    path: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write ``dict[str, np.ndarray]`` to a standard ``.safetensors`` file.

    Uses ``safetensors.numpy`` when installed and falls back cleanly to a
    bit-identical pure-Python implementation when absent.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_dict = {str(k): str(v) for k, v in (metadata or {}).items()} or None

    try:
        from safetensors.numpy import save_file as st_save_file  # type: ignore[import-not-found]

        ordered = {k: np.ascontiguousarray(tensors[k]) for k in sorted(tensors)}
        st_save_file(ordered, str(out_path), metadata=meta_dict)
        return out_path
    except ImportError:
        pass

    header: dict[str, Any] = {}
    if meta_dict:
        header["__metadata__"] = meta_dict
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        dt_key = np.dtype(arr.dtype.name)
        if dt_key not in _NP_TO_ST_DTYPE:
            raise ValueError(f"Unsupported safetensors dtype {arr.dtype} for tensor {name!r}")
        st_dtype = _NP_TO_ST_DTYPE[dt_key]
        if arr.dtype.itemsize > 1:
            le_arr = np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("<"), copy=False))
            raw = le_arr.tobytes()
        else:
            raw = arr.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    return out_path


def load_safetensors(
    path: str | Path,
    *,
    bf16_as_u16: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read a standard ``.safetensors`` file into ``(tensors, metadata)`` with fail-closed validation.

    Validates header size limits, descriptor schemas, exact arbitrary-precision byte sizes,
    and an exact non-overlapping contiguous partition of ``[0, payload_len]`` before reading
    the tensor payload. Decodes ``BF16`` tensors to ``float32`` by default (set
    ``bf16_as_u16=True`` to keep raw ``uint16`` storage).
    """
    in_path = Path(path)
    with in_path.open("rb") as f:
        file_size = int(os.fstat(f.fileno()).st_size)
        if file_size < 8:
            raise ValueError(f"Invalid safetensors file (too short: {file_size} B): {in_path}")
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Failed reading safetensors header length in {in_path}")
        (header_len_u64,) = struct.unpack("<Q", hdr_len_bytes)
        header_len = int(header_len_u64)
        if header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Safetensors header length {header_len} exceeds maximum "
                f"{MAX_SAFETENSORS_HEADER_BYTES} bytes in {in_path}"
            )
        if 8 + header_len > file_size:
            raise ValueError(
                f"Corrupt safetensors header length {header_len} > file size {file_size} in {in_path}"
            )
        header_raw = f.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"Truncated safetensors header in {in_path}")
        try:
            header = json.loads(header_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed safetensors JSON header in {in_path}: {exc}") from exc
        if not isinstance(header, dict):
            raise ValueError(f"Safetensors header root must be a JSON object in {in_path}")

        payload_len = file_size - (8 + header_len)
        meta: dict[str, str] = {}
        specs: list[tuple[int, int, str, str, tuple[int, ...], np.dtype[Any]]] = []

        for name, info in header.items():
            if not isinstance(name, str):
                raise ValueError(f"Safetensors header key must be a string in {in_path}")
            if name == "__metadata__":
                if not isinstance(info, dict):
                    raise ValueError(f"Safetensors __metadata__ must be an object in {in_path}")
                meta = {str(k): str(v) for k, v in info.items()}
                continue
            if not isinstance(info, dict):
                raise ValueError(f"Tensor descriptor for {name!r} must be an object")
            missing_keys = {"dtype", "shape", "data_offsets"} - set(info.keys())
            if missing_keys:
                raise ValueError(
                    f"Tensor descriptor for {name!r} missing required keys {sorted(missing_keys)}"
                )
            st_dtype = info["dtype"]
            if not isinstance(st_dtype, str) or st_dtype not in _ST_TO_NP_DTYPE:
                raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for tensor {name!r}")
            raw_shape = info["shape"]
            if not isinstance(raw_shape, list) or not all(
                type(d) is int and d >= 0 for d in raw_shape
            ):
                raise ValueError(
                    f"Invalid shape {raw_shape!r} for tensor {name!r}; expected list of non-negative ints"
                )
            raw_offsets = info["data_offsets"]
            if (
                not isinstance(raw_offsets, list)
                or len(raw_offsets) != 2
                or type(raw_offsets[0]) is not int
                or type(raw_offsets[1]) is not int
            ):
                raise ValueError(
                    f"Invalid data_offsets {raw_offsets!r} for tensor {name!r}; expected [start, end] ints"
                )
            start, end = raw_offsets[0], raw_offsets[1]
            if start < 0 or end < start or end > payload_len:
                raise ValueError(
                    f"Out-of-bounds data_offsets {[start, end]} (payload_len={payload_len}) for tensor {name!r}"
                )
            dt = _ST_TO_NP_DTYPE[st_dtype]
            expected_nbytes = math.prod(raw_shape) * int(dt.itemsize)
            if (end - start) != expected_nbytes:
                raise ValueError(
                    f"Byte-size mismatch for tensor {name!r}: offsets span {end - start} B "
                    f"but shape {raw_shape} x {dt.itemsize} B = {expected_nbytes} B"
                )
            specs.append((start, end, name, st_dtype, tuple(raw_shape), dt))

        # Enforce exact non-overlapping contiguous partition of [0, payload_len]
        prev_end = 0
        for start, end, name, _, _, _ in sorted(specs, key=lambda x: (x[0], x[1])):
            if start != prev_end:
                raise ValueError(
                    f"Safetensors data_offsets must form an exact non-overlapping contiguous "
                    f"partition of [0, {payload_len}]; tensor {name!r} starts at {start}, expected {prev_end}"
                )
            prev_end = end
        if prev_end != payload_len:
            raise ValueError(
                f"Safetensors payload has unreferenced trailing bytes: "
                f"tensors cover {prev_end} B of {payload_len} B in {in_path}"
            )

        payload_bytes = f.read(payload_len)
        if len(payload_bytes) != payload_len:
            raise ValueError(f"Truncated safetensors payload in {in_path}")

    payload = memoryview(payload_bytes)
    tensors: dict[str, np.ndarray] = {}
    for start, end, name, st_dtype, shape, dt in specs:
        arr = np.frombuffer(payload[start:end], dtype=dt).reshape(shape).copy()
        if st_dtype == "BF16" and not bf16_as_u16:
            arr = np.ascontiguousarray((arr.astype(np.uint32) << np.uint32(16)).view(np.float32))
        tensors[name] = arr
    return tensors, meta


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_hex_sha256(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(c in "0123456789abcdefABCDEF" for c in val)
    )


def _safe_resolve_under(root: Path, rel: str) -> Path:
    """Resolve ``rel`` strictly underneath ``root``, rejecting traversal, absolute paths, and symlinks."""
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise ValueError(f"Invalid relative path: {rel!r}")
    if rel != rel.strip() or "\\" in rel:
        raise ValueError(f"Invalid relative path: {rel!r}")
    raw_segments = rel.split("/")
    if any(seg in ("", ".", "..") for seg in raw_segments):
        raise ValueError(f"Path traversal or non-canonical segment not allowed: {rel!r}")
    p = Path(rel)
    if p.is_absolute() or p.drive or p.root:
        raise ValueError(f"Absolute path not allowed: {rel!r}")
    parts = p.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Path traversal not allowed: {rel!r}")
    root_resolved = root.resolve()
    cur = root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink component not allowed under checkpoint root: {rel!r}")
    resolved = cur.resolve()
    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
        raise ValueError(f"Path escapes checkpoint root: {rel!r}")
    return resolved


def _verify_checksums_file(root: Path, errors: list[str]) -> tuple[dict[str, str], int]:
    """Verify ``SHA256SUMS.txt`` fail-closed without ever hashing paths outside ``root``."""
    checksummed: dict[str, str] = {}
    checked_files = 0
    try:
        sums_path = _safe_resolve_under(root, "SHA256SUMS.txt")
    except ValueError as exc:
        errors.append(f"Unsafe SHA256SUMS.txt path: {exc}")
        return checksummed, checked_files

    if not sums_path.is_file():
        errors.append(f"Missing checksum file: {root / 'SHA256SUMS.txt'}")
        return checksummed, checked_files

    try:
        text = sums_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"Failed reading SHA256SUMS.txt: {exc}")
        return checksummed, checked_files

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed SHA256SUMS line: {raw_line!r}")
            continue
        expected_hash, rel_path = parts[0].strip(), parts[1].strip()
        if not _is_hex_sha256(expected_hash):
            errors.append(f"Invalid SHA256 digest in SHA256SUMS.txt for {rel_path!r}")
            continue
        try:
            target = _safe_resolve_under(root, rel_path)
        except ValueError as exc:
            errors.append(f"Unsafe path in SHA256SUMS.txt: {exc}")
            continue
        rel_norm = Path(rel_path).as_posix()
        if rel_norm in checksummed:
            errors.append(f"Duplicate path in SHA256SUMS.txt: {rel_norm}")
            continue
        if not target.is_file():
            errors.append(f"Missing file listed in SHA256SUMS.txt: {rel_norm}")
            continue
        actual_hash = _sha256_file(target)
        expected_lower = expected_hash.lower()
        if actual_hash != expected_lower:
            errors.append(f"SHA256 mismatch for {rel_norm}: {actual_hash} != {expected_lower}")
        checksummed[rel_norm] = expected_lower
        checked_files += 1

    if checked_files == 0:
        errors.append("SHA256SUMS.txt is empty")
    return checksummed, checked_files


def _find_safetensors_files(root: Path, errors: list[str]) -> set[str]:
    """List relative POSIX paths of all ``.safetensors`` entries under ``root`` without following symlinks."""
    found: set[str] = set()
    root_resolved = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        dp = Path(dirpath)
        for dname in list(dirnames):
            if (dp / dname).is_symlink():
                dirnames.remove(dname)
        for fname in filenames:
            if not fname.endswith(".safetensors"):
                continue
            fpath = dp / fname
            rel_posix = fpath.relative_to(root_resolved).as_posix()
            if fpath.is_symlink():
                errors.append(f"Symlink .safetensors file not allowed in checkpoint directory: {rel_posix}")
            else:
                found.add(rel_posix)
    return found


def _verify_shards_and_tensors(
    root: Path,
    manifest: Mapping[str, Any],
    checksummed_paths: Mapping[str, str],
    errors: list[str],
) -> tuple[dict[str, np.ndarray], int, list[tuple[str, dict[str, str]]]]:
    """Verify shards, ``SHA256SUMS.txt`` coverage, extra ``.safetensors`` files, and tensor hashes."""
    all_tensors: dict[str, np.ndarray] = {}
    shard_metas: list[tuple[str, dict[str, str]]] = []
    total_shard_bytes = 0
    declared_shard_paths: set[str] = set()

    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        errors.append("Manifest must declare a non-empty shards list")
    else:
        for idx, shard_info in enumerate(shards):
            if not isinstance(shard_info, dict):
                errors.append(f"Manifest shards[{idx}] must be an object")
                continue
            rel = shard_info.get("path")
            if not isinstance(rel, str):
                errors.append(f"Manifest shards[{idx}].path must be a string")
                continue
            try:
                sp = _safe_resolve_under(root, rel)
            except ValueError as exc:
                errors.append(f"Unsafe shard path in manifest: {exc}")
                continue
            rel_norm = Path(rel).as_posix()
            if rel_norm in declared_shard_paths:
                errors.append(f"Duplicate shard path in manifest: {rel_norm}")
                continue
            declared_shard_paths.add(rel_norm)

            if not sp.is_file():
                errors.append(f"Missing shard file: {rel_norm}")
                continue
            actual_size = int(sp.stat().st_size)
            total_shard_bytes += actual_size
            exp_size = shard_info.get("size_bytes")
            if not _is_strict_int(exp_size) or exp_size < 0:
                errors.append(f"Manifest shard {rel_norm} missing valid integer size_bytes")
            elif actual_size != exp_size:
                errors.append(
                    f"Manifest shard size_bytes mismatch for {rel_norm}: {actual_size} != {exp_size}"
                )
            exp_sha = shard_info.get("sha256")
            if not _is_hex_sha256(exp_sha):
                errors.append(f"Manifest shard {rel_norm} missing valid sha256")
            else:
                actual_sha = _sha256_file(sp)
                if actual_sha != exp_sha.lower():
                    errors.append(f"Manifest shard SHA256 mismatch for {rel_norm}")
            try:
                st_tensors, st_meta = load_safetensors(sp)
                shard_metas.append((rel_norm, st_meta))
                for tname, tarr in st_tensors.items():
                    if tname in all_tensors:
                        errors.append(f"Duplicate tensor {tname!r} across shards")
                    else:
                        all_tensors[tname] = tarr
            except Exception as exc:
                errors.append(f"Failed loading safetensors shard {rel_norm}: {exc}")

    # Require SHA256SUMS.txt to cover bvt_manifest.json and every declared shard
    required_sums = {"bvt_manifest.json"} | declared_shard_paths
    for req in sorted(required_sums):
        if req not in checksummed_paths:
            errors.append(f"Required file missing from SHA256SUMS.txt: {req}")

    # Reject any unverified extra .safetensors files under checkpoint root
    for found_rel in sorted(_find_safetensors_files(root, errors)):
        if found_rel not in declared_shard_paths:
            errors.append(f"Unverified extra .safetensors file in checkpoint directory: {found_rel}")

    # Verify every tensor declared in manifest["tensors"] (presence, dtype, shape, nbytes, sha256)
    manifest_tensors = manifest.get("tensors")
    if not isinstance(manifest_tensors, dict) or not manifest_tensors:
        errors.append("Manifest must declare a non-empty tensors object")
    else:
        declared_names = set(manifest_tensors.keys())
        loaded_names = set(all_tensors.keys())
        for missing in sorted(declared_names - loaded_names):
            errors.append(f"Manifest tensor missing from shards: {missing!r}")
        for extra in sorted(loaded_names - declared_names):
            errors.append(f"Unexpected tensor in shards not declared in manifest: {extra!r}")
        for tname in sorted(declared_names & loaded_names):
            entry = manifest_tensors[tname]
            arr = all_tensors[tname]
            if not isinstance(entry, dict):
                errors.append(f"Manifest tensors[{tname!r}] must be an object")
                continue
            exp_dtype = entry.get("dtype")
            exp_shape = entry.get("shape")
            exp_nbytes = entry.get("nbytes")
            exp_tsha = entry.get("sha256")
            if not isinstance(exp_dtype, str) or str(arr.dtype) != exp_dtype:
                errors.append(
                    f"Tensor {tname!r} dtype mismatch: {arr.dtype} != {exp_dtype!r}"
                )
            if (
                not isinstance(exp_shape, list)
                or not all(_is_strict_int(d) and d >= 0 for d in exp_shape)
                or [int(d) for d in arr.shape] != exp_shape
            ):
                errors.append(
                    f"Tensor {tname!r} shape mismatch: {list(arr.shape)} != {exp_shape!r}"
                )
            if not _is_strict_int(exp_nbytes) or int(arr.nbytes) != exp_nbytes:
                errors.append(
                    f"Tensor {tname!r} nbytes mismatch: {int(arr.nbytes)} != {exp_nbytes!r}"
                )
            if not _is_hex_sha256(exp_tsha):
                errors.append(f"Tensor {tname!r} missing valid manifest sha256")
            else:
                actual_tsha = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
                if actual_tsha != exp_tsha.lower():
                    errors.append(
                        f"Tensor {tname!r} SHA256 mismatch: {actual_tsha} != {exp_tsha.lower()}"
                    )

    return all_tensors, total_shard_bytes, shard_metas


# ---------------------------------------------------------------------------
# 2. Standalone HF bvt_pair_e4m3_v1 Checkpoint Writer & Fail-Closed Verifier
# ---------------------------------------------------------------------------


def save_sinter_checkpoint(
    out_dir: str | Path,
    *,
    tensors: Mapping[str, np.ndarray],
    schema: str = SCHEMA_HF_STANDALONE,
    lut_u16: np.ndarray | None = None,
    lut_mode: int = SINTER_LUT_PAIR8K,
    codebook: str = "e4m3_pair8k",
    layout: str = "sinter_tiles",
    shard_name: str = "model.safetensors",
    manifest_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a standalone HF ``bvt_pair_e4m3_v1`` checkpoint with manifest, LUT, and ``SHA256SUMS.txt``."""
    if schema == SCHEMA_BVT_V4_STANDALONE:
        raise ValueError(
            "Use save_sinter_v4_checkpoint() to write BVT v4 (bvt_v4_n32k64_standalone_v1) checkpoints"
        )
    if schema not in _V3_CHECKPOINT_SCHEMAS:
        raise ValueError(
            f"Unsupported v3 checkpoint schema {schema!r}; expected one of {sorted(_V3_CHECKPOINT_SCHEMAS)}"
        )
    if layout not in _V3_VALID_LAYOUTS:
        raise ValueError(
            f"Unsupported v3 layout {layout!r}; expected one of {sorted(_V3_VALID_LAYOUTS)}"
        )
    if isinstance(lut_mode, bool) or int(lut_mode) not in SINTER_VALID_LUT_MODES:
        raise ValueError(f"Unsupported lut_mode={lut_mode!r}")

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    shard_path = _safe_resolve_under(root, shard_name)
    shard_rel = Path(shard_name).as_posix()
    if shard_rel in ("bvt_manifest.json", "SHA256SUMS.txt"):
        raise ValueError(f"shard_name cannot overwrite reserved checkpoint file {shard_rel!r}")

    lut_arr = validate_codebook_lut_u16(PAIR8K_U16 if lut_u16 is None else lut_u16)
    lut_sha256 = hashlib.sha256(lut_arr.astype("<u2", copy=False).tobytes()).hexdigest()

    shard_tensors: dict[str, np.ndarray] = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    shard_tensors["codebook_lut_u16"] = lut_arr

    save_safetensors(
        shard_tensors,
        shard_path,
        metadata={
            "codec_contract": CODEC_CONTRACT,
            "schema": schema,
            "layout": layout,
            "lut_sha256": lut_sha256,
        },
    )

    tensor_entries = {
        k: {
            "dtype": str(v.dtype),
            "shape": [int(d) for d in v.shape],
            "nbytes": int(v.nbytes),
            "sha256": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest(),
        }
        for k, v in sorted(shard_tensors.items())
    }

    manifest: dict[str, Any] = {
        "schema": schema,
        "codec_contract": CODEC_CONTRACT,
        "codebook": codebook,
        "layout": layout,
        "lut_mode": int(lut_mode),
        "lut": {
            "tensor_name": "codebook_lut_u16",
            "entries": int(lut_arr.shape[-1]),
            "num_luts": 1 if lut_arr.ndim == 1 else int(lut_arr.shape[0]),
            "sha256": lut_sha256,
        },
        "shards": [
            {
                "path": shard_rel,
                "size_bytes": int(shard_path.stat().st_size),
                "sha256": _sha256_file(shard_path),
            }
        ],
        "tensors": tensor_entries,
        **(dict(manifest_extra) if manifest_extra else {}),
    }

    manifest_path = _safe_resolve_under(root, "bvt_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Write SHA256SUMS.txt covering manifest and all shard files
    sum_files = sorted([shard_rel, "bvt_manifest.json"])
    lines = [f"{_sha256_file(_safe_resolve_under(root, rel))}  {rel}" for rel in sum_files]
    _safe_resolve_under(root, "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def verify_sinter_checkpoint(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Fail-closed verifier for standalone BVT v4 (``bvt_v4_n32k64``) and v3.3 (``bvt_pair_e4m3_v1``) checkpoints.

    Checks manifest schema, ``SHA256SUMS.txt`` coverage & integrity, shard sizes & hashes,
    every tensor's dtype/shape/nbytes/SHA-256, embedded ``codebook_lut_u16``
    (zero E4M3 NaN/Inf bytes, exact SHA-256), and declared matrix geometry.
    """
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return {"ok": False, "errors": [f"Checkpoint directory does not exist: {root}"]}
    errors: list[str] = []

    try:
        manifest_path = _safe_resolve_under(root, "bvt_manifest.json")
    except ValueError as exc:
        return {"ok": False, "errors": [f"Unsafe manifest path: {exc}"]}

    if not manifest_path.is_file():
        return {"ok": False, "errors": [f"Missing manifest: {root / 'bvt_manifest.json'}"]}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"ok": False, "errors": [f"Failed to read/parse manifest JSON: {exc}"]}

    if not isinstance(manifest, dict):
        return {"ok": False, "errors": ["Manifest root must be a JSON object"]}

    schema = manifest.get("schema")
    if schema == SCHEMA_BVT_V4_STANDALONE:
        return verify_sinter_v4_checkpoint(root)
    if schema not in _V3_CHECKPOINT_SCHEMAS:
        errors.append(f"Unsupported schema {schema!r}")
    if manifest.get("codec_contract") != CODEC_CONTRACT:
        errors.append(f"Unexpected codec_contract {manifest.get('codec_contract')!r}")

    layout = manifest.get("layout")
    if layout not in _V3_VALID_LAYOUTS:
        errors.append(f"Unsupported layout {layout!r}; expected one of {sorted(_V3_VALID_LAYOUTS)}")

    lut_mode_raw = manifest.get("lut_mode")
    if not _is_strict_int(lut_mode_raw) or lut_mode_raw not in SINTER_VALID_LUT_MODES:
        errors.append(f"Invalid lut_mode {lut_mode_raw!r}")

    # Verify SHA256SUMS.txt, shards, extra .safetensors, and every tensor entry
    checksummed_paths, checked_files = _verify_checksums_file(root, errors)
    all_tensors, total_shard_bytes, _ = _verify_shards_and_tensors(root, manifest, checksummed_paths, errors)

    # Verify embedded codebook_lut_u16 and mandatory manifest lut.sha256
    lut_sha256: str | None = None
    lut_meta = manifest.get("lut")
    expected_lut_sha = lut_meta.get("sha256") if isinstance(lut_meta, dict) else None
    if not _is_hex_sha256(expected_lut_sha):
        errors.append("Manifest lut.sha256 must be a non-empty 64-char hex SHA-256")

    if "codebook_lut_u16" not in all_tensors:
        errors.append("Missing embedded codebook_lut_u16 tensor")
    else:
        try:
            lut_arr = validate_codebook_lut_u16(all_tensors["codebook_lut_u16"])
            lut_sha256 = hashlib.sha256(lut_arr.astype("<u2", copy=False).tobytes()).hexdigest()
            if _is_hex_sha256(expected_lut_sha) and lut_sha256 != expected_lut_sha.lower():
                errors.append(f"LUT SHA256 mismatch: {lut_sha256} != {expected_lut_sha.lower()}")
            if (
                manifest.get("codebook") == "e4m3_pair8k"
                and _is_strict_int(lut_mode_raw)
                and lut_mode_raw == SINTER_LUT_PAIR8K
                and lut_sha256 != CANONICAL_PAIR8K_LUT_SHA256
            ):
                errors.append(
                    f"Canonical PAIR8K LUT SHA256 mismatch: {lut_sha256} != {CANONICAL_PAIR8K_LUT_SHA256}"
                )
        except Exception as exc:
            errors.append(f"Invalid codebook_lut_u16: {exc}")

    # Verify optional matrix geometry block if present
    mat_meta = manifest.get("matrix")
    if mat_meta is not None:
        if not isinstance(mat_meta, dict):
            errors.append("Manifest matrix block must be an object")
        else:
            rid = mat_meta.get("rate_id")
            N = mat_meta.get("rows")
            K = mat_meta.get("cols")
            if not _is_strict_int(rid) or rid not in SINTER_RATE_SPECS:
                errors.append(f"Unknown or invalid matrix rate_id={rid!r}")
            elif not (_is_strict_int(N) and _is_strict_int(K) and N > 0 and K > 0):
                errors.append(f"Invalid matrix dimensions rows={N!r}, cols={K!r}")
            elif (N % 16) != 0 or (K % 128) != 0:
                errors.append(
                    f"BVT v3 matrix dimensions must satisfy N%16==0 and K%128==0, got ({N}, {K})"
                )
            elif layout in _V3_VALID_LAYOUTS:
                exp_bytes = (
                    N * (K // 32) * sinter_tile_bytes(rid)
                    if layout == "sinter_tiles"
                    else (N // 16) * (K // 128) * sinter_sb_bytes(rid)
                )
                code_key = "tiles_u8" if layout == "sinter_tiles" else "codes_sb"
                if code_key not in all_tensors:
                    errors.append(f"Matrix checkpoint missing {code_key} tensor for layout={layout!r}")
                else:
                    code_arr = all_tensors[code_key]
                    if code_arr.dtype != np.uint8:
                        errors.append(f"Matrix {code_key} dtype must be uint8, got {code_arr.dtype}")
                    if int(code_arr.nbytes) != exp_bytes:
                        errors.append(
                            f"Matrix payload size mismatch: {code_arr.nbytes} != {exp_bytes}"
                        )
                if "row_scale_fp16" not in all_tensors:
                    errors.append("Matrix checkpoint missing row_scale_fp16 tensor")
                else:
                    rs_arr = all_tensors["row_scale_fp16"]
                    if rs_arr.dtype != np.float16 or rs_arr.shape != (N,):
                        errors.append(
                            f"Matrix row_scale_fp16 must be float16[({N},)], "
                            f"got {rs_arr.dtype}{list(rs_arr.shape)}"
                        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "schema": schema,
        "codec_contract": manifest.get("codec_contract"),
        "layout": layout,
        "lut_mode": lut_mode_raw,
        "lut_sha256": lut_sha256,
        "checked_files": checked_files,
        "num_tensors": len(all_tensors),
        "total_shard_bytes": total_shard_bytes,
    }


# ---------------------------------------------------------------------------
# 2b. Frozen BVT v4 (bvt_v4_n32k64) Standalone Checkpoint Writer & Verifier
# ---------------------------------------------------------------------------


def save_sinter_v4_checkpoint(
    out_dir: str | Path,
    *,
    tensors: Mapping[str, np.ndarray],
    sign_xor_mode: str = V4_SIGN_XOR_HASH_MSB_D2,
    lut_u16: np.ndarray | None = None,
    rate_ids: tuple[int, ...] | list[int] = V4_RATE_IDS,
    rate_s_bits: tuple[int, ...] | list[int] | None = None,
    lut_plane2_u16: np.ndarray | None = None,
    vernier_delta: int | None = None,
    codec_token: str = V4_E4M3_CODEC_TOKEN,
    shard_name: str = "model.safetensors",
    manifest_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a standalone BVT v4 (``bvt_v4_n32k64`` / ``HYB-E4M3`` or ``HYB-INT8``) checkpoint."""
    if codec_token not in (V4_E4M3_CODEC_TOKEN, V4_INT8_CODEC_TOKEN):
        raise ValueError(
            f"Unsupported BVT v4 codec_token={codec_token!r}; "
            f"expected {V4_E4M3_CODEC_TOKEN!r} or {V4_INT8_CODEC_TOKEN!r}"
        )
    is_int8 = codec_token == V4_INT8_CODEC_TOKEN
    mode = validate_v4_sign_xor_mode(sign_xor_mode)
    resolved_rate_s_bits = (
        (V4_S_BITS_FLAGSHIP if is_int8 else V4_S_BITS_FAST)
        if rate_s_bits is None
        else rate_s_bits
    )
    if any(isinstance(r, bool) for r in rate_ids) or any(isinstance(s, bool) for s in resolved_rate_s_bits):
        raise ValueError("rate_ids and rate_s_bits must contain integers, not booleans")
    rids = [int(r) for r in rate_ids]
    sbs = [int(s) for s in resolved_rate_s_bits]
    if not rids or len(rids) != len(sbs):
        raise ValueError(f"rate_ids ({rids}) and rate_s_bits ({sbs}) must be non-empty and equal length")
    if len(set(rids)) != len(rids):
        raise ValueError(f"Duplicate rate_ids are not allowed: {rids}")
    rk_steps: list[int] = []
    for r, s in zip(rids, sbs):
        if r in V4_RESERVED_RATE_IDS or r not in V4_RATE_SPECS:
            raise ValueError(f"Invalid or reserved BVT v4 rate_id={r}")
        ks = V4_RATE_SPECS[r].k_step
        if s < 1 or (s + ks) > 18:
            raise ValueError(f"BVT v4 rate_id={r} has invalid s_bits={s} (L={s + ks} must be <= 18)")
        rk_steps.append(ks)

    lut1_rms: float | None = None
    if is_int8:
        if lut_u16 is None:
            default_lut1, lut1_rms, canonical_sha1 = default_v4_int8_lut_for_mode(mode)
            lut1_arr = validate_v4_int8_lut(default_lut1, mode, expected_sha256=canonical_sha1)
            lut1_sha256 = canonical_sha1
        else:
            lut1_arr = validate_v4_int8_lut(lut_u16, mode)
            lut1_sha256 = hashlib.sha256(lut1_arr.astype("<u2", copy=False).tobytes()).hexdigest()
            if lut1_sha256 not in CANONICAL_V4_INT8_LUT_SHA256S_BY_MODE[mode]:
                raise ValueError(
                    f"HYB-INT8 checkpoint LUT SHA-256 {lut1_sha256} is not a canonical LUT for mode={mode!r}"
                )
            lut1_rms = v4_int8_lut_rms(lut1_arr)
    else:
        default_lut1, _, canonical_sha1 = default_v4_lut_for_mode(mode, plane=1)
        lut1_arr = validate_v4_lut_u16(
            default_lut1 if lut_u16 is None else lut_u16,
            mode,
            expected_sha256=canonical_sha1,
        )
        lut1_sha256 = hashlib.sha256(lut1_arr.astype("<u2", copy=False).tobytes()).hexdigest()

    is_vernier = (lut_plane2_u16 is not None) or (vernier_delta is not None)
    if is_int8 and is_vernier:
        raise ValueError("HYB-INT8 (bvt_pair_int8_v1) is single-plane; Vernier Plane 2 is not supported")
    vernier_block: dict[str, Any] | None = None
    lut2_arr: np.ndarray | None = None
    if is_vernier:
        if mode != V4_SIGN_XOR_PAIR_MSB_SWAP:
            raise ValueError("BVT v4 Vernier checkpoint requires sign_xor_mode='pair_msb_swap'")
        if (
            vernier_delta is None
            or isinstance(vernier_delta, bool)
            or int(vernier_delta) < 1
            or int(vernier_delta) > 12
        ):
            raise ValueError(f"BVT v4 Vernier checkpoint requires integer delta in [1..12], got {vernier_delta!r}")
        default_lut2, _, canonical_sha2 = default_v4_lut_for_mode(mode, plane=2)
        lut2_arr = validate_v4_lut_u16(
            default_lut2 if lut_plane2_u16 is None else lut_plane2_u16,
            mode,
            expected_sha256=canonical_sha2,
        )
        lut2_sha256 = hashlib.sha256(lut2_arr.astype("<u2", copy=False).tobytes()).hexdigest()
        vernier_block = {
            "delta": int(vernier_delta),
            "sfb_u16": 127 | ((127 - int(vernier_delta)) << 8),
            "lut_plane2_tensor_name": "codebook_lut_plane2_u16",
            "lut_plane2_entries": int(lut2_arr.shape[0]),
            "lut_plane2_sha256": lut2_sha256,
        }

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    shard_path = _safe_resolve_under(root, shard_name)
    shard_rel = Path(shard_name).as_posix()
    if shard_rel in ("bvt_manifest.json", "SHA256SUMS.txt"):
        raise ValueError(f"shard_name cannot overwrite reserved checkpoint file {shard_rel!r}")

    shard_tensors: dict[str, np.ndarray] = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    shard_tensors["codebook_lut_u16"] = lut1_arr
    if lut2_arr is not None:
        shard_tensors["codebook_lut_plane2_u16"] = lut2_arr

    contract = CODEC_CONTRACT_V4_INT8 if is_int8 else CODEC_CONTRACT_V4
    st_meta = {
        "codec_contract": contract,
        "schema": SCHEMA_BVT_V4_STANDALONE,
        "tile_layout": V4_TILE_LAYOUT,
        "sign_xor_mode": mode,
        "lut_sha256": lut1_sha256,
    }
    if is_int8:
        st_meta["codec_token"] = V4_INT8_CODEC_TOKEN
        st_meta["row_scale_mode"] = V4_INT8_ROW_SCALE_MODE
        st_meta["lut_rms"] = f"{lut1_rms:.10f}"
    if vernier_block is not None:
        st_meta["vernier_delta"] = str(vernier_block["delta"])
        st_meta["lut_plane2_sha256"] = str(vernier_block["lut_plane2_sha256"])
    save_safetensors(shard_tensors, shard_path, metadata=st_meta)

    tensor_entries = {
        k: {
            "dtype": str(v.dtype),
            "shape": [int(d) for d in v.shape],
            "nbytes": int(v.nbytes),
            "sha256": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest(),
        }
        for k, v in sorted(shard_tensors.items())
    }

    lut_entry: dict[str, Any] = {
        "tensor_name": "codebook_lut_u16",
        "entries": int(lut1_arr.shape[0]),
        "sha256": lut1_sha256,
    }
    if is_int8:
        lut_entry["rms"] = lut1_rms

    manifest: dict[str, Any] = {
        "schema": SCHEMA_BVT_V4_STANDALONE,
        "codec_contract": contract,
        "tile_layout": V4_TILE_LAYOUT,
        "layout": V4_TILE_LAYOUT,
        "sign_xor_mode": mode,
        "rate_ids": rids,
        "rate_k_step": rk_steps,
        "rate_s_bits": sbs,
        "lut": lut_entry,
        "shards": [
            {
                "path": shard_rel,
                "size_bytes": int(shard_path.stat().st_size),
                "sha256": _sha256_file(shard_path),
            }
        ],
        "tensors": tensor_entries,
        **(dict(manifest_extra) if manifest_extra else {}),
    }
    if is_int8:
        manifest["codec_token"] = V4_INT8_CODEC_TOKEN
        manifest["row_scale_mode"] = V4_INT8_ROW_SCALE_MODE
        manifest["lut_rms"] = lut1_rms
    if vernier_block is not None:
        manifest["vernier"] = vernier_block

    manifest_path = _safe_resolve_under(root, "bvt_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sum_files = sorted([shard_rel, "bvt_manifest.json"])
    lines = [f"{_sha256_file(_safe_resolve_under(root, rel))}  {rel}" for rel in sum_files]
    _safe_resolve_under(root, "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def verify_sinter_v4_checkpoint(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Fail-closed verifier for frozen BVT v4 (``bvt_v4_n32k64_standalone_v1``) checkpoints."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return {"ok": False, "errors": [f"Checkpoint directory does not exist: {root}"]}
    errors: list[str] = []

    try:
        manifest_path = _safe_resolve_under(root, "bvt_manifest.json")
    except ValueError as exc:
        return {"ok": False, "errors": [f"Unsafe manifest path: {exc}"]}

    if not manifest_path.is_file():
        return {"ok": False, "errors": [f"Missing manifest: {root / 'bvt_manifest.json'}"]}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"ok": False, "errors": [f"Failed to read/parse manifest JSON: {exc}"]}

    if not isinstance(manifest, dict):
        return {"ok": False, "errors": ["Manifest root must be a JSON object"]}

    schema = manifest.get("schema")
    if schema != SCHEMA_BVT_V4_STANDALONE:
        errors.append(f"Expected BVT v4 schema {SCHEMA_BVT_V4_STANDALONE!r}, got {schema!r}")
    is_int8 = (
        manifest.get("codec_token") == V4_INT8_CODEC_TOKEN
        or manifest.get("codec_contract") == CODEC_CONTRACT_V4_INT8
    )
    if is_int8:
        if manifest.get("codec_contract") != CODEC_CONTRACT_V4_INT8:
            errors.append(
                f"Expected HYB-INT8 codec_contract {CODEC_CONTRACT_V4_INT8!r}, "
                f"got {manifest.get('codec_contract')!r}"
            )
        if manifest.get("codec_token") != V4_INT8_CODEC_TOKEN:
            errors.append(
                f"Expected HYB-INT8 codec_token {V4_INT8_CODEC_TOKEN!r}, "
                f"got {manifest.get('codec_token')!r}"
            )
        if manifest.get("row_scale_mode") != V4_INT8_ROW_SCALE_MODE:
            errors.append(
                f"Expected HYB-INT8 row_scale_mode {V4_INT8_ROW_SCALE_MODE!r}, "
                f"got {manifest.get('row_scale_mode')!r}"
            )
    else:
        if manifest.get("codec_contract") != CODEC_CONTRACT_V4:
            errors.append(
                f"Expected codec_contract {CODEC_CONTRACT_V4!r}, got {manifest.get('codec_contract')!r}"
            )
        raw_ct = manifest.get("codec_token")
        if raw_ct is not None and raw_ct != V4_E4M3_CODEC_TOKEN:
            errors.append(
                f"Unexpected codec_token {raw_ct!r} on HYB-E4M3 checkpoint "
                f"(expected omitted or {V4_E4M3_CODEC_TOKEN!r})"
            )
        if manifest.get("row_scale_mode") is not None:
            errors.append(
                f"Unexpected row_scale_mode {manifest.get('row_scale_mode')!r} on HYB-E4M3 checkpoint"
            )
    if manifest.get("tile_layout") != V4_TILE_LAYOUT:
        errors.append(
            f"Expected tile_layout {V4_TILE_LAYOUT!r}, got {manifest.get('tile_layout')!r}"
        )

    raw_mode = manifest.get("sign_xor_mode")
    mode: str | None = None
    try:
        mode = validate_v4_sign_xor_mode(raw_mode)  # type: ignore[arg-type]
    except Exception as exc:
        errors.append(f"Invalid sign_xor_mode: {exc}")

    # Validate header-driven rate schedule (strict ints, no duplicates)
    rids = manifest.get("rate_ids")
    rks = manifest.get("rate_k_step")
    rsbs = manifest.get("rate_s_bits")
    declared_rate_ids: set[int] = set()
    if not (isinstance(rids, list) and isinstance(rks, list) and isinstance(rsbs, list)) or not rids:
        errors.append("Manifest must declare non-empty rate_ids, rate_k_step, and rate_s_bits lists")
    elif not (len(rids) == len(rks) == len(rsbs)):
        errors.append("Manifest rate_ids, rate_k_step, and rate_s_bits lengths must match")
    else:
        for r, ks, sb in zip(rids, rks, rsbs):
            if not (_is_strict_int(r) and _is_strict_int(ks) and _is_strict_int(sb)):
                errors.append(f"rate_ids/rate_k_step/rate_s_bits entries must be strict ints, got {(r, ks, sb)!r}")
                continue
            if r in declared_rate_ids:
                errors.append(f"Duplicate rate_id={r} in manifest rate_ids")
                continue
            if r in V4_RESERVED_RATE_IDS or r not in V4_RATE_SPECS:
                errors.append(f"Reserved or invalid BVT v4 rate_id={r}")
                continue
            declared_rate_ids.add(r)
            if ks != V4_RATE_SPECS[r].k_step:
                errors.append(f"rate_id={r} k_step={ks} != {V4_RATE_SPECS[r].k_step}")
            if sb < 1 or (sb + ks) > 18:
                errors.append(f"rate_id={r} s_bits={sb} yields unsupported L={sb + ks} (must be 1..18)")

    # Verify SHA256SUMS.txt, shards, extra .safetensors, and every tensor entry
    checksummed_paths, checked_files = _verify_checksums_file(root, errors)
    all_tensors, total_shard_bytes, shard_metas = _verify_shards_and_tensors(
        root, manifest, checksummed_paths, errors
    )

    # Verify canonical Plane-1 LUT & mandatory lut metadata fields
    lut_sha256: str | None = None
    verified_lut_rms: float | None = None
    lut_meta = manifest.get("lut")
    manifest_lut_sha: str | None = None
    manifest_lut_entries: int | None = None
    lut_meta_rms_val: float | None = None
    top_rms_val: float | None = None

    if not isinstance(lut_meta, dict):
        errors.append("Manifest must declare a lut object")
    else:
        if lut_meta.get("tensor_name") != "codebook_lut_u16":
            errors.append(
                f"Manifest lut.tensor_name must be 'codebook_lut_u16', got {lut_meta.get('tensor_name')!r}"
            )
        raw_entries = lut_meta.get("entries")
        if not _is_strict_int(raw_entries) or raw_entries <= 0:
            errors.append(f"Manifest lut.entries must be a positive integer, got {raw_entries!r}")
        else:
            manifest_lut_entries = raw_entries
        raw_sha = lut_meta.get("sha256")
        if not _is_hex_sha256(raw_sha):
            errors.append("Manifest lut.sha256 must be a non-empty 64-char hex SHA-256")
        else:
            manifest_lut_sha = raw_sha.lower()

    if is_int8:
        raw_top_rms = manifest.get("lut_rms")
        if (
            not isinstance(raw_top_rms, (int, float))
            or isinstance(raw_top_rms, bool)
            or not math.isfinite(float(raw_top_rms))
            or float(raw_top_rms) <= 0.0
        ):
            errors.append(f"HYB-INT8 manifest missing valid positive finite lut_rms, got {raw_top_rms!r}")
        else:
            top_rms_val = float(raw_top_rms)

        raw_lut_rms = lut_meta.get("rms") if isinstance(lut_meta, dict) else None
        if (
            not isinstance(raw_lut_rms, (int, float))
            or isinstance(raw_lut_rms, bool)
            or not math.isfinite(float(raw_lut_rms))
            or float(raw_lut_rms) <= 0.0
        ):
            errors.append(f"HYB-INT8 manifest lut.rms missing valid positive finite float, got {raw_lut_rms!r}")
        else:
            lut_meta_rms_val = float(raw_lut_rms)

    if "codebook_lut_u16" not in all_tensors:
        errors.append("Missing embedded codebook_lut_u16 tensor")
    elif mode is not None:
        if is_int8:
            try:
                lut_arr = validate_v4_int8_lut(all_tensors["codebook_lut_u16"], mode)
                if manifest_lut_entries is not None and manifest_lut_entries != int(lut_arr.shape[0]):
                    errors.append(
                        f"Manifest lut.entries mismatch: {manifest_lut_entries} != {int(lut_arr.shape[0])}"
                    )
                lut_sha256 = hashlib.sha256(lut_arr.astype("<u2", copy=False).tobytes()).hexdigest()
                if lut_sha256 not in CANONICAL_V4_INT8_LUT_SHA256S_BY_MODE[mode]:
                    errors.append(
                        f"HYB-INT8 codebook_lut_u16 SHA256 {lut_sha256} is not canonical for mode={mode!r}"
                    )
                if manifest_lut_sha is not None and lut_sha256 != manifest_lut_sha:
                    errors.append(
                        f"Manifest LUT SHA256 mismatch: {lut_sha256} != {manifest_lut_sha}"
                    )
                verified_lut_rms = v4_int8_lut_rms(lut_arr)
                if top_rms_val is not None and abs(top_rms_val - verified_lut_rms) > 1e-7:
                    errors.append(
                        f"HYB-INT8 manifest lut_rms mismatch: {top_rms_val:.10f} != {verified_lut_rms:.10f}"
                    )
                if lut_meta_rms_val is not None and abs(lut_meta_rms_val - verified_lut_rms) > 1e-7:
                    errors.append(
                        f"HYB-INT8 manifest lut.rms mismatch: {lut_meta_rms_val:.10f} != {verified_lut_rms:.10f}"
                    )
            except Exception as exc:
                errors.append(f"Invalid HYB-INT8 codebook_lut_u16: {exc}")
        else:
            expected_canon_p1 = (
                CANONICAL_V4_P1_8K_D2_SHA256
                if mode == V4_SIGN_XOR_HASH_MSB_D2
                else CANONICAL_V4_P1_4K_D4_SHA256
            )
            try:
                lut_arr = validate_v4_lut_u16(
                    all_tensors["codebook_lut_u16"], mode, expected_sha256=expected_canon_p1
                )
                if manifest_lut_entries is not None and manifest_lut_entries != int(lut_arr.shape[0]):
                    errors.append(
                        f"Manifest lut.entries mismatch: {manifest_lut_entries} != {int(lut_arr.shape[0])}"
                    )
                lut_sha256 = hashlib.sha256(lut_arr.astype("<u2", copy=False).tobytes()).hexdigest()
                if manifest_lut_sha is not None and lut_sha256 != manifest_lut_sha:
                    errors.append(f"Manifest LUT SHA256 mismatch: {lut_sha256} != {manifest_lut_sha}")
            except Exception as exc:
                errors.append(f"Invalid BVT v4 codebook_lut_u16: {exc}")

    # Verify per-shard safetensors __metadata__ consistency against bvt_manifest.json (anti-split-brain)
    expected_contract = CODEC_CONTRACT_V4_INT8 if is_int8 else CODEC_CONTRACT_V4
    expected_token = V4_INT8_CODEC_TOKEN if is_int8 else V4_E4M3_CODEC_TOKEN
    expected_lut_sha_ref = lut_sha256 or manifest_lut_sha
    for shard_rel, st_meta in shard_metas:
        if "codec_contract" in st_meta and st_meta["codec_contract"] != expected_contract:
            errors.append(
                f"Shard {shard_rel} __metadata__.codec_contract={st_meta['codec_contract']!r} "
                f"conflicts with manifest ({expected_contract!r})"
            )
        if "codec_token" in st_meta and st_meta["codec_token"] != expected_token:
            errors.append(
                f"Shard {shard_rel} __metadata__.codec_token={st_meta['codec_token']!r} "
                f"conflicts with manifest ({expected_token!r})"
            )
        if "row_scale_mode" in st_meta:
            if not is_int8 or st_meta["row_scale_mode"] != V4_INT8_ROW_SCALE_MODE:
                errors.append(
                    f"Shard {shard_rel} __metadata__.row_scale_mode={st_meta['row_scale_mode']!r} "
                    f"conflicts with manifest"
                )
        if "sign_xor_mode" in st_meta and st_meta["sign_xor_mode"] != raw_mode:
            errors.append(
                f"Shard {shard_rel} __metadata__.sign_xor_mode={st_meta['sign_xor_mode']!r} "
                f"conflicts with manifest ({raw_mode!r})"
            )
        if "lut_sha256" in st_meta:
            st_sha = st_meta["lut_sha256"]
            if not _is_hex_sha256(st_sha):
                errors.append(f"Shard {shard_rel} __metadata__.lut_sha256 is invalid: {st_sha!r}")
            elif expected_lut_sha_ref is not None and st_sha.lower() != expected_lut_sha_ref:
                errors.append(
                    f"Shard {shard_rel} __metadata__.lut_sha256={st_sha.lower()} "
                    f"conflicts with manifest ({expected_lut_sha_ref})"
                )
        if "lut_rms" in st_meta:
            if not is_int8:
                errors.append(f"Shard {shard_rel} has unexpected __metadata__.lut_rms on HYB-E4M3 checkpoint")
            else:
                try:
                    st_rms = float(st_meta["lut_rms"])
                    if not math.isfinite(st_rms) or st_rms <= 0.0:
                        raise ValueError("non-finite or non-positive")
                except ValueError:
                    errors.append(
                        f"Shard {shard_rel} __metadata__.lut_rms is not a valid finite float: {st_meta['lut_rms']!r}"
                    )
                else:
                    ref_rms = verified_lut_rms if verified_lut_rms is not None else top_rms_val
                    if ref_rms is not None and abs(st_rms - ref_rms) > 1e-7:
                        errors.append(
                            f"Shard {shard_rel} __metadata__.lut_rms={st_rms:.10f} "
                            f"conflicts with manifest ({ref_rms:.10f})"
                        )

    # Verify optional Vernier Plane-2 contract
    lut_plane2_sha256: str | None = None
    vernier_meta = manifest.get("vernier")
    if vernier_meta is not None:
        if is_int8:
            errors.append("HYB-INT8 (bvt_pair_int8_v1) is single-plane and forbids a vernier block")
        elif not isinstance(vernier_meta, dict):
            errors.append("Manifest vernier block must be an object")
        else:
            if mode != V4_SIGN_XOR_PAIR_MSB_SWAP:
                errors.append("Vernier checkpoint requires sign_xor_mode='pair_msb_swap'")
            delta = vernier_meta.get("delta")
            if not _is_strict_int(delta) or delta < 1 or delta > 12:
                errors.append(f"Invalid Vernier delta={delta!r}; expected strict integer in [1..12]")
            else:
                exp_sfb = 127 | ((127 - delta) << 8)
                sfb_val = vernier_meta.get("sfb_u16")
                if not _is_strict_int(sfb_val) or sfb_val != exp_sfb:
                    errors.append(
                        f"Invalid Vernier sfb_u16={sfb_val!r}; expected {exp_sfb} for delta={delta}"
                    )
            p2_key = vernier_meta.get("lut_plane2_tensor_name", "codebook_lut_plane2_u16")
            if not isinstance(p2_key, str) or not p2_key:
                errors.append("Invalid Vernier lut_plane2_tensor_name")
            elif p2_key not in all_tensors:
                errors.append(f"Missing embedded Vernier Plane-2 LUT tensor {p2_key!r}")
            else:
                exp_p2_sha = vernier_meta.get("lut_plane2_sha256")
                if not _is_hex_sha256(exp_p2_sha):
                    errors.append("Manifest vernier.lut_plane2_sha256 must be a valid 64-char hex SHA-256")
                try:
                    lut2_arr = validate_v4_lut_u16(
                        all_tensors[p2_key],
                        V4_SIGN_XOR_PAIR_MSB_SWAP,
                        expected_sha256=CANONICAL_V4_P2_4K_D4_SHA256,
                    )
                    lut_plane2_sha256 = hashlib.sha256(
                        lut2_arr.astype("<u2", copy=False).tobytes()
                    ).hexdigest()
                    if _is_hex_sha256(exp_p2_sha) and exp_p2_sha.lower() != lut_plane2_sha256:
                        errors.append(
                            f"Vernier Plane-2 LUT SHA256 mismatch: {lut_plane2_sha256} != {exp_p2_sha.lower()}"
                        )
                except Exception as exc:
                    errors.append(f"Invalid Vernier Plane-2 LUT: {exc}")

    # Verify optional matrix geometry
    mat_meta = manifest.get("matrix")
    if mat_meta is not None:
        if not isinstance(mat_meta, dict):
            errors.append("Manifest matrix block must be an object")
        else:
            rid = mat_meta.get("rate_id")
            N = mat_meta.get("rows")
            K = mat_meta.get("cols")
            pad_k64 = mat_meta.get("pad_k64", True)
            if type(pad_k64) is not bool:
                errors.append(f"Matrix pad_k64 must be a boolean, got {pad_k64!r}")
                pad_k64 = True
            if not _is_strict_int(rid) or rid in V4_RESERVED_RATE_IDS or rid not in V4_RATE_SPECS:
                errors.append(f"Unknown or reserved matrix rate_id={rid!r}")
            elif declared_rate_ids and rid not in declared_rate_ids:
                errors.append(f"Matrix rate_id={rid} is not declared in manifest rate_ids={sorted(declared_rate_ids)}")
            elif not (_is_strict_int(N) and _is_strict_int(K) and N > 0 and K > 0 and (K % 32) == 0):
                errors.append(f"Invalid BVT v4 matrix dimensions rows={N!r}, cols={K!r} (require N>0, K>0, K%32==0)")
            else:
                N_pad = ((N + 31) // 32) * 32
                K_pad = ((K + 63) // 64) * 64 if pad_k64 else K
                sp1 = V4_RATE_SPECS[rid]
                exp_shape = (N_pad // 32, K_pad // 32, 8, sp1.ring_words)
                if "superblocks_u32" not in all_tensors:
                    errors.append("BVT v4 matrix checkpoint missing superblocks_u32 tensor")
                else:
                    sb1_arr = all_tensors["superblocks_u32"]
                    if sb1_arr.dtype != np.uint32:
                        errors.append(f"superblocks_u32 dtype must be uint32, got {sb1_arr.dtype}")
                    if tuple(sb1_arr.shape) != exp_shape:
                        errors.append(
                            f"superblocks_u32 shape mismatch: {tuple(sb1_arr.shape)} != {exp_shape}"
                        )
                if "row_scale_fp16" not in all_tensors:
                    errors.append("BVT v4 matrix checkpoint missing row_scale_fp16 tensor")
                else:
                    rs_arr = all_tensors["row_scale_fp16"]
                    if rs_arr.dtype != np.float16 or rs_arr.shape != (N,):
                        errors.append(
                            f"Matrix row_scale_fp16 must be float16[({N},)], "
                            f"got {rs_arr.dtype}{list(rs_arr.shape)}"
                        )
                if vernier_meta is not None:
                    rid2 = mat_meta.get("rate2_id")
                    if not _is_strict_int(rid2):
                        errors.append("Vernier matrix checkpoint requires integer matrix.rate2_id")
                    elif rid2 in V4_RESERVED_RATE_IDS or rid2 not in V4_RATE_SPECS:
                        errors.append(f"Unknown or reserved Vernier matrix rate2_id={rid2}")
                    elif declared_rate_ids and rid2 not in declared_rate_ids:
                        errors.append(
                            f"Vernier matrix rate2_id={rid2} is not declared in manifest rate_ids={sorted(declared_rate_ids)}"
                        )
                    else:
                        sp2 = V4_RATE_SPECS[rid2]
                        exp_shape2 = (N_pad // 32, K_pad // 32, 8, sp2.ring_words)
                        if "superblocks_plane2_u32" not in all_tensors:
                            errors.append("Vernier matrix checkpoint missing superblocks_plane2_u32")
                        else:
                            sb2_arr = all_tensors["superblocks_plane2_u32"]
                            if sb2_arr.dtype != np.uint32:
                                errors.append(
                                    f"superblocks_plane2_u32 dtype must be uint32, got {sb2_arr.dtype}"
                                )
                            if tuple(sb2_arr.shape) != exp_shape2:
                                errors.append(
                                    f"superblocks_plane2_u32 shape mismatch: "
                                    f"{tuple(sb2_arr.shape)} != {exp_shape2}"
                                )

    report_out: dict[str, Any] = {
        "ok": len(errors) == 0,
        "errors": errors,
        "schema": schema,
        "codec_contract": manifest.get("codec_contract"),
        "tile_layout": manifest.get("tile_layout"),
        "layout": manifest.get("tile_layout"),
        "sign_xor_mode": raw_mode,
        "lut_sha256": lut_sha256,
        "lut_plane2_sha256": lut_plane2_sha256,
        "checked_files": checked_files,
        "num_tensors": len(all_tensors),
        "total_shard_bytes": total_shard_bytes,
    }
    if is_int8:
        report_out["codec_token"] = manifest.get("codec_token")
        report_out["row_scale_mode"] = manifest.get("row_scale_mode")
        report_out["lut_rms"] = verified_lut_rms
    return report_out


def inspect_sinter_path(path: str | Path) -> dict[str, Any]:
    """Inspect a Sinter checkpoint directory or standalone ``.safetensors`` file."""
    p = Path(path)
    if p.is_dir():
        report = verify_sinter_checkpoint(p)
        manifest: dict[str, Any] = {}
        try:
            manifest_path = _safe_resolve_under(p, "bvt_manifest.json")
            if manifest_path.is_file():
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    manifest = loaded
        except Exception:
            manifest = {}
        dir_out: dict[str, Any] = {
            "kind": "checkpoint_dir",
            "path": str(p),
            "verification": report,
            "manifest": manifest,
        }
        for key in ("codec_token", "row_scale_mode", "lut_rms"):
            if report.get(key) is not None:
                dir_out[key] = report[key]
        return dir_out
    if p.is_file() and p.suffix == ".safetensors":
        tensors, meta = load_safetensors(p)
        lut_sha: str | None = None
        lut_plane2_sha: str | None = None
        lut_rms_out: float | None = None
        is_v4_int8 = (
            meta.get("codec_contract") == CODEC_CONTRACT_V4_INT8
            or meta.get("codec_token") == V4_INT8_CODEC_TOKEN
        )
        is_v4 = (not is_v4_int8) and (meta.get("codec_contract") == CODEC_CONTRACT_V4)
        if is_v4_int8:
            if meta.get("codec_contract") != CODEC_CONTRACT_V4_INT8:
                raise ValueError(
                    f"HYB-INT8 safetensors codec_contract mismatch: "
                    f"expected {CODEC_CONTRACT_V4_INT8!r}, got {meta.get('codec_contract')!r}"
                )
            if meta.get("codec_token") != V4_INT8_CODEC_TOKEN:
                raise ValueError(
                    f"HYB-INT8 safetensors codec_token mismatch: "
                    f"expected {V4_INT8_CODEC_TOKEN!r}, got {meta.get('codec_token')!r}"
                )
            if meta.get("row_scale_mode") != V4_INT8_ROW_SCALE_MODE:
                raise ValueError(
                    f"HYB-INT8 safetensors row_scale_mode mismatch: "
                    f"expected {V4_INT8_ROW_SCALE_MODE!r}, got {meta.get('row_scale_mode')!r}"
                )
            if "codebook_lut_plane2_u16" in tensors:
                raise ValueError("HYB-INT8 safetensors forbids Vernier codebook_lut_plane2_u16 tensor")
            raw_mode = meta.get("sign_xor_mode")
            if raw_mode is not None:
                mode = validate_v4_sign_xor_mode(raw_mode)
            elif "codebook_lut_u16" in tensors:
                raw_lut = tensors["codebook_lut_u16"]
                mode = (
                    V4_SIGN_XOR_HASH_MSB_D2
                    if raw_lut.ndim == 1 and int(raw_lut.shape[0]) == 4096
                    else V4_SIGN_XOR_PAIR_MSB_SWAP
                )
            else:
                raise ValueError("HYB-INT8 safetensors missing sign_xor_mode metadata")

            parsed_meta_rms: float | None = None
            if "lut_rms" in meta:
                try:
                    parsed_meta_rms = float(meta["lut_rms"])
                except ValueError as exc:
                    raise ValueError(
                        f"HYB-INT8 safetensors lut_rms is not a valid float: {meta['lut_rms']!r}"
                    ) from exc
                if not math.isfinite(parsed_meta_rms) or parsed_meta_rms <= 0.0:
                    raise ValueError(
                        f"HYB-INT8 safetensors lut_rms must be positive and finite, got {meta['lut_rms']!r}"
                    )

            if "codebook_lut_u16" in tensors:
                exp_sha = meta.get("lut_sha256")
                if exp_sha is not None and not _is_hex_sha256(exp_sha):
                    raise ValueError(f"HYB-INT8 safetensors lut_sha256 is invalid: {exp_sha!r}")
                lut = validate_v4_int8_lut(
                    tensors["codebook_lut_u16"],
                    mode,
                    expected_sha256=exp_sha,
                )
                lut_sha = hashlib.sha256(lut.astype("<u2", copy=False).tobytes()).hexdigest()
                if lut_sha not in CANONICAL_V4_INT8_LUT_SHA256S_BY_MODE[mode]:
                    raise ValueError(
                        f"HYB-INT8 safetensors codebook_lut_u16 SHA256 {lut_sha} "
                        f"is not canonical for mode={mode!r}"
                    )
                computed_rms = v4_int8_lut_rms(lut)
                if parsed_meta_rms is None:
                    raise ValueError("HYB-INT8 safetensors with codebook_lut_u16 missing lut_rms metadata")
                if abs(parsed_meta_rms - computed_rms) > 1e-7:
                    raise ValueError(
                        f"HYB-INT8 safetensors lut_rms mismatch: {parsed_meta_rms:.10f} != {computed_rms:.10f}"
                    )
                lut_rms_out = computed_rms
            elif parsed_meta_rms is not None:
                lut_rms_out = parsed_meta_rms
        elif is_v4:
            mode = meta.get("sign_xor_mode")
            if "codebook_lut_u16" in tensors:
                if mode is None:
                    raw_lut = tensors["codebook_lut_u16"]
                    mode = (
                        V4_SIGN_XOR_HASH_MSB_D2
                        if raw_lut.ndim == 1 and int(raw_lut.shape[0]) == 4096
                        else V4_SIGN_XOR_PAIR_MSB_SWAP
                    )
                lut = validate_v4_lut_u16(tensors["codebook_lut_u16"], mode)
                lut_sha = hashlib.sha256(lut.astype("<u2", copy=False).tobytes()).hexdigest()
            if "codebook_lut_plane2_u16" in tensors:
                lut2 = validate_v4_lut_u16(
                    tensors["codebook_lut_plane2_u16"], V4_SIGN_XOR_PAIR_MSB_SWAP
                )
                lut_plane2_sha = hashlib.sha256(lut2.astype("<u2", copy=False).tobytes()).hexdigest()
        elif "codebook_lut_u16" in tensors:
            lut = validate_codebook_lut_u16(tensors["codebook_lut_u16"])
            lut_sha = hashlib.sha256(lut.astype("<u2", copy=False).tobytes()).hexdigest()
        out: dict[str, Any] = {
            "kind": "safetensors",
            "path": str(p),
            "size_bytes": int(p.stat().st_size),
            "metadata": meta,
            "lut_sha256": lut_sha,
            "tensors": {
                k: {"dtype": str(v.dtype), "shape": list(v.shape), "nbytes": int(v.nbytes)}
                for k, v in sorted(tensors.items())
            },
        }
        if meta.get("sign_xor_mode") is not None:
            out["sign_xor_mode"] = meta["sign_xor_mode"]
        if is_v4_int8:
            out["codec_token"] = meta["codec_token"]
            out["row_scale_mode"] = meta["row_scale_mode"]
            if lut_rms_out is not None:
                out["lut_rms"] = lut_rms_out
        if lut_plane2_sha is not None:
            out["lut_plane2_sha256"] = lut_plane2_sha
        return out
    raise FileNotFoundError(f"Path is neither a checkpoint directory nor a .safetensors file: {p}")


# ---------------------------------------------------------------------------
# 3. Apple Silicon Hardware-Tier Planning Presets (SINTER_PRESETS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SinterBudgetPreset:
    """Hardware-tier memory & bit-rate planning preset for Apple Silicon Sinter deployments."""

    name: str
    hardware_tier: str
    usable_memory_gib: float
    target_bpw: float
    sinter_params_b: float
    non_sinter_gib: float
    rate_menu: tuple[str, ...]
    dual_plane: bool
    source_precision: str
    notes: str


SINTER_PRESETS: Final[dict[str, SinterBudgetPreset]] = {
    "hy41-1x96gb-quality": SinterBudgetPreset(
        name="hy41-1x96gb-quality",
        hardware_tier="1x Mac Studio M5 Ultra 96 GB (headless)",
        usable_memory_gib=87.0,
        target_bpw=3.80,
        sinter_params_b=148.58,
        non_sinter_gib=7.1,
        rate_menu=("R300", "R350", "R400"),
        dual_plane=False,
        source_precision="BF16 -> Sinter",
        notes="3.80 bpw single-plane Sinter (148.58B LatentMoE + 7.1 GiB Spine A; beats INT4 quality & saves ~5.4 GiB + SSD Engram)",
    ),
    "hy41-2x96gb-flagship": SinterBudgetPreset(
        name="hy41-2x96gb-flagship",
        hardware_tier="2x Mac Studio M5 Ultra 96 GB (TB5 RDMA)",
        usable_memory_gib=174.0,
        target_bpw=6.00,
        sinter_params_b=148.58,
        non_sinter_gib=15.3,
        rate_menu=("R500_D2", "R550_D2", "R600_D2", "A1D32_600"),
        dual_plane=True,
        source_precision="BF16 -> Sinter dual-plane",
        notes="6.00 bpw dual-plane near-lossless flagship tier + 100% BF16 Spine C (beats 8.25b MXFP8 on 2x96 GB)",
    ),
    "glm53-1x96gb": SinterBudgetPreset(
        name="glm53-1x96gb",
        hardware_tier="1x Mac Studio M5 Ultra 96 GB (headless)",
        usable_memory_gib=87.0,
        target_bpw=1.95,
        sinter_params_b=300.0,
        non_sinter_gib=7.5,
        rate_menu=("R150", "R200", "R250", "R300"),
        dual_plane=False,
        source_precision="BF16/FP8 -> Sinter mixed-rate MoE",
        notes="1.95 bpw mixed-rate MoE fitting 1x96 GB headless (87 GiB usable)",
    ),
    "ds41-2x96gb": SinterBudgetPreset(
        name="ds41-2x96gb",
        hardware_tier="2x Mac Studio M5 Ultra 96 GB (TB5 RDMA) + NVMe SSD",
        usable_memory_gib=174.0,
        target_bpw=2.30,
        sinter_params_b=520.0,
        non_sinter_gib=14.0,
        rate_menu=("R150", "R200", "R250", "R300", "R350"),
        dual_plane=False,
        source_precision="BF16/FP8 -> Sinter + SSD Engram",
        notes="2.30 bpw mixed-rate MoE + SSD-backed Engram tables on 2x96 GB (174 GiB usable)",
    ),
    "ds41-1x256gb": SinterBudgetPreset(
        name="ds41-1x256gb",
        hardware_tier="1x Mac Studio M5 Ultra 256 GB + NVMe SSD",
        usable_memory_gib=240.0,
        target_bpw=2.55,
        sinter_params_b=520.0,
        non_sinter_gib=15.0,
        rate_menu=("R200", "R250", "R300", "R350", "R400"),
        dual_plane=False,
        source_precision="BF16/FP8 -> Sinter + SSD Engram",
        notes="2.55 bpw mixed-rate MoE + SSD-backed Engram on single-node 256 GB (240 GiB usable)",
    ),
    "nemochonk422-2x96gb": SinterBudgetPreset(
        name="nemochonk422-2x96gb",
        hardware_tier="2x Mac Studio M5 Ultra 96 GB (TB5 RDMA)",
        usable_memory_gib=174.0,
        target_bpw=2.65,
        sinter_params_b=400.0,
        non_sinter_gib=16.0,
        rate_menu=("R200", "R250", "R300", "R350", "R400"),
        dual_plane=False,
        source_precision="BF16 -> Sinter + INT8 GDP / BF12 head",
        notes="2.65 bpw Sinter MoE + INT8 GDP / BF12 LM head on 2x96 GB (174 GiB usable)",
    ),
    "muse-glimmer-400bpw": SinterBudgetPreset(
        name="muse-glimmer-400bpw",
        hardware_tier="1x Mac Studio M5 Ultra 96 GB (headless)",
        usable_memory_gib=87.0,
        target_bpw=4.00,
        sinter_params_b=25.16,
        non_sinter_gib=8.6,
        rate_menu=("R400",),
        dual_plane=False,
        source_precision="BF16 -> BVT v4 HYB-E4M3 P1_8K_D2",
        notes="4.00 bpw single-plane HYB-E4M3 P1_8K_D2 (25.16B linear + 8.6 GiB BF16 ViT/embed/lm_head = ~20.4 GiB total VLM; beats Meta QAD NVFP4 4.50 by -32.6% KL with 0 QAD)",
    ),
}


def plan_mac_budget(
    preset: str | SinterBudgetPreset,
    *,
    override_bpw: float | None = None,
    override_sinter_params_b: float | None = None,
    override_non_sinter_gib: float | None = None,
    kv_reserve_gib: float = 8.0,
) -> dict[str, Any]:
    """Compute a resident unified-memory budget plan for a named Apple Silicon Sinter preset."""
    if isinstance(preset, str):
        key = preset.strip().lower()
        if key not in SINTER_PRESETS:
            raise ValueError(
                f"Unknown Sinter preset {preset!r}; available: {sorted(SINTER_PRESETS)}"
            )
        p = SINTER_PRESETS[key]
    else:
        p = preset

    bpw = float(p.target_bpw if override_bpw is None else override_bpw)
    params_b = float(p.sinter_params_b if override_sinter_params_b is None else override_sinter_params_b)
    non_sinter_gib = float(
        p.non_sinter_gib if override_non_sinter_gib is None else override_non_sinter_gib
    )
    if bpw <= 0.0 or params_b <= 0.0:
        raise ValueError("bpw and sinter_params_b must be positive")

    sinter_bytes = params_b * 1e9 * (bpw / 8.0)
    sinter_gib = sinter_bytes / float(1024**3)
    # Include FP16 row scales + expert offset/rate metadata (~0.8% overhead)
    meta_gib = sinter_gib * 0.008
    total_weights_gib = sinter_gib + meta_gib + non_sinter_gib
    headroom_gib = p.usable_memory_gib - total_weights_gib
    fits = headroom_gib >= float(kv_reserve_gib)

    return {
        "preset": p.name,
        "hardware_tier": p.hardware_tier,
        "usable_memory_gib": round(p.usable_memory_gib, 2),
        "target_bpw": round(bpw, 3),
        "dual_plane": p.dual_plane,
        "source_precision": p.source_precision,
        "rate_menu": list(p.rate_menu),
        "sinter_params_b": round(params_b, 2),
        "sinter_payload_gib": round(sinter_gib, 2),
        "sinter_meta_gib": round(meta_gib, 2),
        "non_sinter_gib": round(non_sinter_gib, 2),
        "total_resident_gib": round(total_weights_gib, 2),
        "kv_headroom_gib": round(headroom_gib, 2),
        "kv_reserve_gib": round(float(kv_reserve_gib), 2),
        "fits_in_budget": bool(fits),
        "notes": p.notes,
    }


__all__ = [
    "CODEC_CONTRACT",
    "CODEC_CONTRACT_V4",
    "CODEC_CONTRACT_V4_INT8",
    "MAX_SAFETENSORS_HEADER_BYTES",
    "SCHEMA_BVT_V4_STANDALONE",
    "SCHEMA_DENSE_DUAL2_STANDALONE",
    "SCHEMA_HF_STANDALONE",
    "SINTER_PRESETS",
    "SUPPORTED_CHECKPOINT_SCHEMAS",
    "SinterBudgetPreset",
    "inspect_sinter_path",
    "load_safetensors",
    "plan_mac_budget",
    "save_safetensors",
    "save_sinter_checkpoint",
    "save_sinter_v4_checkpoint",
    "verify_sinter_checkpoint",
    "verify_sinter_v4_checkpoint",
]
