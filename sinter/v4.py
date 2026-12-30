"""Frozen BVT v4 (``bvt_v4_n32k64`` / ``HYB-E4M3`` ``D=64`` ``4x32`` rings + coupled Vernier).

Pure-NumPy + stdlib implementation matching the frozen BVT v4 wire ABI specification:
- Superblock layout: ``tile_layout = "hyb_n32k64"`` (`[N_pad/32, K_pad/32, 8, 2*k_step]` uint32)
- Hash constants: ``HYB_HMUL = 0x61C86A4D``, ``HYB_HADD = 0x85EBCA6B``
- Explicit ``sign_xor_mode``: ``"hash_msb_d2"`` (8 KiB, PRMT=0) or ``"pair_msb_swap"`` (4 KiB D4);
  legacy ``"pair_msb"`` is rejected fail-closed.
- Canonical resonance-free ``MUL_0xCB622CEC`` E4M3 LUTs (``P1_8K_D2``, ``P1_4K_D4``, ``P2_4K_D4``)
  with fail-closed SHA-256 verification.
- Vectorized ``O(S)`` circular ``D=64`` WAVA encoder (zero-copy broadcast when ``s_bits >= k_step``)
  with parallel all-``S`` closure verification + Top-``K`` anchored exact cycle fallback (100% closure).
- Block-32 correlated-Hessian LDLQ encoder for single-plane and coupled per-block ``UE8M0`` Vernier.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from sinter.codec import _E4M3_DECODE_TABLE_F32, fwht128_np

# ---------------------------------------------------------------------------
# 1. Frozen BVT v4 ABI Constants, Rate Schedule & Canonical LUT Digests
# ---------------------------------------------------------------------------

V4_ABI_VERSION: Final[str] = "bvt_v4_n32k64"
V4_TILE_LAYOUT: Final[str] = "hyb_n32k64"
V4_E4M3_CODEC_TOKEN: Final[str] = "HYB-E4M3"
V4_INT8_CODEC_TOKEN: Final[str] = "HYB-INT8"
V4_INT8_CODEC_CONTRACT: Final[str] = "bvt_pair_int8_v1"
V4_INT8_ROW_SCALE_MODE: Final[str] = "unit_rms_fp16"
V4_INT8_SIGMA_MAX: Final[float] = 3.8
V4_INT8_VALID_LUT_SIZES: Final[frozenset[int]] = frozenset({1024, 2048, 4096})

HYB_HMUL: Final[int] = 0x61C86A4D
HYB_HADD: Final[int] = 0x85EBCA6B
V4_LUT_PERM_MUL: Final[int] = 0xCB622CEC  # 0x9E3779B9 ^ 0x55555555 (resonance-free)
V4_RESONANT_PERM_MUL: Final[int] = 0x9E3779B1  # Known buggy resonant golden multiplier

V4_SIGN_XOR_HASH_MSB_D2: Final[str] = "hash_msb_d2"
V4_SIGN_XOR_PAIR_MSB_SWAP: Final[str] = "pair_msb_swap"
V4_VALID_SIGN_XOR_MODES: Final[frozenset[str]] = frozenset(
    {V4_SIGN_XOR_HASH_MSB_D2, V4_SIGN_XOR_PAIR_MSB_SWAP}
)

V4_RATE_IDS: Final[tuple[int, ...]] = (0, 1, 3, 5, 6, 7)
V4_RESERVED_RATE_IDS: Final[frozenset[int]] = frozenset({2, 4})
V4_RATE_K_STEPS: Final[tuple[int, ...]] = (3, 4, 5, 6, 7, 8)
V4_S_BITS_FAST: Final[tuple[int, ...]] = (11, 11, 10, 10, 9, 8)
V4_S_BITS_FLAGSHIP: Final[tuple[int, ...]] = (11, 11, 11, 10, 9, 8)

CANONICAL_V4_P1_8K_D2_SHA256: Final[str] = (
    "40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49"
)
CANONICAL_V4_P1_4K_D4_SHA256: Final[str] = (
    "89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62"
)
CANONICAL_V4_P2_4K_D4_SHA256: Final[str] = (
    "2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4"
)

CANONICAL_V4_INT8_8K_D2_POC_SHA256: Final[str] = (
    "ec42bc5c6c6898350a8e83744d0d9cb9bb51ca7fd7b904ea600035bdc7c9ba4a"
)
CANONICAL_V4_INT8_8K_D2_SHA256: Final[str] = (
    "a34cf997d569b32ca3ebe7ab69b4033eb8944c8fc383949f8c49e9938352bc68"
)
CANONICAL_V4_INT8_4K_D4_SHA256: Final[str] = (
    "e24f4af1fb1b4037b21b320d2adca57383646806b24d935e41e9ecffd5e72fe5"
)
CANONICAL_V4_INT8_2K_D4_SHA256: Final[str] = (
    "1d04bd3a1e3c347530c909e6c78a778104806376d05625b7da2552ed7c0af0fd"
)

CANONICAL_V4_INT8_LUT_SHA256S_BY_MODE: Final[dict[str, frozenset[str]]] = {
    V4_SIGN_XOR_HASH_MSB_D2: frozenset(
        {CANONICAL_V4_INT8_8K_D2_POC_SHA256, CANONICAL_V4_INT8_8K_D2_SHA256}
    ),
    V4_SIGN_XOR_PAIR_MSB_SWAP: frozenset(
        {CANONICAL_V4_INT8_4K_D4_SHA256, CANONICAL_V4_INT8_2K_D4_SHA256}
    ),
}

V4_P1_SIGMA: Final[float] = 16.0
V4_P2_SIGMA: Final[float] = 17.120454
V4_RING_D: Final[int] = 64

_V4_FP16_MAX: Final[np.float32] = np.float32(np.finfo(np.float16).max)
_V4_FP16_MIN: Final[np.float32] = np.float32(1e-6)


def _validate_v4_s_bits_for_rate(sp: V4RateSpec, s_bits: int) -> int:
    if isinstance(s_bits, bool):
        raise ValueError(f"s_bits must be an integer, got bool {s_bits!r}")
    sb = int(s_bits)
    if sb < 1 or (sb + sp.k_step) > 18:
        raise ValueError(
            f"Invalid s_bits={sb} for {sp.name} (k_step={sp.k_step}): "
            f"require s_bits >= 1 and L = s_bits + k_step <= 18 (got L={sb + sp.k_step})"
        )
    return sb


@dataclass(frozen=True, slots=True)
class V4RateSpec:
    """Frozen BVT v4 (``bvt_v4_n32k64``) single-plane rate specification."""

    rate_id: int
    name: str
    bpw: float
    k_step: int
    s_bits_fast: int
    s_bits_flagship: int

    @property
    def ring_words(self) -> int:
        """Number of ``uint32`` words per ``D=64`` circular ring (``2 * k_step``)."""
        return 2 * self.k_step

    @property
    def sb_bytes(self) -> int:
        """Exact ``128 B``-aligned ``(N=32, K=64)`` superblock size (``128 * k_step``)."""
        return 128 * self.k_step

    @property
    def L_fast(self) -> int:
        return self.s_bits_fast + self.k_step

    @property
    def L_flagship(self) -> int:
        return self.s_bits_flagship + self.k_step


V4_RATE_SPECS: Final[dict[int, V4RateSpec]] = {
    0: V4RateSpec(0, "R150", 1.50, 3, 11, 11),
    1: V4RateSpec(1, "R200", 2.00, 4, 11, 11),
    3: V4RateSpec(3, "R250", 2.50, 5, 10, 11),
    5: V4RateSpec(5, "R300", 3.00, 6, 10, 10),
    6: V4RateSpec(6, "R350", 3.50, 7, 9, 9),
    7: V4RateSpec(7, "R400", 4.00, 8, 8, 8),
}

V4_RATE_NAME_TO_ID: Final[dict[str, int]] = {
    **{sp.name: sp.rate_id for sp in V4_RATE_SPECS.values()},
    **{f"SINTER_{sp.name}": sp.rate_id for sp in V4_RATE_SPECS.values()},
    **{f"V4_{sp.name}": sp.rate_id for sp in V4_RATE_SPECS.values()},
}


def resolve_v4_rate_id(rate: int | str) -> int:
    """Resolve a BVT v4 rate ID or name (``R150..R400``); rejects reserved ``2`` and ``4`` fail-closed."""
    if isinstance(rate, bool):
        raise ValueError(f"BVT v4 rate must be an int or str, got bool {rate!r}")
    if isinstance(rate, (int, np.integer)):
        rid = int(rate)
        if rid in V4_RESERVED_RATE_IDS:
            raise ValueError(f"BVT v4 rate_id={rid} is reserved and rejected fail-closed")
        if rid not in V4_RATE_SPECS:
            raise ValueError(f"Unsupported BVT v4 rate_id={rid}; valid={V4_RATE_IDS}")
        return rid
    key = str(rate).strip().upper()
    if key.isdigit():
        return resolve_v4_rate_id(int(key))
    if key not in V4_RATE_NAME_TO_ID:
        raise ValueError(
            f"Unsupported BVT v4 rate name {rate!r}; valid={sorted(V4_RATE_SPECS[r].name for r in V4_RATE_IDS)}"
        )
    return V4_RATE_NAME_TO_ID[key]


def v4_rate_spec(rate: int | str) -> V4RateSpec:
    """Return the validated :class:`V4RateSpec` for ``rate``."""
    return V4_RATE_SPECS[resolve_v4_rate_id(rate)]


def v4_default_s_bits(rate: int | str, *, flagship: bool = False) -> int:
    """Return the locked Fast or Flagship default ``s_bits`` for ``rate``."""
    sp = v4_rate_spec(rate)
    return sp.s_bits_flagship if flagship else sp.s_bits_fast


def validate_v4_sign_xor_mode(sign_xor_mode: str) -> str:
    """Fail-closed validation of ``sign_xor_mode``; explicitly rejects legacy ``'pair_msb'``."""
    if not isinstance(sign_xor_mode, str):
        raise ValueError(f"sign_xor_mode must be a string, got {type(sign_xor_mode).__name__}")
    mode = sign_xor_mode.strip()
    if mode == "pair_msb":
        raise ValueError(
            "Legacy sign_xor_mode='pair_msb' is forbidden on BVT v4 hyb_n32k64; "
            "use explicit 'hash_msb_d2' (8 KiB) or 'pair_msb_swap' (4 KiB D4)."
        )
    if mode not in V4_VALID_SIGN_XOR_MODES:
        raise ValueError(
            f"Unsupported BVT v4 sign_xor_mode={sign_xor_mode!r}; "
            f"expected one of {sorted(V4_VALID_SIGN_XOR_MODES)}"
        )
    return mode


# ---------------------------------------------------------------------------
# 2. Canonical Resonance-Free MUL_0xCB622CEC E4M3 LUTs & Apple10 Expanders
# ---------------------------------------------------------------------------


def _all_nonneg_finite_e4m3() -> tuple[np.ndarray, np.ndarray]:
    vals = np.empty(127, dtype=np.float64)
    codes = np.arange(127, dtype=np.uint8)
    for c in range(127):
        exp = (c >> 3) & 0xF
        man = c & 0x7
        vals[c] = (man / 8.0) * (2.0**-6) if exp == 0 else (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return vals, codes


_E4M3_POS_F64, _E4M3_POS_U8 = _all_nonneg_finite_e4m3()


def _snap_nonneg_to_e4m3_u8(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, 0.0, _E4M3_POS_F64[-1])
    idx = np.clip(np.searchsorted(_E4M3_POS_F64, x_clip), 0, 126)
    prev = np.maximum(idx - 1, 0)
    use_prev = np.abs(x_clip - _E4M3_POS_F64[prev]) <= np.abs(_E4M3_POS_F64[idx] - x_clip)
    return np.where(use_prev, prev, idx).astype(np.uint8)


def _lut_sha256(lut_u16: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(lut_u16, dtype="<u2").tobytes()).hexdigest()


def build_v4_hyb_lut(
    lut_bits: int,
    *,
    is_d4: bool,
    sigma: float = V4_P1_SIGMA,
    perm_mul: int = V4_LUT_PERM_MUL,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a deterministic 2D Plastic-constant (R2) OCP-E4M3 LUT with ``perm_mul`` shuffle."""
    n_lut = 1 << int(lut_bits)
    g = 1.32471795724474602596
    a1 = 1.0 / g
    a2 = 1.0 / (g * g)
    k = np.arange(1, n_lut + 1, dtype=np.float64)
    u_r = np.clip((0.5 + k * a1) % 1.0, 0.5 / n_lut, 1.0 - 0.5 / n_lut)
    u_t = (0.5 + k * a2) % 1.0
    r = float(sigma) * np.sqrt(-2.0 * np.log(1.0 - u_r))
    theta = ((math.pi / 4.0) if is_d4 else (math.pi / 2.0)) * u_t

    w0 = r * np.sin(theta)
    w1 = r * np.cos(theta)
    if is_d4:
        w0, w1 = np.minimum(w0, w1), np.maximum(w0, w1)

    c0 = _snap_nonneg_to_e4m3_u8(w0)
    c1 = _snap_nonneg_to_e4m3_u8(w1)
    if is_d4:
        c0, c1 = np.minimum(c0, c1), np.maximum(c0, c1)

    idx = np.arange(n_lut, dtype=np.uint64)
    perm = np.argsort((idx * np.uint64(int(perm_mul) & 0xFFFFFFFF)) & np.uint64(0xFFFFFFFF))
    p0 = c0[perm]
    p1 = c1[perm]

    lut_u16 = np.ascontiguousarray(
        (p0.astype(np.uint16) | (p1.astype(np.uint16) << np.uint16(8))), dtype=np.uint16
    )
    lut_f32 = np.ascontiguousarray(
        np.stack((_E4M3_POS_F64[p0], _E4M3_POS_F64[p1]), axis=-1), dtype=np.float32
    )
    rms = float(np.sqrt(np.mean(lut_f32.astype(np.float64) ** 2)))
    return lut_u16, lut_f32, rms


# Precompute known buggy resonant 0x9E3779B1 LUT digests so validate_v4_lut_u16 rejects them fail-closed
_RESONANT_LUT_SHA256S: Final[frozenset[str]] = frozenset(
    {
        _lut_sha256(build_v4_hyb_lut(12, is_d4=False, sigma=V4_P1_SIGMA, perm_mul=V4_RESONANT_PERM_MUL)[0]),
        _lut_sha256(build_v4_hyb_lut(11, is_d4=True, sigma=V4_P1_SIGMA, perm_mul=V4_RESONANT_PERM_MUL)[0]),
        _lut_sha256(build_v4_hyb_lut(11, is_d4=True, sigma=V4_P2_SIGMA, perm_mul=V4_RESONANT_PERM_MUL)[0]),
    }
)


def validate_v4_lut_u16(
    lut_u16: np.ndarray,
    mode: str,
    *,
    expected_sha256: str | None = None,
) -> np.ndarray:
    """Fail-closed validation for a BVT v4 ``HYB-E4M3`` LUT.

    Checks:
    1. Explicit ``sign_xor_mode`` in ``{"hash_msb_d2", "pair_msb_swap"}`` (rejects legacy ``"pair_msb"``).
    2. 1D ``uint16`` of exact length (4096 for ``hash_msb_d2``, 2048 for ``pair_msb_swap``).
    3. Zero OCP FP8 E4M3 NaN/Inf bytes (``0x7F`` / ``0xFF``).
    4. Every entry byte strictly non-negative (``< 0x80``) because signs come from ``h[30..31]``.
    5. Rejects known golden-ratio resonant ``0x9E3779B1`` LUTs fail-closed.
    6. Exact SHA-256 match when ``expected_sha256`` is supplied.
    """
    m = validate_v4_sign_xor_mode(mode)
    expected_len = 4096 if m == V4_SIGN_XOR_HASH_MSB_D2 else 2048

    arr = np.ascontiguousarray(lut_u16)
    if arr.dtype != np.uint16 or arr.ndim != 1 or int(arr.shape[0]) != expected_len:
        raise ValueError(
            f"BVT v4 LUT for mode={m!r} must be 1D uint16[{expected_len}]; "
            f"got dtype={arr.dtype}, shape={arr.shape}"
        )
    lo = arr & np.uint16(0xFF)
    hi = (arr >> np.uint16(8)) & np.uint16(0xFF)
    if bool(
        ((lo & np.uint16(0x7F)) == np.uint16(0x7F)).any()
        or ((hi & np.uint16(0x7F)) == np.uint16(0x7F)).any()
    ):
        raise ValueError("BVT v4 LUT contains forbidden OCP FP8 E4M3 NaN/Inf byte (0x7F or 0xFF)")
    if bool((lo >= np.uint16(0x80)).any() or (hi >= np.uint16(0x80)).any()):
        raise ValueError(
            "BVT v4 LUT must store strictly non-negative E4M3 bytes (< 0x80); "
            "signs are applied via h[30..31] XOR"
        )
    actual_sha = _lut_sha256(arr)
    if actual_sha in _RESONANT_LUT_SHA256S:
        raise ValueError(
            f"BVT v4 LUT matches forbidden golden-ratio resonant 0x9E3779B1 table (sha256={actual_sha}); "
            "use canonical MUL_0xCB622CEC LUTs"
        )
    if expected_sha256 is not None:
        exp = str(expected_sha256).strip().lower()
        if actual_sha != exp:
            raise ValueError(f"BVT v4 LUT SHA-256 mismatch: {actual_sha} != {exp}")
    return arr


def _validate_nonneg_v4_lut_any_size(lut_u16: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(lut_u16)
    if arr.dtype != np.uint16 or arr.ndim != 1 or int(arr.shape[0]) not in (2048, 4096):
        raise ValueError(
            f"Expected 1D uint16 BVT v4 LUT of length 2048 or 4096, got dtype={arr.dtype}, shape={arr.shape}"
        )
    mode = V4_SIGN_XOR_HASH_MSB_D2 if int(arr.shape[0]) == 4096 else V4_SIGN_XOR_PAIR_MSB_SWAP
    return validate_v4_lut_u16(arr, mode)


def decode_v4_lut_u16_to_f32(lut_u16: np.ndarray) -> np.ndarray:
    """Validate and decode a non-negative BVT v4 ``uint16[N_lut]`` LUT to ``float32[N_lut, 2]``."""
    arr = _validate_nonneg_v4_lut_any_size(lut_u16)
    lo = (arr & np.uint16(0xFF)).astype(np.uint8)
    hi = ((arr >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
    out = np.empty((arr.shape[0], 2), dtype=np.float32)
    out[:, 0] = _E4M3_DECODE_TABLE_F32[lo]
    out[:, 1] = _E4M3_DECODE_TABLE_F32[hi]
    return out


def expand_v4_lut_to_half2(lut_u16: np.ndarray) -> np.ndarray:
    """Expand a validated BVT v4 ``uint16`` LUT to lossless non-negative Apple10 ``float16[N_lut, 2]``.

    Every finite OCP E4M3 value is exactly representable in FP16 (``0.0`` max diff vs FP32).
    """
    return np.ascontiguousarray(decode_v4_lut_u16_to_f32(lut_u16).astype(np.float16))


def quantize_v4_lut_to_int8(lut_u16: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize a validated non-negative BVT v4 LUT to unsigned magnitude ``int8[N_lut, 2]`` in ``[0..127]``.

    Because all stored magnitudes lie in ``[0..127]``, runtime sign negation from ``h[30..31]``
    maps cleanly into ``[-127..+127]`` with zero ``-128`` overflow. Selects the MSE-optimal
    scale over dyadic and linear candidates (achieving ``~46.8 dB`` SQNR on ``P1_8K_D2`` / ``P1_4K_D4``
    with exact dyadic ``lut_scale = 0.5``).
    """
    vals = decode_v4_lut_u16_to_f32(lut_u16).astype(np.float64)
    max_val = float(np.max(vals))
    if max_val <= 0.0:
        return np.zeros(vals.shape, dtype=np.int8), 1.0

    # Candidate scales: exact max/127 plus nearby dyadic & refined fractions around max/127
    base_s = max_val / 127.0
    p2 = 2.0 ** math.floor(math.log2(max(base_s, 1e-12)))
    cands = [base_s]
    for mult in (0.5, 0.75, 1.0, 1.125, 1.25, 1.5, 2.0):
        cands.append(p2 * mult)
    for frac in np.linspace(0.80, 1.0, 41):
        cands.append(base_s * float(frac))

    best_err = float("inf")
    best_s = base_s
    best_q = np.clip(np.rint(vals / base_s), 0.0, 127.0).astype(np.int8)
    for s in cands:
        if s <= 0.0:
            continue
        q = np.clip(np.rint(vals / s), 0.0, 127.0).astype(np.int8)
        err = float(np.mean((vals - q.astype(np.float64) * s) ** 2))
        if err < best_err:
            best_err = err
            best_s = float(s)
            best_q = q
    return np.ascontiguousarray(best_q, dtype=np.int8), best_s


# Build & fail-closed verify all 3 canonical MUL_0xCB622CEC universal LUTs at import time
V4_P1_8K_D2_U16, V4_P1_8K_D2_F32, V4_P1_8K_D2_RMS = build_v4_hyb_lut(
    12, is_d4=False, sigma=V4_P1_SIGMA, perm_mul=V4_LUT_PERM_MUL
)
V4_P1_8K_D2_U16 = validate_v4_lut_u16(
    V4_P1_8K_D2_U16, V4_SIGN_XOR_HASH_MSB_D2, expected_sha256=CANONICAL_V4_P1_8K_D2_SHA256
)
V4_P1_8K_D2_SHA256: Final[str] = CANONICAL_V4_P1_8K_D2_SHA256

V4_P1_4K_D4_U16, V4_P1_4K_D4_F32, V4_P1_4K_D4_RMS = build_v4_hyb_lut(
    11, is_d4=True, sigma=V4_P1_SIGMA, perm_mul=V4_LUT_PERM_MUL
)
V4_P1_4K_D4_U16 = validate_v4_lut_u16(
    V4_P1_4K_D4_U16, V4_SIGN_XOR_PAIR_MSB_SWAP, expected_sha256=CANONICAL_V4_P1_4K_D4_SHA256
)
V4_P1_4K_D4_SHA256: Final[str] = CANONICAL_V4_P1_4K_D4_SHA256

V4_P2_4K_D4_U16, V4_P2_4K_D4_F32, V4_P2_4K_D4_RMS = build_v4_hyb_lut(
    11, is_d4=True, sigma=V4_P2_SIGMA, perm_mul=V4_LUT_PERM_MUL
)
V4_P2_4K_D4_U16 = validate_v4_lut_u16(
    V4_P2_4K_D4_U16, V4_SIGN_XOR_PAIR_MSB_SWAP, expected_sha256=CANONICAL_V4_P2_4K_D4_SHA256
)
V4_P2_4K_D4_SHA256: Final[str] = CANONICAL_V4_P2_4K_D4_SHA256


def default_v4_lut_for_mode(sign_xor_mode: str, *, plane: int = 1) -> tuple[np.ndarray, float, str]:
    """Return ``(lut_u16, lut_rms, expected_sha256)`` for ``sign_xor_mode`` and ``plane in {1, 2}``."""
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    if plane == 1:
        if m == V4_SIGN_XOR_HASH_MSB_D2:
            return V4_P1_8K_D2_U16, V4_P1_8K_D2_RMS, CANONICAL_V4_P1_8K_D2_SHA256
        return V4_P1_4K_D4_U16, V4_P1_4K_D4_RMS, CANONICAL_V4_P1_4K_D4_SHA256
    if plane == 2:
        if m != V4_SIGN_XOR_PAIR_MSB_SWAP:
            raise ValueError("BVT v4 Vernier Plane 2 requires sign_xor_mode='pair_msb_swap'")
        return V4_P2_4K_D4_U16, V4_P2_4K_D4_RMS, CANONICAL_V4_P2_4K_D4_SHA256
    raise ValueError(f"Expected plane in {{1, 2}}, got {plane}")


# ---------------------------------------------------------------------------
# 2b. Canonical HYB-INT8 (bvt_pair_int8_v1) u7|u7 LUTs & Validation
# ---------------------------------------------------------------------------


def _build_v4_int8_poc_from_e4m3(
    lut_f32: np.ndarray,
    lut_rms: float,
    sigma_max: float = V4_INT8_SIGMA_MAX,
) -> tuple[np.ndarray, np.ndarray, float]:
    sm = float(sigma_max)
    if not math.isfinite(sm) or sm <= 0.0:
        raise ValueError(f"sigma_max must be positive and finite, got {sigma_max!r}")
    unit_f64 = lut_f32.astype(np.float64) / float(lut_rms)
    q = np.clip(np.rint(unit_f64 * (127.0 / sm)), 0.0, 127.0).astype(np.uint8)
    lut_u16 = np.ascontiguousarray(
        q[:, 0].astype(np.uint16) | (q[:, 1].astype(np.uint16) << np.uint16(8)),
        dtype=np.uint16,
    )
    lut_s8 = np.ascontiguousarray(q.astype(np.int8))
    rms = float(np.sqrt(np.mean(q.astype(np.float64) ** 2)))
    return lut_u16, lut_s8, rms


def build_v4_int8_poc_lut(
    sigma_max: float = V4_INT8_SIGMA_MAX,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build the PoC ``HYB-INT8`` 8 KiB D2 ``u7|u7`` LUT derived from ``V4_P1_8K_D2_U16``.

    Exact reproduction of upstream ``bvt5_codec.py::build_canonical_hyb_int8_8k_d2_u16(3.8)``:
    normalizes ``V4_P1_8K_D2_F32`` to unit RMS, scales by ``127.0 / sigma_max``, rounds and
    clips strictly into ``[0..127]`` (bit-7 == 0), and packs ``lo | (hi << 8)`` as ``uint16``.
    Returns ``(lut_u16[4096], lut_s8[4096, 2], rms)``.
    """
    return _build_v4_int8_poc_from_e4m3(V4_P1_8K_D2_F32, V4_P1_8K_D2_RMS, sigma_max=sigma_max)


def build_v4_int8_lut(
    lut_bits: int,
    *,
    is_d4: bool,
    sigma_max: float = V4_INT8_SIGMA_MAX,
    perm_mul: int = V4_LUT_PERM_MUL,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a direct continuous R2-polar Gaussian ``u7|u7`` INT8 LUT with ``perm_mul`` shuffle.

    Uses Plastic-constant R2 low-discrepancy polar sampling ``(r sin theta, r cos theta)`` with
    ``r = sqrt(-2 ln(1 - u_r))`` and ``theta = (pi/4 if is_d4 else pi/2) * u_t``, quantized
    directly via ``round(val * (127.0 / sigma_max))`` clipped to ``[0..127]`` (bit-7 == 0).
    Returns ``(lut_u16[2^lut_bits], lut_s8[2^lut_bits, 2], rms)``.
    """
    if isinstance(lut_bits, bool) or not isinstance(lut_bits, (int, np.integer)):
        raise ValueError(f"lut_bits must be an integer in [1..20], got {lut_bits!r}")
    lb = int(lut_bits)
    if lb < 1 or lb > 20:
        raise ValueError(f"lut_bits must be an integer in [1..20], got {lut_bits!r}")
    sm = float(sigma_max)
    if not math.isfinite(sm) or sm <= 0.0:
        raise ValueError(f"sigma_max must be positive and finite, got {sigma_max!r}")
    n_lut = 1 << lb
    g = 1.32471795724474602596
    k = np.arange(1, n_lut + 1, dtype=np.float64)
    u_r = np.clip((0.5 + k / g) % 1.0, 0.5 / n_lut, 1.0 - 0.5 / n_lut)
    u_t = (0.5 + k / (g * g)) % 1.0
    r = np.sqrt(-2.0 * np.log(1.0 - u_r))
    theta = ((math.pi / 4.0) if is_d4 else (math.pi / 2.0)) * u_t

    scale = 127.0 / sm
    c0 = np.clip(np.rint(r * np.sin(theta) * scale), 0.0, 127.0).astype(np.uint8)
    c1 = np.clip(np.rint(r * np.cos(theta) * scale), 0.0, 127.0).astype(np.uint8)
    if is_d4:
        c0, c1 = np.minimum(c0, c1), np.maximum(c0, c1)

    idx = np.arange(n_lut, dtype=np.uint64)
    perm = np.argsort((idx * np.uint64(int(perm_mul) & 0xFFFFFFFF)) & np.uint64(0xFFFFFFFF))
    p0 = c0[perm]
    p1 = c1[perm]

    lut_u16 = np.ascontiguousarray(
        p0.astype(np.uint16) | (p1.astype(np.uint16) << np.uint16(8)),
        dtype=np.uint16,
    )
    lut_s8 = np.ascontiguousarray(np.stack((p0, p1), axis=-1).astype(np.int8))
    rms = float(np.sqrt(np.mean(lut_s8.astype(np.float64) ** 2)))
    return lut_u16, lut_s8, rms


_RESONANT_E4M3_8K_F32, _RESONANT_E4M3_8K_RMS = build_v4_hyb_lut(
    12, is_d4=False, sigma=V4_P1_SIGMA, perm_mul=V4_RESONANT_PERM_MUL
)[1:]
_RESONANT_INT8_LUT_SHA256S: Final[frozenset[str]] = frozenset(
    {
        _lut_sha256(_build_v4_int8_poc_from_e4m3(_RESONANT_E4M3_8K_F32, _RESONANT_E4M3_8K_RMS)[0]),
        _lut_sha256(build_v4_int8_lut(12, is_d4=False, sigma_max=V4_INT8_SIGMA_MAX, perm_mul=V4_RESONANT_PERM_MUL)[0]),
        _lut_sha256(build_v4_int8_lut(11, is_d4=True, sigma_max=V4_INT8_SIGMA_MAX, perm_mul=V4_RESONANT_PERM_MUL)[0]),
        _lut_sha256(build_v4_int8_lut(10, is_d4=True, sigma_max=V4_INT8_SIGMA_MAX, perm_mul=V4_RESONANT_PERM_MUL)[0]),
    }
)


def validate_v4_int8_lut(
    lut_u16: np.ndarray,
    mode: str | None = None,
    *,
    expected_sha256: str | None = None,
) -> np.ndarray:
    """Fail-closed validation for a ``HYB-INT8`` (``bvt_pair_int8_v1``) ``u7|u7`` LUT.

    Checks:
    1. 1D ``uint16`` of length in ``{1024, 2048, 4096}``.
    2. When ``mode`` is supplied: validates explicit ``sign_xor_mode`` (rejecting legacy
       ``"pair_msb"``), enforces ``len == 4096`` for ``"hash_msb_d2"`` and ``len in {1024, 2048}``
       for ``"pair_msb_swap"`` (preventing bit-29 index/swap collision and unswapped-octant bugs).
    3. Strictly ``(lut_u16 & 0x8080) == 0`` (every byte in ``[0..127]``, bit-7 == 0) required for
       carry-free 0-safe 2-op SWAR ``s8`` negation.
    4. Rejects known resonant ``0x9E3779B1`` INT8 LUTs fail-closed.
    5. Exact SHA-256 match when ``expected_sha256`` is supplied.
    """
    arr = np.ascontiguousarray(lut_u16)
    if arr.dtype != np.uint16 or arr.ndim != 1 or int(arr.shape[0]) not in V4_INT8_VALID_LUT_SIZES:
        raise ValueError(
            f"HYB-INT8 LUT must be 1D uint16 of length in {sorted(V4_INT8_VALID_LUT_SIZES)}; "
            f"got dtype={arr.dtype}, shape={arr.shape}"
        )
    if mode is not None:
        m = validate_v4_sign_xor_mode(mode)
        n_lut = int(arr.shape[0])
        if m == V4_SIGN_XOR_HASH_MSB_D2 and n_lut != 4096:
            raise ValueError(
                f"HYB-INT8 LUT for mode={m!r} must have 4096 entries (8 KiB D2); got {n_lut}"
            )
        if m == V4_SIGN_XOR_PAIR_MSB_SWAP and n_lut not in (1024, 2048):
            raise ValueError(
                f"HYB-INT8 LUT for mode={m!r} must have 1024 or 2048 entries (D4); got {n_lut}"
            )
    if bool((arr & np.uint16(0x8080)).any()):
        raise ValueError(
            "HYB-INT8 LUT violates u7|u7 invariant: (lut_u16 & 0x8080) != 0 "
            "(every byte must be strictly in [0..127] with bit-7 == 0)"
        )
    actual_sha = _lut_sha256(arr)
    if actual_sha in _RESONANT_INT8_LUT_SHA256S:
        raise ValueError(
            f"HYB-INT8 LUT matches forbidden golden-ratio resonant 0x9E3779B1 table "
            f"(sha256={actual_sha}); use canonical MUL_0xCB622CEC LUTs"
        )
    if expected_sha256 is not None:
        exp = str(expected_sha256).strip().lower()
        if actual_sha != exp:
            raise ValueError(f"HYB-INT8 LUT SHA-256 mismatch: {actual_sha} != {exp}")
    return arr


def decode_v4_int8_lut_u16_to_s8(lut_u16: np.ndarray) -> np.ndarray:
    """Validate and unpack a ``HYB-INT8`` ``u7|u7`` LUT to non-negative ``int8[N_lut, 2]`` in ``[0..127]``."""
    arr = validate_v4_int8_lut(lut_u16)
    lo = (arr & np.uint16(0x7F)).astype(np.int8)
    hi = ((arr >> np.uint16(8)) & np.uint16(0x7F)).astype(np.int8)
    return np.ascontiguousarray(np.stack((lo, hi), axis=-1), dtype=np.int8)


def v4_int8_lut_rms(lut_u16: np.ndarray) -> float:
    """Return exact float64 RMS of a validated ``HYB-INT8`` ``u7|u7`` LUT."""
    vals = decode_v4_int8_lut_u16_to_s8(lut_u16).astype(np.float64)
    return float(np.sqrt(np.mean(vals * vals)))


def expand_v4_int8_lut_half2(lut_u16: np.ndarray) -> np.ndarray:
    """Expand a validated ``HYB-INT8`` ``u7|u7`` LUT to lossless non-negative ``float16[N_lut, 2]``.

    Every integer in ``[-127, 127]`` is exactly representable in IEEE-754 FP16 (``0.0`` error),
    allowing lossless M=1 FP16 decode via sign-bit XOR on the expanded magnitude pairs.
    """
    return np.ascontiguousarray(decode_v4_int8_lut_u16_to_s8(lut_u16).astype(np.float16))


# Build & fail-closed verify all 4 canonical HYB-INT8 LUTs at import time
V4_INT8_8K_D2_POC_U16, V4_INT8_8K_D2_POC_S8, V4_INT8_8K_D2_POC_RMS = build_v4_int8_poc_lut(
    V4_INT8_SIGMA_MAX
)
V4_INT8_8K_D2_POC_U16 = validate_v4_int8_lut(
    V4_INT8_8K_D2_POC_U16,
    V4_SIGN_XOR_HASH_MSB_D2,
    expected_sha256=CANONICAL_V4_INT8_8K_D2_POC_SHA256,
)
V4_INT8_8K_D2_POC_SHA256: Final[str] = CANONICAL_V4_INT8_8K_D2_POC_SHA256

V4_INT8_8K_D2_U16, V4_INT8_8K_D2_S8, V4_INT8_8K_D2_RMS = build_v4_int8_lut(
    12, is_d4=False, sigma_max=V4_INT8_SIGMA_MAX, perm_mul=V4_LUT_PERM_MUL
)
V4_INT8_8K_D2_U16 = validate_v4_int8_lut(
    V4_INT8_8K_D2_U16,
    V4_SIGN_XOR_HASH_MSB_D2,
    expected_sha256=CANONICAL_V4_INT8_8K_D2_SHA256,
)
V4_INT8_8K_D2_SHA256: Final[str] = CANONICAL_V4_INT8_8K_D2_SHA256

V4_INT8_4K_D4_U16, V4_INT8_4K_D4_S8, V4_INT8_4K_D4_RMS = build_v4_int8_lut(
    11, is_d4=True, sigma_max=V4_INT8_SIGMA_MAX, perm_mul=V4_LUT_PERM_MUL
)
V4_INT8_4K_D4_U16 = validate_v4_int8_lut(
    V4_INT8_4K_D4_U16,
    V4_SIGN_XOR_PAIR_MSB_SWAP,
    expected_sha256=CANONICAL_V4_INT8_4K_D4_SHA256,
)
V4_INT8_4K_D4_SHA256: Final[str] = CANONICAL_V4_INT8_4K_D4_SHA256

V4_INT8_2K_D4_U16, V4_INT8_2K_D4_S8, V4_INT8_2K_D4_RMS = build_v4_int8_lut(
    10, is_d4=True, sigma_max=V4_INT8_SIGMA_MAX, perm_mul=V4_LUT_PERM_MUL
)
V4_INT8_2K_D4_U16 = validate_v4_int8_lut(
    V4_INT8_2K_D4_U16,
    V4_SIGN_XOR_PAIR_MSB_SWAP,
    expected_sha256=CANONICAL_V4_INT8_2K_D4_SHA256,
)
V4_INT8_2K_D4_SHA256: Final[str] = CANONICAL_V4_INT8_2K_D4_SHA256


def default_v4_int8_lut_for_mode(
    sign_xor_mode: str,
    *,
    lut_size: int | None = None,
    poc: bool = False,
) -> tuple[np.ndarray, float, str]:
    """Return canonical ``(lut_u16, lut_rms, sha256)`` for ``HYB-INT8`` mode & size."""
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    if isinstance(lut_size, bool):
        raise ValueError(f"lut_size must be an integer or None, got bool {lut_size!r}")
    if m == V4_SIGN_XOR_HASH_MSB_D2:
        if lut_size is not None and int(lut_size) != 4096:
            raise ValueError(f"sign_xor_mode={m!r} requires lut_size=4096, got {lut_size}")
        if poc:
            return (
                V4_INT8_8K_D2_POC_U16,
                V4_INT8_8K_D2_POC_RMS,
                CANONICAL_V4_INT8_8K_D2_POC_SHA256,
            )
        return V4_INT8_8K_D2_U16, V4_INT8_8K_D2_RMS, CANONICAL_V4_INT8_8K_D2_SHA256
    if poc:
        raise ValueError("HYB-INT8 PoC LUT is only defined for sign_xor_mode='hash_msb_d2'")
    size = 2048 if lut_size is None else int(lut_size)
    if size == 2048:
        return V4_INT8_4K_D4_U16, V4_INT8_4K_D4_RMS, CANONICAL_V4_INT8_4K_D4_SHA256
    if size == 1024:
        return V4_INT8_2K_D4_U16, V4_INT8_2K_D4_RMS, CANONICAL_V4_INT8_2K_D4_SHA256
    raise ValueError(f"sign_xor_mode={m!r} requires lut_size in {{1024, 2048}}, got {lut_size}")


def v4_int8_manifest_metadata(
    lut_u16: np.ndarray | None = None,
    sign_xor_mode: str = V4_SIGN_XOR_HASH_MSB_D2,
    *,
    lut_size: int | None = None,
    poc: bool = False,
    rate_ids: tuple[int, ...] | list[int] = V4_RATE_IDS,
    rate_s_bits: tuple[int, ...] | list[int] = V4_S_BITS_FLAGSHIP,
) -> dict[str, Any]:
    """Return canonical manifest metadata fields for a ``HYB-INT8`` (``bvt_pair_int8_v1``) artifact."""
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    if lut_u16 is None:
        lut, rms, sha = default_v4_int8_lut_for_mode(m, lut_size=lut_size, poc=poc)
    else:
        if lut_size is not None or poc:
            raise ValueError(
                "Cannot combine explicit lut_u16 with lut_size or poc=True in v4_int8_manifest_metadata"
            )
        lut = validate_v4_int8_lut(lut_u16, m)
        rms = v4_int8_lut_rms(lut)
        sha = _lut_sha256(lut)
    if not math.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"HYB-INT8 LUT must have positive finite RMS, got {rms!r}")
    if any(isinstance(r, bool) for r in rate_ids) or any(isinstance(s, bool) for s in rate_s_bits):
        raise ValueError("rate_ids and rate_s_bits must contain integers, not booleans")
    rids = [resolve_v4_rate_id(r) for r in rate_ids]
    sbs = [int(s) for s in rate_s_bits]
    if len(rids) != len(sbs) or not rids:
        raise ValueError("rate_ids and rate_s_bits must be non-empty and equal length")
    if len(set(rids)) != len(rids):
        raise ValueError(f"Duplicate rate_ids are not allowed: {rids}")
    k_steps: list[int] = []
    for r, s in zip(rids, sbs):
        sp = V4_RATE_SPECS[r]
        _validate_v4_s_bits_for_rate(sp, s)
        k_steps.append(sp.k_step)
    return {
        "codec_token": V4_INT8_CODEC_TOKEN,
        "codec_contract": V4_INT8_CODEC_CONTRACT,
        "tile_layout": V4_TILE_LAYOUT,
        "sign_xor_mode": m,
        "row_scale_mode": V4_INT8_ROW_SCALE_MODE,
        "lut_entries": int(lut.shape[0]),
        "lut_rms": rms,
        "lut_sha256": sha,
        "rate_ids": rids,
        "rate_k_step": k_steps,
        "rate_s_bits": sbs,
    }


# ---------------------------------------------------------------------------
# 3. D = 64 Circular Bitstream & Window Decode (L <= 18+ uint32/uint64 safe)
# ---------------------------------------------------------------------------


def pack_v4_ring_u32(v_steps: np.ndarray, k_step: int, s_bits: int) -> np.ndarray:
    """Pack ``[..., D]`` step symbols (``k_step`` bits each) into circular ``uint32[..., D*k_step//32]``.

    Convention: window at step ``t in [0..D-1]`` starts at bit ``(t * k_step) mod total_bits``
    with width ``L = s_bits + k_step`` bits (low ``s_bits`` = ``s_prev``, high ``k_step`` = ``v[t]``).
    Supports header-driven ``s_bits`` through ``L <= 24`` using ``uint64`` bit shifts.
    """
    v = np.asarray(v_steps, dtype=np.uint64)
    if v.ndim == 0:
        raise ValueError(f"Expected v_steps with ndim >= 1, got shape {v.shape}")
    D = int(v.shape[-1])
    ks = int(k_step)
    sb = int(s_bits)
    if ks < 1 or ks > 16 or sb < 1 or (sb + ks) > 24:
        raise ValueError(f"Invalid (k_step={ks}, s_bits={sb}); require 1<=k_step<=16, L<=24")
    total_bits = D * ks
    if total_bits <= 0 or (total_bits % 32) != 0:
        raise ValueError(f"D*k_step={total_bits} must be a positive multiple of 32")
    n_words = total_bits // 32
    lead = v.shape[:-1]
    words = np.zeros((*lead, n_words), dtype=np.uint32)
    mask = np.uint64((1 << ks) - 1)

    for t in range(D):
        val = v[..., t] & mask
        bit_pos = (t * ks + sb) % total_bits
        if bit_pos + ks <= total_bits:
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            words[..., w_idx] |= ((val << np.uint64(b_off)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            if b_off + ks > 32:
                words[..., w_idx + 1] |= (val >> np.uint64(32 - b_off)).astype(np.uint32)
        else:
            n_lo = total_bits - bit_pos
            lo = val & np.uint64((1 << n_lo) - 1)
            hi = val >> np.uint64(n_lo)
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            words[..., w_idx] |= ((lo << np.uint64(b_off)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            if b_off + n_lo > 32:
                words[..., w_idx + 1] |= (lo >> np.uint64(32 - b_off)).astype(np.uint32)
            words[..., 0] |= (hi & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return words


def extract_v4_windows_u32(
    words: np.ndarray,
    k_step: int,
    s_bits: int,
    D: int = V4_RING_D,
) -> np.ndarray:
    """O(1) random-access circular ``L``-bit window extraction -> ``uint32[..., D]``.

    Uses ``uint64`` arithmetic so header-driven ``s_bits`` up through ``L = 17, 18`` (and <= 24)
    executes with zero truncation or overflow.
    """
    w = np.asarray(words, dtype=np.uint64)
    ks = int(k_step)
    sb = int(s_bits)
    d_len = int(D)
    total_bits = d_len * ks
    if total_bits <= 0 or (total_bits % 32) != 0:
        raise ValueError(f"D*k_step={total_bits} must be a positive multiple of 32")
    n_words = total_bits // 32
    if w.ndim == 0 or int(w.shape[-1]) != n_words:
        raise ValueError(f"Expected words[..., {n_words}], got shape {w.shape}")
    L = sb + ks
    if L < 1 or L > 24 or L > total_bits:
        raise ValueError(f"Invalid window width L={L} for total_bits={total_bits}")
    lead = w.shape[:-1]
    l_mask = np.uint64((1 << L) - 1)
    wins = np.empty((*lead, d_len), dtype=np.uint32)

    for t in range(d_len):
        bit_pos = t * ks
        w_idx = bit_pos // 32
        b_off = bit_pos % 32
        if bit_pos + L <= total_bits:
            val = w[..., w_idx] >> np.uint64(b_off)
            if b_off + L > 32:
                val = val | (w[..., w_idx + 1] << np.uint64(32 - b_off))
            wins[..., t] = (val & l_mask).astype(np.uint32)
        else:
            n_lo = total_bits - bit_pos
            lo = w[..., w_idx] >> np.uint64(b_off)
            if b_off + n_lo > 32:
                lo = lo | (w[..., w_idx + 1] << np.uint64(32 - b_off))
            lo = lo & np.uint64((1 << n_lo) - 1)
            hi = w[..., 0] & np.uint64((1 << (L - n_lo)) - 1)
            wins[..., t] = (lo | (hi << np.uint64(n_lo))).astype(np.uint32)
    return wins


def _hyb_hash_u32(wins: np.ndarray) -> np.ndarray:
    w = np.asarray(wins, dtype=np.uint64)
    return ((w * np.uint64(HYB_HMUL) + np.uint64(HYB_HADD)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def decode_v4_windows_u16(
    wins: np.ndarray,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
) -> np.ndarray:
    """Bit-exact BVT v4 window decoder returning packed signed OCP E4M3 pairs ``uint16[...]``.

    - ``"hash_msb_d2"`` (``PRMT = 0``): ``idx = (h >> 18) & 0xFFF``; ``h[30] -> bit 7``, ``h[31] -> bit 15``.
    - ``"pair_msb_swap"`` (``D4``): ``idx = (h >> 18) & 0x7FF``; ``h[29]`` swaps bytes before ``h[30..31]`` sign-XOR.
    """
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    lut = validate_v4_lut_u16(lut_u16, m)
    h = _hyb_hash_u32(wins)
    if m == V4_SIGN_XOR_HASH_MSB_D2:
        idx = (h >> np.uint32(18)) & np.uint32(0xFFF)
        p = lut[idx].astype(np.uint32)
    else:
        idx = (h >> np.uint32(18)) & np.uint32(0x7FF)
        p = lut[idx].astype(np.uint32)
        swap = ((h >> np.uint32(29)) & np.uint32(1)) != 0
        p = np.where(swap, ((p & np.uint32(0xFF)) << np.uint32(8)) | (p >> np.uint32(8)), p)
    s0 = ((h >> np.uint32(30)) & np.uint32(1)) << np.uint32(7)
    s1 = ((h >> np.uint32(31)) & np.uint32(1)) << np.uint32(15)
    p = p ^ (s0 | s1)
    return np.ascontiguousarray(p.astype(np.uint16))


def decode_v4_windows_f32(
    wins: np.ndarray,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
) -> np.ndarray:
    """Decode BVT v4 windows to raw E4M3 ``float32[..., 2]`` weight pairs."""
    p = decode_v4_windows_u16(wins, lut_u16, sign_xor_mode)
    b0 = (p & np.uint16(0xFF)).astype(np.uint8)
    b1 = (p >> np.uint16(8)).astype(np.uint8)
    out = np.empty((*p.shape, 2), dtype=np.float32)
    out[..., 0] = _E4M3_DECODE_TABLE_F32[b0]
    out[..., 1] = _E4M3_DECODE_TABLE_F32[b1]
    return out


def decode_v4_windows_i8(
    wins: np.ndarray,
    lut_u16_or_i8: np.ndarray,
    sign_xor_mode: str,
) -> np.ndarray:
    """Decode BVT v4 windows to Apple10 signed ``int8[..., 2]`` in ``[-127..+127]`` (zero ``-128`` overflow).

    Accepts either a validated ``uint16[N_lut]`` E4M3 LUT or a pre-quantized ``int8[N_lut, 2]``
    magnitude table in ``[0..127]`` from :func:`quantize_v4_lut_to_int8`.
    """
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    expected_len = 4096 if m == V4_SIGN_XOR_HASH_MSB_D2 else 2048
    arr = np.asarray(lut_u16_or_i8)
    if arr.dtype == np.uint16:
        lut_i8, _ = quantize_v4_lut_to_int8(validate_v4_lut_u16(arr, m))
    elif arr.dtype == np.int8 and arr.shape == (expected_len, 2):
        if bool((arr < 0).any()):
            raise ValueError("Pre-quantized BVT v4 int8 LUT must be non-negative in [0..127]")
        lut_i8 = np.ascontiguousarray(arr)
    else:
        raise ValueError(
            f"Expected uint16[{expected_len}] or int8[{expected_len}, 2] LUT, "
            f"got dtype={arr.dtype}, shape={arr.shape}"
        )

    h = _hyb_hash_u32(wins)
    if m == V4_SIGN_XOR_HASH_MSB_D2:
        idx = (h >> np.uint32(18)) & np.uint32(0xFFF)
        pairs = lut_i8[idx].astype(np.int16)
    else:
        idx = (h >> np.uint32(18)) & np.uint32(0x7FF)
        pairs = lut_i8[idx].astype(np.int16)
        swap = ((h >> np.uint32(29)) & np.uint32(1)) != 0
        if bool(swap.any()):
            p0 = np.where(swap, pairs[..., 1], pairs[..., 0])
            p1 = np.where(swap, pairs[..., 0], pairs[..., 1])
            pairs = np.stack((p0, p1), axis=-1)

    s0 = ((h >> np.uint32(30)) & np.uint32(1)) != 0
    s1 = ((h >> np.uint32(31)) & np.uint32(1)) != 0
    out0 = np.where(s0, -pairs[..., 0], pairs[..., 0])
    out1 = np.where(s1, -pairs[..., 1], pairs[..., 1])
    return np.ascontiguousarray(np.stack((out0, out1), axis=-1).astype(np.int8))


def decode_v4_int8_windows_s8(
    wins: np.ndarray,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
) -> np.ndarray:
    """Exact 2-op carry-free 0-safe SWAR ``s8`` window decoder for ``HYB-INT8`` (``bvt_pair_int8_v1``).

    - ``h = (wins * HYB_HMUL + HYB_HADD) & 0xFFFFFFFF``
    - ``idx = (h >> 18) & (N_LUT - 1)`` (inferred automatically from ``len(lut_u16) in {1024, 2048, 4096}``)
    - ``p = lut_u16[idx]``; if ``sign_xor_mode == "pair_msb_swap"`` and ``(h >> 29) & 1``:
      byte-swap ``p = ((p >> 8) | (p << 8)) & 0xFFFF``
    - Carry-free 0-safe SWAR negation (requires ``(lut_u16 & 0x8080) == 0``):
      ``m01 = ((h >> 30) * 0x0081) & 0x0101``
      ``bias = 0x8080 - m01``
      ``s8x2 = ((p + bias) ^ bias) & 0xFFFF``
    Returns signed ``int8[..., 2]`` in ``[-127..+127]`` (exact ``-0 == 0``, zero ``-128`` overflow).
    """
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    lut = validate_v4_int8_lut(lut_u16, m)
    h = _hyb_hash_u32(wins)
    idx_mask = np.uint32(int(lut.shape[0]) - 1)
    idx = (h >> np.uint32(18)) & idx_mask
    p = lut[idx].astype(np.uint32)
    if m == V4_SIGN_XOR_PAIR_MSB_SWAP:
        swap = ((h >> np.uint32(29)) & np.uint32(1)) != 0
        p = np.where(swap, ((p >> np.uint32(8)) | (p << np.uint32(8))) & np.uint32(0xFFFF), p)
    m01 = ((h >> np.uint32(30)) * np.uint32(0x0081)) & np.uint32(0x0101)
    bias = np.uint32(0x8080) - m01
    s8x2 = ((p + bias) ^ bias) & np.uint32(0xFFFF)
    out = np.empty((*s8x2.shape, 2), dtype=np.int8)
    out[..., 0] = (s8x2 & np.uint32(0xFF)).astype(np.uint8).view(np.int8)
    out[..., 1] = ((s8x2 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8).view(np.int8)
    return out


def decode_v4_int8_windows_f32(
    wins: np.ndarray,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
    *,
    unit_rms: bool = False,
    lut_rms: float | None = None,
) -> np.ndarray:
    """Decode ``HYB-INT8`` windows to ``float32[..., 2]`` (raw ``s8`` by default, or unit-RMS ``s8 / lut_rms``)."""
    s8 = decode_v4_int8_windows_s8(wins, lut_u16, sign_xor_mode)
    vals = s8.astype(np.float32)
    if not unit_rms:
        return vals
    rms = v4_int8_lut_rms(lut_u16) if lut_rms is None else float(lut_rms)
    if not math.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"lut_rms must be positive and finite, got {rms!r}")
    return np.ascontiguousarray(vals / np.float32(rms), dtype=np.float32)


# ---------------------------------------------------------------------------
# 4. Exact (4 rows x K=32) [t4, ni, 8] Coordinate Transform & Superblock Unpack
# ---------------------------------------------------------------------------

V4_K32_PERM: Final[np.ndarray] = np.array(
    [
        0, 1, 2, 3, 16, 17, 18, 19,
        4, 5, 6, 7, 20, 21, 22, 23,
        8, 9, 10, 11, 24, 25, 26, 27,
        12, 13, 14, 15, 28, 29, 30, 31,
    ],
    dtype=np.int64,
)
V4_K32_PERM_INV: Final[np.ndarray] = np.argsort(V4_K32_PERM).astype(np.int64)


def pack_block32_to_v4_rings(block32: np.ndarray) -> np.ndarray:
    """Map a ``(N, 32)`` column block into hardware ``[t4, ni, 8]`` ``D=64`` rings ``[N_pad/4, 128]``.

    Supports arbitrary ``N > 0`` by zero-padding rows up to ``N_pad = ceil(N / 32) * 32``.
    Each ring holds 4 rows ``(n32*32 + ni*8 + r_in_8, ni=0..3)`` x 32 columns ordered as
    ``[t4 (0..3), ni (0..3), (t4*4..t4*4+3, 16+t4*4..16+t4*4+3)]``.
    """
    arr = np.asarray(block32)
    if arr.ndim != 2 or arr.shape[1] != 32 or arr.shape[0] <= 0:
        raise ValueError(f"Expected 2D block32[N, 32] with N > 0, got shape {arr.shape}")
    N = int(arr.shape[0])
    N_pad = ((N + 31) // 32) * 32
    if N_pad != N:
        padded = np.zeros((N_pad, 32), dtype=arr.dtype)
        padded[:N, :] = arr
        arr = padded
    n_n32 = N_pad // 32
    bp = arr[:, V4_K32_PERM].reshape(n_n32, 4, 8, 4, 8)
    # [n_n32, r_in_8 (8), t4 (4), ni (4), 8] -> [n_n32 * 8, 128]
    return np.ascontiguousarray(bp.transpose(0, 2, 3, 1, 4).reshape(n_n32 * 8, 128))


def unpack_v4_rings_to_block32(rings: np.ndarray, rows: int | None = None) -> np.ndarray:
    """Invert :func:`pack_block32_to_v4_rings` from ``[N_pad/4, 128]`` or ``[N_pad/32, 8, 128]`` to ``[N, 32]``."""
    arr = np.asarray(rings)
    if arr.ndim == 3 and arr.shape[1:] == (8, 128):
        n_n32 = int(arr.shape[0])
        r = arr.reshape(n_n32, 8, 4, 4, 8)
    elif arr.ndim == 2 and arr.shape[1] == 128 and (arr.shape[0] % 8) == 0 and arr.shape[0] > 0:
        n_n32 = int(arr.shape[0]) // 8
        r = arr.reshape(n_n32, 8, 4, 4, 8)
    else:
        raise ValueError(
            f"Expected rings[N_pad/4, 128] or [N_pad/32, 8, 128], got shape {arr.shape}"
        )
    N_pad = n_n32 * 32
    bp = r.transpose(0, 3, 1, 2, 4).reshape(N_pad, 32)[:, V4_K32_PERM_INV]
    if rows is not None:
        if rows <= 0 or rows > N_pad:
            raise ValueError(f"Requested rows={rows} out of range (0, {N_pad}]")
        bp = bp[:rows, :]
    return np.ascontiguousarray(bp)


def strip_v4_k64_padding(superblocks_u32: np.ndarray, cols: int) -> np.ndarray:
    """Strip the trailing zero-padded ``k32_b`` half-block from a ``hyb_n32k64`` superblock tensor.

    Converts ``[N_pad/32, ceil(K/64)*2, 8, ring_words]`` (``pad_k64=True``) to compact
    ``[N_pad/32, K//32, 8, ring_words]`` (``pad_k64=False``) for kernels indexing ``K >> 5`` directly.
    If ``superblocks_u32`` is already compact (or ``K % 64 == 0``), returns a contiguous ``uint32`` copy.
    """
    K = int(cols)
    if K <= 0 or (K % 32) != 0:
        raise ValueError(f"cols must be a positive multiple of 32, got {cols}")
    arr = np.ascontiguousarray(superblocks_u32)
    if arr.dtype != np.uint32 or arr.ndim != 4 or arr.shape[0] <= 0 or arr.shape[2] != 8:
        raise ValueError(
            f"Expected 4D uint32 superblocks [N_pad/32, n_k32, 8, ring_words], "
            f"got dtype={arr.dtype}, shape={arr.shape}"
        )
    n_k32_active = K // 32
    n_k32_pad = ((K + 63) // 64) * 2
    n_k32 = int(arr.shape[1])
    if n_k32 not in (n_k32_active, n_k32_pad):
        raise ValueError(
            f"superblocks_u32 second dim {n_k32} incompatible with cols={K} "
            f"(expected {n_k32_active} or {n_k32_pad})"
        )
    return np.ascontiguousarray(arr[:, :n_k32_active, :, :], dtype=np.uint32)


def pad_v4_k64_superblocks(superblocks_u32: np.ndarray, cols: int) -> np.ndarray:
    """Zero-pad a compact ``[N_pad/32, K//32, 8, ring_words]`` tensor to ``K % 64 == 0`` superblock stride.

    Converts ``pad_k64=False`` compact tensors to frozen ``hyb_n32k64`` 128 B paired superblocks
    ``[N_pad/32, ceil(K/64)*2, 8, ring_words]``. If already K64-padded, returns a contiguous ``uint32`` copy.
    """
    K = int(cols)
    if K <= 0 or (K % 32) != 0:
        raise ValueError(f"cols must be a positive multiple of 32, got {cols}")
    arr = np.ascontiguousarray(superblocks_u32)
    if arr.dtype != np.uint32 or arr.ndim != 4 or arr.shape[0] <= 0 or arr.shape[2] != 8:
        raise ValueError(
            f"Expected 4D uint32 superblocks [N_pad/32, n_k32, 8, ring_words], "
            f"got dtype={arr.dtype}, shape={arr.shape}"
        )
    n_k32_active = K // 32
    n_k32_pad = ((K + 63) // 64) * 2
    n_k32 = int(arr.shape[1])
    if n_k32 == n_k32_pad:
        return np.ascontiguousarray(arr, dtype=np.uint32)
    if n_k32 != n_k32_active:
        raise ValueError(
            f"superblocks_u32 second dim {n_k32} incompatible with cols={K} "
            f"(expected {n_k32_active} or {n_k32_pad})"
        )
    out = np.zeros((arr.shape[0], n_k32_pad, 8, arr.shape[3]), dtype=np.uint32)
    out[:, :n_k32_active, :, :] = arr
    return out


def unpack_v4_superblocks_to_f32(
    superblocks_u32: np.ndarray,
    rate_id: int | str,
    *,
    lut_u16: np.ndarray | None = None,
    sign_xor_mode: str = V4_SIGN_XOR_HASH_MSB_D2,
    s_bits: int | None = None,
    flagship_s_bits: bool = False,
    rows: int | None = None,
    cols: int | None = None,
    guard_k32_b: bool = False,
    pad_k64: bool = True,
) -> np.ndarray:
    """Decode BVT v4 superblocks ``[N_pad/32, n_k32, 8, 2*k_step] uint32`` to raw E4M3 ``float32[N, K]``.

    Handles ``N % 32 != 0`` row slicing via ``rows`` and ``K % 64 == 32`` tail slicing
    (``guard_k32_b``) via ``cols``. Pass ``pad_k64=False`` to decode compact ``n_k32 = K // 32``
    superblocks produced with ``pad_k64=False`` or :func:`strip_v4_k64_padding`.
    Returns raw E4M3 weights (multiply by ``row_scale_fp16`` and apply ``fwht128_np`` to reconstruct ``W_hat``).
    """
    sp = v4_rate_spec(rate_id)
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    sb = _validate_v4_s_bits_for_rate(
        sp,
        v4_default_s_bits(sp.rate_id, flagship=flagship_s_bits) if s_bits is None else s_bits,
    )
    if lut_u16 is None:
        lut, _, _ = default_v4_lut_for_mode(m, plane=1)
    else:
        lut = validate_v4_lut_u16(lut_u16, m)

    arr = np.ascontiguousarray(superblocks_u32, dtype=np.uint32)
    if arr.ndim != 4 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] != 8 or arr.shape[3] != sp.ring_words:
        raise ValueError(
            f"Expected superblocks_u32[N_pad/32, n_k32, 8, {sp.ring_words}], got shape {arr.shape}"
        )
    n_n32, n_k32, _, _ = arr.shape
    if pad_k64 and (n_k32 % 2) != 0:
        raise ValueError(
            f"pad_k64=True requires even superblock K32 stride (got {n_k32}); "
            "pass pad_k64=False for compact K//32 superblocks or call pad_v4_k64_superblocks()"
        )
    N_pad = n_n32 * 32
    K_pad = n_k32 * 32
    N_out = N_pad if rows is None else int(rows)
    if cols is None:
        K_out = K_pad - 32 if (pad_k64 and guard_k32_b) else K_pad
    else:
        K_out = int(cols)
    if N_out <= 0 or N_out > N_pad:
        raise ValueError(f"rows={N_out} out of valid range (0, {N_pad}]")
    if K_out <= 0 or K_out > K_pad or (K_out % 32) != 0:
        raise ValueError(f"cols={K_out} must be a positive multiple of 32 <= {K_pad}")

    n_k32_active = K_out // 32
    active = arr[:, :n_k32_active, :, :]  # [n_n32, n_k32_active, 8, 2*k_step]
    wins = extract_v4_windows_u32(active, sp.k_step, sb, D=V4_RING_D)  # [..., 64]
    pairs = decode_v4_windows_f32(wins, lut, m).reshape(n_n32, n_k32_active, 8, 128)

    out = np.empty((N_out, K_out), dtype=np.float32)
    for b in range(n_k32_active):
        out[:, 32 * b : 32 * (b + 1)] = unpack_v4_rings_to_block32(pairs[:, b, :, :], rows=N_out)
    return out


def unpack_v4_int8_superblocks_to_s8(
    superblocks_u32: np.ndarray,
    rate_id: int | str,
    *,
    lut_u16: np.ndarray | None = None,
    sign_xor_mode: str = V4_SIGN_XOR_HASH_MSB_D2,
    s_bits: int | None = None,
    flagship_s_bits: bool = True,
    rows: int | None = None,
    cols: int | None = None,
    guard_k32_b: bool = False,
    pad_k64: bool = True,
) -> np.ndarray:
    """Decode ``HYB-INT8`` superblocks ``[N_pad/32, n_k32, 8, 2*k_step] uint32`` to signed ``int8[N, K]``.

    Returns unscaled signed ``int8`` weights in ``[-127..+127]`` (exact ``-0 == 0``, zero ``-128``).
    To dequantize rotated weights under ``unit_rms_fp16`` row scales:
    ``W_rot = s8.astype(np.float32) * (row_scale_fp16.astype(np.float32) / np.float32(lut_rms))[:, None]``.
    """
    sp = v4_rate_spec(rate_id)
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    sb = _validate_v4_s_bits_for_rate(
        sp,
        v4_default_s_bits(sp.rate_id, flagship=flagship_s_bits) if s_bits is None else s_bits,
    )
    if lut_u16 is None:
        lut, _, _ = default_v4_int8_lut_for_mode(m)
    else:
        lut = validate_v4_int8_lut(lut_u16, m)

    arr = np.ascontiguousarray(superblocks_u32, dtype=np.uint32)
    if arr.ndim != 4 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] != 8 or arr.shape[3] != sp.ring_words:
        raise ValueError(
            f"Expected superblocks_u32[N_pad/32, n_k32, 8, {sp.ring_words}], got shape {arr.shape}"
        )
    n_n32, n_k32, _, _ = arr.shape
    if pad_k64 and (n_k32 % 2) != 0:
        raise ValueError(
            f"pad_k64=True requires even superblock K32 stride (got {n_k32}); "
            "pass pad_k64=False for compact K//32 superblocks or call pad_v4_k64_superblocks()"
        )
    N_pad = n_n32 * 32
    K_pad = n_k32 * 32
    N_out = N_pad if rows is None else int(rows)
    if cols is None:
        K_out = K_pad - 32 if (pad_k64 and guard_k32_b) else K_pad
    else:
        K_out = int(cols)
    if N_out <= 0 or N_out > N_pad:
        raise ValueError(f"rows={N_out} out of valid range (0, {N_pad}]")
    if K_out <= 0 or K_out > K_pad or (K_out % 32) != 0:
        raise ValueError(f"cols={K_out} must be a positive multiple of 32 <= {K_pad}")

    n_k32_active = K_out // 32
    active = arr[:, :n_k32_active, :, :]
    wins = extract_v4_windows_u32(active, sp.k_step, sb, D=V4_RING_D)
    pairs = decode_v4_int8_windows_s8(wins, lut, m).reshape(n_n32, n_k32_active, 8, 128)

    out = np.empty((N_out, K_out), dtype=np.int8)
    for b in range(n_k32_active):
        out[:, 32 * b : 32 * (b + 1)] = unpack_v4_rings_to_block32(pairs[:, b, :, :], rows=N_out)
    return out


def unpack_v4_int8_superblocks_to_f32(
    superblocks_u32: np.ndarray,
    rate_id: int | str,
    *,
    lut_u16: np.ndarray | None = None,
    sign_xor_mode: str = V4_SIGN_XOR_HASH_MSB_D2,
    s_bits: int | None = None,
    flagship_s_bits: bool = True,
    rows: int | None = None,
    cols: int | None = None,
    guard_k32_b: bool = False,
    pad_k64: bool = True,
    unit_rms: bool = True,
    lut_rms: float | None = None,
) -> np.ndarray:
    """Decode ``HYB-INT8`` superblocks to ``float32[N, K]`` (unit-RMS ``s8 / lut_rms`` by default, or unscaled ``s8``)."""
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    if lut_u16 is None:
        lut, default_rms, _ = default_v4_int8_lut_for_mode(m)
    else:
        lut = validate_v4_int8_lut(lut_u16, m)
        default_rms = v4_int8_lut_rms(lut)
    s8 = unpack_v4_int8_superblocks_to_s8(
        superblocks_u32,
        rate_id,
        lut_u16=lut,
        sign_xor_mode=m,
        s_bits=s_bits,
        flagship_s_bits=flagship_s_bits,
        rows=rows,
        cols=cols,
        guard_k32_b=guard_k32_b,
        pad_k64=pad_k64,
    )
    vals = s8.astype(np.float32)
    if not unit_rms:
        return vals
    rms = default_rms if lut_rms is None else float(lut_rms)
    if not math.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"lut_rms must be positive and finite, got {rms!r}")
    return np.ascontiguousarray(vals / np.float32(rms), dtype=np.float32)


# ---------------------------------------------------------------------------
# 5. Bit-Exact TP2 <-> TP1 MoE Re-Sharding for hyb_n32k64
# ---------------------------------------------------------------------------


def v4_matrix_slab_bytes(N: int, K: int, rate_id: int | str) -> int:
    """Return exact byte size of a ``hyb_n32k64`` matrix payload ``[N_pad/32, K_pad/32, 8, 2*k_step] u32``."""
    sp = v4_rate_spec(rate_id)
    if N <= 0 or (N % 32) != 0 or K <= 0 or (K % 64) != 0:
        raise ValueError(f"hyb_n32k64 slab requires N%32==0 and K%64==0, got {(N, K)}")
    return (N // 32) * (K // 64) * sp.sb_bytes


def shard_v4_tp1_w1(
    w1_codes: np.ndarray,
    w1_row_scales: np.ndarray,
    *,
    rate_id: int | str,
    hidden_in: int,
    inter_full: int,
    gated: bool = True,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Bit-exact TP1 -> TP2 split of a single BVT v4 ``W1`` matrix along ``N``."""
    if hidden_in <= 0 or (hidden_in % 128) != 0:
        raise ValueError(f"BVT v4 TP2 requires hidden_in (K) % 128 == 0, got {hidden_in}")
    if inter_full <= 0 or (inter_full % 2) != 0 or ((inter_full // 2) % 64) != 0:
        raise ValueError(
            f"BVT v4 TP2 requires inter_local = inter_full // 2 to satisfy I_local % 64 == 0, got inter_full={inter_full}"
        )
    sp = v4_rate_spec(rate_id)
    inter_local = inter_full // 2
    fc1_full = 2 * inter_full if gated else inter_full
    rs = np.ascontiguousarray(w1_row_scales, dtype=np.float16)
    if rs.shape != (fc1_full,):
        raise ValueError(f"Expected w1_row_scales shape ({fc1_full},), got {rs.shape}")

    raw = np.ascontiguousarray(w1_codes).view(np.uint8).reshape(-1)
    expected = v4_matrix_slab_bytes(fc1_full, hidden_in, sp.rate_id)
    if raw.size != expected:
        raise ValueError(f"Expected {expected} bytes for v4 W1, got {raw.size}")

    grid = raw.view("<u4").reshape(fc1_full // 32, hidden_in // 32, 8, sp.ring_words)
    n_full_32 = inter_full // 32
    n_loc_32 = inter_local // 32
    if gated:
        g_grid, u_grid = grid[:n_full_32], grid[n_full_32:]
        g_rs, u_rs = rs[:inter_full], rs[inter_full:]
        c0 = np.ascontiguousarray(np.concatenate([g_grid[:n_loc_32], u_grid[:n_loc_32]], axis=0)).view(np.uint8).reshape(-1)
        c1 = np.ascontiguousarray(np.concatenate([g_grid[n_loc_32:], u_grid[n_loc_32:]], axis=0)).view(np.uint8).reshape(-1)
        s0 = np.ascontiguousarray(np.concatenate([g_rs[:inter_local], u_rs[:inter_local]], axis=0))
        s1 = np.ascontiguousarray(np.concatenate([g_rs[inter_local:], u_rs[inter_local:]], axis=0))
        return (c0, s0), (c1, s1)

    c0 = np.ascontiguousarray(grid[:n_loc_32]).view(np.uint8).reshape(-1)
    c1 = np.ascontiguousarray(grid[n_loc_32:]).view(np.uint8).reshape(-1)
    return (c0, np.ascontiguousarray(rs[:inter_local])), (c1, np.ascontiguousarray(rs[inter_local:]))


def unshard_v4_tp2_w1(
    w1_codes_r0: np.ndarray,
    w1_row_scales_r0: np.ndarray,
    w1_codes_r1: np.ndarray,
    w1_row_scales_r1: np.ndarray,
    *,
    rate_id: int | str,
    hidden_in: int,
    inter_local: int,
    gated: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact TP2 -> TP1 merge of a single BVT v4 ``W1`` matrix along ``N``."""
    if hidden_in <= 0 or (hidden_in % 128) != 0:
        raise ValueError(f"BVT v4 TP2 requires hidden_in (K) % 128 == 0, got {hidden_in}")
    if inter_local <= 0 or (inter_local % 64) != 0:
        raise ValueError(f"BVT v4 TP2 requires inter_local % 64 == 0, got {inter_local}")
    sp = v4_rate_spec(rate_id)
    fc1_local = 2 * inter_local if gated else inter_local
    rs0 = np.ascontiguousarray(w1_row_scales_r0, dtype=np.float16)
    rs1 = np.ascontiguousarray(w1_row_scales_r1, dtype=np.float16)
    if rs0.shape != (fc1_local,) or rs1.shape != (fc1_local,):
        raise ValueError(f"Expected w1_row_scales shape ({fc1_local},), got {rs0.shape} and {rs1.shape}")

    raw0 = np.ascontiguousarray(w1_codes_r0).view(np.uint8).reshape(-1)
    raw1 = np.ascontiguousarray(w1_codes_r1).view(np.uint8).reshape(-1)
    expected = v4_matrix_slab_bytes(fc1_local, hidden_in, sp.rate_id)
    if raw0.size != expected or raw1.size != expected:
        raise ValueError(f"Expected {expected} bytes per rank for v4 W1, got {raw0.size} and {raw1.size}")

    g0 = raw0.view("<u4").reshape(fc1_local // 32, hidden_in // 32, 8, sp.ring_words)
    g1 = raw1.view("<u4").reshape(fc1_local // 32, hidden_in // 32, 8, sp.ring_words)
    n_loc_32 = inter_local // 32
    if gated:
        codes = np.ascontiguousarray(
            np.concatenate([g0[:n_loc_32], g1[:n_loc_32], g0[n_loc_32:], g1[n_loc_32:]], axis=0)
        ).view(np.uint8).reshape(-1)
        scales = np.ascontiguousarray(
            np.concatenate([rs0[:inter_local], rs1[:inter_local], rs0[inter_local:], rs1[inter_local:]], axis=0)
        )
        return codes, scales

    codes = np.ascontiguousarray(np.concatenate([g0, g1], axis=0)).view(np.uint8).reshape(-1)
    scales = np.ascontiguousarray(np.concatenate([rs0, rs1], axis=0))
    return codes, scales


def shard_v4_tp1_w2(
    w2_codes: np.ndarray,
    w2_row_scales: np.ndarray,
    *,
    rate_id: int | str,
    hidden_out: int,
    inter_full: int,
    apply_h128: bool = True,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Bit-exact TP1 -> TP2 split of a single BVT v4 ``W2`` matrix along ``K``.

    When ``apply_h128=True`` (default), enforces ``inter_full % 256 == 0`` (``I_local % 128 == 0``)
    so 128-point FWHT blocks are never split across TP2 ranks. When ``apply_h128=False``,
    allows ``inter_full % 128 == 0`` (``I_local % 64 == 0``).
    """
    if hidden_out <= 0 or (hidden_out % 32) != 0:
        raise ValueError(f"BVT v4 W2 requires hidden_out % 32 == 0, got {hidden_out}")
    req_full = 256 if apply_h128 else 128
    if inter_full <= 0 or (inter_full % req_full) != 0:
        raise ValueError(
            f"BVT v4 TP2 W2 (apply_h128={apply_h128}) requires inter_full % {req_full} == 0 "
            f"(I_local % {req_full // 2} == 0), got {inter_full}"
        )
    sp = v4_rate_spec(rate_id)
    inter_local = inter_full // 2
    rs = np.ascontiguousarray(w2_row_scales, dtype=np.float16)
    if rs.shape != (hidden_out,):
        raise ValueError(f"Expected w2_row_scales shape ({hidden_out},), got {rs.shape}")

    raw = np.ascontiguousarray(w2_codes).view(np.uint8).reshape(-1)
    expected = v4_matrix_slab_bytes(hidden_out, inter_full, sp.rate_id)
    if raw.size != expected:
        raise ValueError(f"Expected {expected} bytes for v4 W2, got {raw.size}")

    grid = raw.view("<u4").reshape(hidden_out // 32, inter_full // 32, 8, sp.ring_words)
    k_loc_32 = inter_local // 32
    c0 = np.ascontiguousarray(grid[:, :k_loc_32, :, :]).view(np.uint8).reshape(-1)
    c1 = np.ascontiguousarray(grid[:, k_loc_32:, :, :]).view(np.uint8).reshape(-1)
    return (c0, rs.copy()), (c1, rs.copy())


def unshard_v4_tp2_w2(
    w2_codes_r0: np.ndarray,
    w2_row_scales_r0: np.ndarray,
    w2_codes_r1: np.ndarray,
    w2_row_scales_r1: np.ndarray,
    *,
    rate_id: int | str,
    hidden_out: int,
    inter_local: int,
    apply_h128: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact TP2 -> TP1 merge of a single BVT v4 ``W2`` matrix along ``K``.

    When ``apply_h128=True`` (default), enforces ``inter_local % 128 == 0``;
    when ``apply_h128=False``, allows ``inter_local % 64 == 0``.
    """
    if hidden_out <= 0 or (hidden_out % 32) != 0:
        raise ValueError(f"BVT v4 W2 requires hidden_out % 32 == 0, got {hidden_out}")
    req_loc = 128 if apply_h128 else 64
    if inter_local <= 0 or (inter_local % req_loc) != 0:
        raise ValueError(
            f"BVT v4 TP2 W2 (apply_h128={apply_h128}) requires inter_local % {req_loc} == 0, got {inter_local}"
        )
    sp = v4_rate_spec(rate_id)
    rs0 = np.ascontiguousarray(w2_row_scales_r0, dtype=np.float16)
    rs1 = np.ascontiguousarray(w2_row_scales_r1, dtype=np.float16)
    if rs0.shape != (hidden_out,) or rs1.shape != (hidden_out,):
        raise ValueError(f"Expected w2_row_scales shape ({hidden_out},), got {rs0.shape} and {rs1.shape}")
    if not np.array_equal(rs0.view(np.uint16), rs1.view(np.uint16)):
        raise ValueError("Bit-exact W2 TP2->TP1 requires identical FP16 w2_row_scales across ranks")

    raw0 = np.ascontiguousarray(w2_codes_r0).view(np.uint8).reshape(-1)
    raw1 = np.ascontiguousarray(w2_codes_r1).view(np.uint8).reshape(-1)
    expected = v4_matrix_slab_bytes(hidden_out, inter_local, sp.rate_id)
    if raw0.size != expected or raw1.size != expected:
        raise ValueError(f"Expected {expected} bytes per rank for v4 W2, got {raw0.size} and {raw1.size}")

    g0 = raw0.view("<u4").reshape(hidden_out // 32, inter_local // 32, 8, sp.ring_words)
    g1 = raw1.view("<u4").reshape(hidden_out // 32, inter_local // 32, 8, sp.ring_words)
    codes = np.ascontiguousarray(np.concatenate([g0, g1], axis=1)).view(np.uint8).reshape(-1)
    return codes, rs0.copy()


def shard_v4_tp1_moe_to_tp2(
    tp1_layer: Mapping[str, np.ndarray],
    *,
    hidden_in: int,
    inter_full: int,
    gated: bool = True,
    apply_h128: bool = True,
    codec_token: str = V4_E4M3_CODEC_TOKEN,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Bit-exact ``hyb_n32k64`` TP1 -> TP2 MoE layer sharder (enforces ``I_local % 128 == 0`` when ``apply_h128=True``)."""
    if codec_token not in (V4_E4M3_CODEC_TOKEN, V4_INT8_CODEC_TOKEN):
        raise ValueError(
            f"Unsupported codec_token={codec_token!r}; expected {V4_E4M3_CODEC_TOKEN!r} or {V4_INT8_CODEC_TOKEN!r}"
        )
    if hidden_in <= 0 or (hidden_in % 128) != 0:
        raise ValueError(f"BVT v4 TP2 MoE requires hidden_in (K) % 128 == 0, got {hidden_in}")
    req_full = 256 if apply_h128 else 128
    if inter_full <= 0 or (inter_full % req_full) != 0:
        raise ValueError(
            f"BVT v4 TP2 MoE (apply_h128={apply_h128}) requires inter_full % {req_full} == 0 "
            f"(I_local % {req_full // 2} == 0), got {inter_full}"
        )
    inter_local = inter_full // 2
    fc1_full = 2 * inter_full if gated else inter_full
    fc1_local = 2 * inter_local if gated else inter_local

    w1_codes = np.ascontiguousarray(tp1_layer["w1_codes"]).view(np.uint8).reshape(-1)
    w1_offs = np.asarray(tp1_layer["w1_expert_offsets"], dtype=np.int64)
    w1_rates = np.asarray(tp1_layer["w1_expert_rates"], dtype=np.uint8)
    w1_scales = np.ascontiguousarray(tp1_layer["w1_row_scales"], dtype=np.float16)

    w2_codes = np.ascontiguousarray(tp1_layer["w2_codes"]).view(np.uint8).reshape(-1)
    w2_offs = np.asarray(tp1_layer["w2_expert_offsets"], dtype=np.int64)
    w2_rates = np.asarray(tp1_layer["w2_expert_rates"], dtype=np.uint8)
    w2_scales = np.ascontiguousarray(tp1_layer["w2_row_scales"], dtype=np.float16)

    if w1_rates.ndim != 1:
        raise ValueError(f"Expected 1D w1_expert_rates, got shape {w1_rates.shape}")
    E = int(w1_rates.shape[0])
    if E <= 0:
        raise ValueError("MoE layer must contain at least one expert (E > 0)")
    if w2_rates.shape != (E,) or w1_offs.shape != (E,) or w2_offs.shape != (E,):
        raise ValueError("Inconsistent expert metadata shapes in BVT v4 TP1 MoE layer")
    if w1_scales.size != E * fc1_full or w2_scales.size != E * hidden_in:
        raise ValueError("Inconsistent row_scales sizes in BVT v4 TP1 MoE layer")
    w1_scales_2d = w1_scales.reshape(E, fc1_full)
    w2_scales_2d = w2_scales.reshape(E, hidden_in)

    r0_w1_slabs, r1_w1_slabs = [], []
    r0_w2_slabs, r1_w2_slabs = [], []
    r0_w1_rs = np.empty((E, fc1_local), dtype=np.float16)
    r1_w1_rs = np.empty((E, fc1_local), dtype=np.float16)
    r0_w2_rs = np.empty((E, hidden_in), dtype=np.float16)
    r1_w2_rs = np.empty((E, hidden_in), dtype=np.float16)
    r0_w1_offs = np.empty((E,), dtype=np.int64)
    r1_w1_offs = np.empty((E,), dtype=np.int64)
    r0_w2_offs = np.empty((E,), dtype=np.int64)
    r1_w2_offs = np.empty((E,), dtype=np.int64)

    c1_0_off = c1_1_off = c2_0_off = c2_1_off = 0
    for e in range(E):
        r1 = resolve_v4_rate_id(int(w1_rates[e]))
        r2 = resolve_v4_rate_id(int(w2_rates[e]))
        n1 = v4_matrix_slab_bytes(fc1_full, hidden_in, r1)
        n2 = v4_matrix_slab_bytes(hidden_in, inter_full, r2)
        o1, o2 = int(w1_offs[e]), int(w2_offs[e])
        if o1 < 0 or o1 + n1 > w1_codes.size:
            raise ValueError(
                f"Expert {e} w1_expert_offsets={o1} (len {n1}) out of bounds for w1_codes size {w1_codes.size}"
            )
        if o2 < 0 or o2 + n2 > w2_codes.size:
            raise ValueError(
                f"Expert {e} w2_expert_offsets={o2} (len {n2}) out of bounds for w2_codes size {w2_codes.size}"
            )

        (c1_0, s1_0), (c1_1, s1_1) = shard_v4_tp1_w1(
            w1_codes[o1 : o1 + n1], w1_scales_2d[e],
            rate_id=r1, hidden_in=hidden_in, inter_full=inter_full, gated=gated,
        )
        (c2_0, s2_0), (c2_1, s2_1) = shard_v4_tp1_w2(
            w2_codes[o2 : o2 + n2], w2_scales_2d[e],
            rate_id=r2, hidden_out=hidden_in, inter_full=inter_full, apply_h128=apply_h128,
        )

        r0_w1_offs[e], r1_w1_offs[e] = c1_0_off, c1_1_off
        r0_w2_offs[e], r1_w2_offs[e] = c2_0_off, c2_1_off
        c1_0_off += int(c1_0.nbytes)
        c1_1_off += int(c1_1.nbytes)
        c2_0_off += int(c2_0.nbytes)
        c2_1_off += int(c2_1.nbytes)
        r0_w1_slabs.append(c1_0)
        r1_w1_slabs.append(c1_1)
        r0_w2_slabs.append(c2_0)
        r1_w2_slabs.append(c2_1)
        r0_w1_rs[e], r1_w1_rs[e] = s1_0, s1_1
        r0_w2_rs[e], r1_w2_rs[e] = s2_0, s2_1

    out0: dict[str, np.ndarray] = {
        "w1_codes": np.ascontiguousarray(np.concatenate(r0_w1_slabs, axis=0), dtype=np.uint8),
        "w1_expert_offsets": r0_w1_offs,
        "w1_expert_rates": w1_rates.copy(),
        "w1_row_scales": r0_w1_rs,
        "w2_codes": np.ascontiguousarray(np.concatenate(r0_w2_slabs, axis=0), dtype=np.uint8),
        "w2_expert_offsets": r0_w2_offs,
        "w2_expert_rates": w2_rates.copy(),
        "w2_row_scales": r0_w2_rs,
    }
    out1: dict[str, np.ndarray] = {
        "w1_codes": np.ascontiguousarray(np.concatenate(r1_w1_slabs, axis=0), dtype=np.uint8),
        "w1_expert_offsets": r1_w1_offs,
        "w1_expert_rates": w1_rates.copy(),
        "w1_row_scales": r1_w1_rs,
        "w2_codes": np.ascontiguousarray(np.concatenate(r1_w2_slabs, axis=0), dtype=np.uint8),
        "w2_expert_offsets": r1_w2_offs,
        "w2_expert_rates": w2_rates.copy(),
        "w2_row_scales": r1_w2_rs,
    }
    for sb_key, rate_arr in (("w1_expert_s_bits", w1_rates), ("w2_expert_s_bits", w2_rates)):
        if sb_key in tp1_layer:
            sb_arr = np.ascontiguousarray(tp1_layer[sb_key])
            if sb_arr.shape != (E,):
                raise ValueError(f"Expected {sb_key} shape ({E},), got {sb_arr.shape}")
            for e in range(E):
                _validate_v4_s_bits_for_rate(v4_rate_spec(int(rate_arr[e])), int(sb_arr[e]))
            out0[sb_key] = sb_arr.copy()
            out1[sb_key] = sb_arr.copy()
    if "codebook_lut_u16" in tp1_layer:
        if codec_token == V4_INT8_CODEC_TOKEN:
            lut = validate_v4_int8_lut(tp1_layer["codebook_lut_u16"])
        else:
            lut = _validate_nonneg_v4_lut_any_size(tp1_layer["codebook_lut_u16"])
        out0["codebook_lut_u16"] = lut.copy()
        out1["codebook_lut_u16"] = lut.copy()
    return out0, out1


def unshard_v4_tp2_moe_to_tp1(
    rank0_layer: Mapping[str, np.ndarray],
    rank1_layer: Mapping[str, np.ndarray],
    *,
    hidden_in: int,
    inter_local: int,
    gated: bool = True,
    apply_h128: bool = True,
    codec_token: str = V4_E4M3_CODEC_TOKEN,
) -> dict[str, np.ndarray]:
    """Bit-exact ``hyb_n32k64`` TP2 -> TP1 MoE layer unsharder (enforces ``I_local % 128 == 0`` when ``apply_h128=True``)."""
    if codec_token not in (V4_E4M3_CODEC_TOKEN, V4_INT8_CODEC_TOKEN):
        raise ValueError(
            f"Unsupported codec_token={codec_token!r}; expected {V4_E4M3_CODEC_TOKEN!r} or {V4_INT8_CODEC_TOKEN!r}"
        )
    if hidden_in <= 0 or (hidden_in % 128) != 0:
        raise ValueError(f"BVT v4 TP2 MoE requires hidden_in (K) % 128 == 0, got {hidden_in}")
    req_loc = 128 if apply_h128 else 64
    if inter_local <= 0 or (inter_local % req_loc) != 0:
        raise ValueError(
            f"BVT v4 TP2 MoE (apply_h128={apply_h128}) requires inter_local % {req_loc} == 0, got {inter_local}"
        )
    inter_full = 2 * inter_local
    fc1_local = 2 * inter_local if gated else inter_local
    fc1_full = 2 * inter_full if gated else inter_full

    w1_rates0 = np.asarray(rank0_layer["w1_expert_rates"], dtype=np.uint8)
    w1_rates1 = np.asarray(rank1_layer["w1_expert_rates"], dtype=np.uint8)
    w2_rates0 = np.asarray(rank0_layer["w2_expert_rates"], dtype=np.uint8)
    w2_rates1 = np.asarray(rank1_layer["w2_expert_rates"], dtype=np.uint8)
    if not np.array_equal(w1_rates0, w1_rates1) or not np.array_equal(w2_rates0, w2_rates1):
        raise ValueError("Rank 0 and rank 1 expert rate tables must match for BVT v4 TP2->TP1 unsharding")

    if w1_rates0.ndim != 1:
        raise ValueError(f"Expected 1D w1_expert_rates, got shape {w1_rates0.shape}")
    E = int(w1_rates0.shape[0])
    if E <= 0:
        raise ValueError("MoE layer must contain at least one expert (E > 0)")
    w1_codes0 = np.ascontiguousarray(rank0_layer["w1_codes"]).view(np.uint8).reshape(-1)
    w1_codes1 = np.ascontiguousarray(rank1_layer["w1_codes"]).view(np.uint8).reshape(-1)
    w1_offs0 = np.asarray(rank0_layer["w1_expert_offsets"], dtype=np.int64)
    w1_offs1 = np.asarray(rank1_layer["w1_expert_offsets"], dtype=np.int64)
    w2_codes0 = np.ascontiguousarray(rank0_layer["w2_codes"]).view(np.uint8).reshape(-1)
    w2_codes1 = np.ascontiguousarray(rank1_layer["w2_codes"]).view(np.uint8).reshape(-1)
    w2_offs0 = np.asarray(rank0_layer["w2_expert_offsets"], dtype=np.int64)
    w2_offs1 = np.asarray(rank1_layer["w2_expert_offsets"], dtype=np.int64)
    if (
        w2_rates0.shape != (E,)
        or w1_offs0.shape != (E,)
        or w1_offs1.shape != (E,)
        or w2_offs0.shape != (E,)
        or w2_offs1.shape != (E,)
    ):
        raise ValueError("Inconsistent expert metadata shapes in BVT v4 TP2 MoE layers")
    w1_rs0_raw = np.ascontiguousarray(rank0_layer["w1_row_scales"], dtype=np.float16)
    w1_rs1_raw = np.ascontiguousarray(rank1_layer["w1_row_scales"], dtype=np.float16)
    w2_rs0_raw = np.ascontiguousarray(rank0_layer["w2_row_scales"], dtype=np.float16)
    w2_rs1_raw = np.ascontiguousarray(rank1_layer["w2_row_scales"], dtype=np.float16)
    if (
        w1_rs0_raw.size != E * fc1_local
        or w1_rs1_raw.size != E * fc1_local
        or w2_rs0_raw.size != E * hidden_in
        or w2_rs1_raw.size != E * hidden_in
    ):
        raise ValueError("Inconsistent row_scales sizes in BVT v4 TP2 MoE layers")
    w1_rs0 = w1_rs0_raw.reshape(E, fc1_local)
    w1_rs1 = w1_rs1_raw.reshape(E, fc1_local)
    w2_rs0 = w2_rs0_raw.reshape(E, hidden_in)
    w2_rs1 = w2_rs1_raw.reshape(E, hidden_in)

    w1_slabs, w2_slabs = [], []
    w1_rs_out = np.empty((E, fc1_full), dtype=np.float16)
    w2_rs_out = np.empty((E, hidden_in), dtype=np.float16)
    w1_offs_out = np.empty((E,), dtype=np.int64)
    w2_offs_out = np.empty((E,), dtype=np.int64)

    cur1 = cur2 = 0
    for e in range(E):
        r1 = resolve_v4_rate_id(int(w1_rates0[e]))
        r2 = resolve_v4_rate_id(int(w2_rates0[e]))
        n1 = v4_matrix_slab_bytes(fc1_local, hidden_in, r1)
        n2 = v4_matrix_slab_bytes(hidden_in, inter_local, r2)
        o1_0, o1_1 = int(w1_offs0[e]), int(w1_offs1[e])
        o2_0, o2_1 = int(w2_offs0[e]), int(w2_offs1[e])
        if o1_0 < 0 or o1_0 + n1 > w1_codes0.size or o1_1 < 0 or o1_1 + n1 > w1_codes1.size:
            raise ValueError(f"Expert {e} w1_expert_offsets out of bounds")
        if o2_0 < 0 or o2_0 + n2 > w2_codes0.size or o2_1 < 0 or o2_1 + n2 > w2_codes1.size:
            raise ValueError(f"Expert {e} w2_expert_offsets out of bounds")

        c1, s1 = unshard_v4_tp2_w1(
            w1_codes0[o1_0 : o1_0 + n1], w1_rs0[e],
            w1_codes1[o1_1 : o1_1 + n1], w1_rs1[e],
            rate_id=r1, hidden_in=hidden_in, inter_local=inter_local, gated=gated,
        )
        c2, s2 = unshard_v4_tp2_w2(
            w2_codes0[o2_0 : o2_0 + n2], w2_rs0[e],
            w2_codes1[o2_1 : o2_1 + n2], w2_rs1[e],
            rate_id=r2, hidden_out=hidden_in, inter_local=inter_local, apply_h128=apply_h128,
        )

        w1_offs_out[e], w2_offs_out[e] = cur1, cur2
        cur1 += int(c1.nbytes)
        cur2 += int(c2.nbytes)
        w1_slabs.append(c1)
        w2_slabs.append(c2)
        w1_rs_out[e], w2_rs_out[e] = s1, s2

    out: dict[str, np.ndarray] = {
        "w1_codes": np.ascontiguousarray(np.concatenate(w1_slabs, axis=0), dtype=np.uint8),
        "w1_expert_offsets": w1_offs_out,
        "w1_expert_rates": w1_rates0.copy(),
        "w1_row_scales": w1_rs_out,
        "w2_codes": np.ascontiguousarray(np.concatenate(w2_slabs, axis=0), dtype=np.uint8),
        "w2_expert_offsets": w2_offs_out,
        "w2_expert_rates": w2_rates0.copy(),
        "w2_row_scales": w2_rs_out,
    }
    for sb_key, rate_arr in (("w1_expert_s_bits", w1_rates0), ("w2_expert_s_bits", w2_rates0)):
        has0 = sb_key in rank0_layer
        has1 = sb_key in rank1_layer
        if has0 != has1:
            raise ValueError(f"{sb_key} must be present in both rank 0 and rank 1 or neither")
        if has0 and has1:
            sb0 = np.ascontiguousarray(rank0_layer[sb_key])
            sb1 = np.ascontiguousarray(rank1_layer[sb_key])
            if sb0.shape != (E,) or sb1.shape != (E,) or not np.array_equal(sb0, sb1):
                raise ValueError(f"Rank 0 and rank 1 {sb_key} tensors must match and have shape ({E},)")
            for e in range(E):
                _validate_v4_s_bits_for_rate(v4_rate_spec(int(rate_arr[e])), int(sb0[e]))
            out[sb_key] = sb0.copy()
    has_lut0 = "codebook_lut_u16" in rank0_layer
    has_lut1 = "codebook_lut_u16" in rank1_layer
    if has_lut0 != has_lut1:
        raise ValueError("codebook_lut_u16 must be present in both rank 0 and rank 1 or neither")
    if has_lut0 and has_lut1:
        if codec_token == V4_INT8_CODEC_TOKEN:
            lut0 = validate_v4_int8_lut(rank0_layer["codebook_lut_u16"])
            lut1 = validate_v4_int8_lut(rank1_layer["codebook_lut_u16"])
        else:
            lut0 = _validate_nonneg_v4_lut_any_size(rank0_layer["codebook_lut_u16"])
            lut1 = _validate_nonneg_v4_lut_any_size(rank1_layer["codebook_lut_u16"])
        if not np.array_equal(lut0, lut1):
            raise ValueError("Rank 0 and rank 1 codebook_lut_u16 tensors do not match")
        out["codebook_lut_u16"] = lut0.copy()
    return out


# ---------------------------------------------------------------------------
# 6. Fast Vectorized D = 64 Circular WAVA + Block-32 LDLQ & Coupled Vernier
# ---------------------------------------------------------------------------

_V4_WIN_TABLE_CACHE: dict[tuple[str, str, int, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_V4_INT8_WIN_TABLE_CACHE: dict[
    tuple[str, str, int, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
] = {}
_V4_VITERBI_GENERAL_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_v4_window_table(
    lut_u16: np.ndarray,
    sign_xor_mode: str,
    L: int,
    lut_rms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(win_vals_unit[2^L, 2], lut0_sq[2^L], lut1_sq[2^L])`` float32 tables."""
    sha = _lut_sha256(lut_u16)
    key = (sha, sign_xor_mode, int(L), round(float(lut_rms), 8))
    cached = _V4_WIN_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    wins = np.arange(1 << int(L), dtype=np.uint32)
    raw = decode_v4_windows_f32(wins, lut_u16, sign_xor_mode)
    unit = np.ascontiguousarray(raw / np.float32(lut_rms), dtype=np.float32)
    sq0 = np.ascontiguousarray(unit[:, 0] * unit[:, 0], dtype=np.float32)
    sq1 = np.ascontiguousarray(unit[:, 1] * unit[:, 1], dtype=np.float32)
    _V4_WIN_TABLE_CACHE[key] = (unit, sq0, sq1)
    return unit, sq0, sq1


def _get_v4_int8_window_table(
    lut_u16: np.ndarray,
    sign_xor_mode: str,
    L: int,
    lut_rms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(win_vals_unit[2^L, 2] f32, win_vals_s8[2^L, 2] i8, lut0_sq, lut1_sq)``."""
    sha = _lut_sha256(lut_u16)
    key = (sha, sign_xor_mode, int(L), round(float(lut_rms), 8))
    cached = _V4_INT8_WIN_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    wins = np.arange(1 << int(L), dtype=np.uint32)
    raw_s8 = decode_v4_int8_windows_s8(wins, lut_u16, sign_xor_mode)
    unit = np.ascontiguousarray(raw_s8.astype(np.float32) / np.float32(lut_rms), dtype=np.float32)
    sq0 = np.ascontiguousarray(unit[:, 0] * unit[:, 0], dtype=np.float32)
    sq1 = np.ascontiguousarray(unit[:, 1] * unit[:, 1], dtype=np.float32)
    _V4_INT8_WIN_TABLE_CACHE[key] = (unit, raw_s8, sq0, sq1)
    return unit, raw_s8, sq0, sq1


def _get_v4_viterbi_general_tables(k_step: int, s_bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (int(k_step), int(s_bits))
    cached = _V4_VITERBI_GENERAL_CACHE.get(key)
    if cached is not None:
        return cached
    S = 1 << int(s_bits)
    B = 1 << int(k_step)
    s_prev = np.broadcast_to(np.arange(S, dtype=np.int64)[:, None], (S, B))
    v_sym = np.broadcast_to(np.arange(B, dtype=np.int64)[None, :], (S, B))
    win = s_prev | (v_sym << int(s_bits))
    s_next = win >> int(k_step)
    order = np.argsort(s_next.reshape(-1), kind="stable")
    in_sp = np.ascontiguousarray(s_prev.reshape(-1)[order].reshape(S, B))
    in_w = np.ascontiguousarray(win.reshape(-1)[order].reshape(S, B))
    in_v = np.ascontiguousarray(v_sym.reshape(-1)[order].reshape(S, B))
    _V4_VITERBI_GENERAL_CACHE[key] = (in_sp, in_w, in_v)
    return in_sp, in_w, in_v


def _normalize_h128_np(h_weights_128: np.ndarray | None, n_rings: int) -> np.ndarray:
    if h_weights_128 is None:
        return np.ones((128,), dtype=np.float32)
    hw_raw = np.asarray(h_weights_128, dtype=np.float32)
    if not bool(np.isfinite(hw_raw).all()):
        raise ValueError("h_weights_128 must contain only finite values")
    hw = np.maximum(hw_raw, np.float32(0.0))
    if hw.ndim == 2:
        if hw.shape != (n_rings, 128):
            raise ValueError(f"Expected h_weights_128 shape ({n_rings}, 128), got {hw.shape}")
        rmax = np.max(hw, axis=1, keepdims=True)
        valid = np.isfinite(rmax) & (rmax > 0.0)
        return np.where(valid, hw / np.maximum(rmax, np.float32(1e-30)), np.ones_like(hw))
    if hw.size != 128:
        raise ValueError(f"Expected h_weights_128 shape (128,) or ({n_rings}, 128), got {hw.shape}")
    hw = hw.reshape(128)
    hmax = float(np.max(hw))
    if math.isfinite(hmax) and hmax > 0.0:
        return hw / np.float32(hmax)
    return np.ones((128,), dtype=np.float32)


def _psd_cholesky_f64(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Cholesky factor of a symmetric matrix with progressive damping & eigval floor fallback."""
    sym = 0.5 * (mat + mat.T)
    n = sym.shape[0]
    eye = np.eye(n, dtype=np.float64)
    diag_scale = max(float(np.mean(np.abs(np.diag(sym)))), 1e-6)
    for mult in (0.0, 0.05, 0.2, 1.0, 5.0):
        cand = sym if mult == 0.0 else sym + (mult * diag_scale) * eye
        try:
            return np.linalg.cholesky(cand), cand
        except np.linalg.LinAlgError:
            continue
    evals, evecs = np.linalg.eigh(sym)
    floor = max(float(np.max(evals)) * 1e-6, 1e-6)
    evals_clamped = np.maximum(evals, floor)
    psd = (evecs * evals_clamped[None, :]) @ evecs.T
    psd = 0.5 * (psd + psd.T)
    return np.linalg.cholesky(psd), psd


def _compute_step_edges_f32(
    xb_t: np.ndarray,
    h_t: np.ndarray,
    h_per_row: bool,
    lut0: np.ndarray,
    lut1: np.ndarray,
    lut0_sq: np.ndarray,
    lut1_sq: np.ndarray,
) -> np.ndarray:
    """Compute ``[C, 2^L]`` weighted squared-error edge costs (minus constant ``h*x^2``)."""
    if h_per_row:
        h0 = h_t[:, 0:1]
        h1 = h_t[:, 1:2]
        x0 = xb_t[:, 0:1]
        x1 = xb_t[:, 1:2]
        return (
            h0 * lut0_sq[None, :]
            + h1 * lut1_sq[None, :]
            - np.float32(2.0) * ((h0 * x0) * lut0[None, :] + (h1 * x1) * lut1[None, :])
        )
    h0, h1 = h_t[0], h_t[1]
    eb = h0 * lut0_sq + h1 * lut1_sq
    wt = np.stack((-np.float32(2.0) * h0 * lut0, -np.float32(2.0) * h1 * lut1), axis=0)
    return eb[None, :] + xb_t @ wt


def _run_ring64_v4_wava_core(
    tb: np.ndarray,
    h_weights_128: np.ndarray | None,
    ks: int,
    sb: int,
    win_vals: np.ndarray,
    lut0_sq: np.ndarray,
    lut1_sq: np.ndarray,
    *,
    wava_revs: int,
    top_k_fallback: int,
    return_v_steps: bool,
    out_table: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Shared vectorized ``O(S)`` circular ``D=64`` WAVA DP with 100% cycle closure."""
    N = int(tb.shape[0])
    emit_tbl = win_vals if out_table is None else out_table
    if N == 0:
        q_empty = np.empty((0, 128), dtype=emit_tbl.dtype)
        v_empty = np.empty((0, V4_RING_D), dtype=np.uint8) if return_v_steps else None
        return q_empty, v_empty

    hd_norm = _normalize_h128_np(h_weights_128, N)
    h_per_row = hd_norm.ndim == 2
    h_pairs_shared = None if h_per_row else hd_norm.reshape(V4_RING_D, 2)
    lut0, lut1 = win_vals[:, 0], win_vals[:, 1]

    S = 1 << sb
    B = 1 << ks
    shift = sb - ks
    fast_layout = shift >= 0
    if fast_layout:
        hi_mask = (1 << shift) - 1
        n_hi = 1 << shift
        in_sp_gen = in_w_gen = in_v_gen = None
    else:
        hi_mask = 0
        n_hi = 0
        in_sp_gen, in_w_gen, in_v_gen = _get_v4_viterbi_general_tables(ks, sb)

    Q_out = np.empty((N, 128), dtype=emit_tbl.dtype)
    V_out = np.empty((N, V4_RING_D), dtype=np.uint8) if return_v_steps else None
    chunk = 16 if (S * B) <= 32768 else 8
    n_revs = max(1, int(wava_revs))
    s_arange = np.arange(S, dtype=np.int64)
    bp_dtype = np.uint8 if B <= 256 else np.int16

    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        C = i1 - i0
        xb = tb[i0:i1].reshape(C, V4_RING_D, 2)
        h_chunk = hd_norm[i0:i1].reshape(C, V4_RING_D, 2) if h_per_row else None

        dp = np.zeros((C, S), dtype=np.float32)
        bp = np.empty((V4_RING_D, C, S), dtype=bp_dtype)

        for rev in range(n_revs):
            last_rev = rev == n_revs - 1
            for t in range(V4_RING_D):
                h_t = h_chunk[:, t, :] if h_per_row else h_pairs_shared[t]  # type: ignore[index]
                e_t = _compute_step_edges_f32(xb[:, t, :], h_t, h_per_row, lut0, lut1, lut0_sq, lut1_sq)
                if fast_layout:
                    cand = e_t.reshape(C, B, n_hi, B)
                    cand += dp.reshape(C, 1, n_hi, B)
                    if last_rev:
                        best_b = np.argmin(cand, axis=-1)
                        dp_new = np.take_along_axis(cand, best_b[..., None], axis=-1)[..., 0].reshape(C, S)
                        bp[t] = best_b.reshape(C, S).astype(bp_dtype)
                    else:
                        dp_new = np.min(cand, axis=-1).reshape(C, S)
                else:
                    assert in_sp_gen is not None and in_w_gen is not None
                    cand = dp[:, in_sp_gen] + e_t[:, in_w_gen]
                    if last_rev:
                        best_b = np.argmin(cand, axis=-1)
                        dp_new = np.take_along_axis(cand, best_b[..., None], axis=-1)[..., 0]
                        bp[t] = best_b.astype(bp_dtype)
                    else:
                        dp_new = np.min(cand, axis=-1)
                dp = dp_new - np.min(dp_new, axis=-1, keepdims=True)

        # Parallel all-S closure verification with O(C * S) scalar edge cost recomputation (cache-friendly!)
        ar_c = np.arange(C, dtype=np.int64)[:, None]
        cur_all = np.broadcast_to(s_arange[None, :], (C, S)).copy()
        cyc_cost_all = np.zeros((C, S), dtype=np.float32)
        for t in range(V4_RING_D - 1, -1, -1):
            bi_all = bp[t, ar_c, cur_all].astype(np.int64)
            if fast_layout:
                w_all = (cur_all << ks) | bi_all
                prev_all = ((cur_all & hi_mask) << ks) | bi_all
            else:
                assert in_sp_gen is not None and in_w_gen is not None
                w_all = in_w_gen[cur_all, bi_all]
                prev_all = in_sp_gen[cur_all, bi_all]
            q0 = lut0[w_all]
            q1 = lut1[w_all]
            x0 = xb[:, t, 0:1]
            x1 = xb[:, t, 1:2]
            if h_per_row:
                assert h_chunk is not None
                h0 = h_chunk[:, t, 0:1]
                h1 = h_chunk[:, t, 1:2]
            else:
                assert h_pairs_shared is not None
                h0 = h_pairs_shared[t, 0]
                h1 = h_pairs_shared[t, 1]
            cyc_cost_all += (
                h0 * (q0 * q0)
                + h1 * (q1 * q1)
                - np.float32(2.0) * ((h0 * x0) * q0 + (h1 * x1) * q1)
            )
            cur_all = prev_all

        closed_mask = cur_all == s_arange[None, :]
        cyc_cost_valid = np.where(closed_mask, cyc_cost_all, np.float32(np.inf))
        best_s_closed = np.argmin(cyc_cost_valid, axis=-1)
        row_has_closed = np.any(closed_mask, axis=-1)

        ar = np.arange(C, dtype=np.int64)
        cur = best_s_closed.copy()
        w_seq = np.empty((C, V4_RING_D), dtype=np.int64)
        v_seq = np.empty((C, V4_RING_D), dtype=np.int64)
        for t in range(V4_RING_D - 1, -1, -1):
            bi = bp[t, ar, cur].astype(np.int64)
            if fast_layout:
                w_seq[:, t] = (cur << ks) | bi
                v_seq[:, t] = cur >> shift
                cur = ((cur & hi_mask) << ks) | bi
            else:
                assert in_sp_gen is not None and in_w_gen is not None and in_v_gen is not None
                w_seq[:, t] = in_w_gen[cur, bi]
                v_seq[:, t] = in_v_gen[cur, bi]
                cur = in_sp_gen[cur, bi]

        # Top-K anchored exact cycle fallback guaranteeing 100% s_end == s_start
        bad_idx = np.flatnonzero(~row_has_closed)
        if bad_idx.size > 0:
            K_try = max(1, min(S, int(top_k_fallback)))
            nb = int(bad_idx.size)
            dp_bad = dp[bad_idx]
            if K_try < S:
                part = np.argpartition(dp_bad, K_try - 1, axis=-1)[:, :K_try]
                part_vals = np.take_along_axis(dp_bad, part, axis=-1)
                top_s = np.take_along_axis(part, np.argsort(part_vals, axis=-1), axis=-1)
            else:
                top_s = np.argsort(dp_bad, axis=-1)

            fb_sub = max(1, 16 // K_try)
            for fb0 in range(0, nb, fb_sub):
                fb1 = min(fb0 + fb_sub, nb)
                b_sl = bad_idx[fb0:fb1]
                ns = fb1 - fb0
                M = ns * K_try
                s0 = top_s[fb0:fb1].reshape(-1)
                ar_m = np.arange(M, dtype=np.int64)
                dp_a = np.full((M, S), np.float32(np.inf), dtype=np.float32)
                dp_a[ar_m, s0] = np.float32(0.0)
                bp_a = np.empty((V4_RING_D, M, S), dtype=bp_dtype)
                for t in range(V4_RING_D):
                    h_t = h_chunk[b_sl, t, :] if h_per_row else h_pairs_shared[t]  # type: ignore[index]
                    e_ns = _compute_step_edges_f32(
                        xb[b_sl, t, :], h_t, h_per_row, lut0, lut1, lut0_sq, lut1_sq
                    )
                    e_m = np.repeat(e_ns, K_try, axis=0)
                    if fast_layout:
                        cand = e_m.reshape(M, B, n_hi, B)
                        cand += dp_a.reshape(M, 1, n_hi, B)
                        best_b = np.argmin(cand, axis=-1)
                        dp_a = np.take_along_axis(cand, best_b[..., None], axis=-1)[..., 0].reshape(M, S)
                        bp_a[t] = best_b.reshape(M, S).astype(bp_dtype)
                    else:
                        assert in_sp_gen is not None and in_w_gen is not None
                        cand = dp_a[:, in_sp_gen] + e_m[:, in_w_gen]
                        best_b = np.argmin(cand, axis=-1)
                        dp_a = np.take_along_axis(cand, best_b[..., None], axis=-1)[..., 0]
                        bp_a[t] = best_b.astype(bp_dtype)

                cyc_cost = dp_a[ar_m, s0].reshape(ns, K_try)
                best_k = np.argmin(cyc_cost, axis=-1)
                best_m = np.arange(ns, dtype=np.int64) * K_try + best_k
                cur_b = s0[best_m].copy()
                wb = np.empty((ns, V4_RING_D), dtype=np.int64)
                vb = np.empty((ns, V4_RING_D), dtype=np.int64)
                for t in range(V4_RING_D - 1, -1, -1):
                    bi = bp_a[t, best_m, cur_b].astype(np.int64)
                    if fast_layout:
                        wb[:, t] = (cur_b << ks) | bi
                        vb[:, t] = cur_b >> shift
                        cur_b = ((cur_b & hi_mask) << ks) | bi
                    else:
                        assert in_sp_gen is not None and in_w_gen is not None and in_v_gen is not None
                        wb[:, t] = in_w_gen[cur_b, bi]
                        vb[:, t] = in_v_gen[cur_b, bi]
                        cur_b = in_sp_gen[cur_b, bi]
                w_seq[b_sl] = wb
                v_seq[b_sl] = vb

        Q_out[i0:i1] = emit_tbl[w_seq].reshape(C, 128)
        if V_out is not None:
            V_out[i0:i1] = v_seq.astype(np.uint8)

    return Q_out, V_out


def quant_ring64_v4_wava(
    targets_128: np.ndarray,
    h_weights_128: np.ndarray | None,
    k_step: int,
    s_bits: int,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
    lut_rms: float | None = None,
    *,
    wava_revs: int = 2,
    top_k_fallback: int = 8,
    return_v_steps: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Vectorized NumPy ``O(S)`` circular ``D=64`` WAVA encoder with 100% cycle closure.

    Uses zero-copy broadcast Viterbi steps whenever ``s_bits >= k_step`` (all Fast & Flagship
    ``R150..R400`` rates plus ``L=17, 18``), parallel all-``S`` closure verification, and Top-``K``
    anchored exact cycle fallback guaranteeing ``s_end == s_start`` and ``0.0`` bit-exact roundtrip
    through :func:`pack_v4_ring_u32` -> :func:`extract_v4_windows_u32` -> :func:`decode_v4_windows_f32`.

    Returns ``(Q_unit[N_rings, 128] float32, v_steps[N_rings, 64] uint8)``.
    """
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    lut = validate_v4_lut_u16(lut_u16, m)
    ks = int(k_step)
    sb = int(s_bits)
    L = sb + ks
    if ks < 1 or ks > 8 or sb < 1 or L > 20:
        raise ValueError(f"Unsupported (k_step={ks}, s_bits={sb}, L={L}) for D=64 WAVA")
    if lut_rms is None:
        lf = decode_v4_lut_u16_to_f32(lut).astype(np.float64)
        rms = float(np.sqrt(np.mean(lf * lf)))
    else:
        rms = float(lut_rms)
    if rms <= 0.0:
        raise ValueError(f"lut_rms must be positive, got {rms}")

    tb = np.ascontiguousarray(targets_128, dtype=np.float32)
    if tb.ndim != 2 or tb.shape[1] != 128:
        raise ValueError(f"Expected targets_128[N_rings, 128], got shape {tb.shape}")
    if not bool(np.isfinite(tb).all()):
        raise ValueError("targets_128 must contain only finite values")

    win_vals, lut0_sq, lut1_sq = _get_v4_window_table(lut, m, L, rms)
    return _run_ring64_v4_wava_core(
        tb,
        h_weights_128,
        ks,
        sb,
        win_vals,
        lut0_sq,
        lut1_sq,
        wava_revs=wava_revs,
        top_k_fallback=top_k_fallback,
        return_v_steps=return_v_steps,
    )


def quant_ring64_v4_int8_wava(
    targets_128: np.ndarray,
    h_weights_128: np.ndarray | None,
    k_step: int,
    s_bits: int,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
    lut_rms: float | None = None,
    *,
    wava_revs: int = 2,
    top_k_fallback: int = 8,
    return_v_steps: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Vectorized NumPy ``O(S)`` circular ``D=64`` WAVA encoder for ``HYB-INT8`` (``bvt_pair_int8_v1``).

    Returns exact signed ``(Q_s8[N_rings, 128] int8, v_steps[N_rings, 64] uint8)`` with 100% cycle
    closure and bit-exact roundtrip through :func:`pack_v4_ring_u32` -> :func:`extract_v4_windows_u32`
    -> :func:`decode_v4_int8_windows_s8`.
    """
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    lut = validate_v4_int8_lut(lut_u16, m)
    ks = int(k_step)
    sb = int(s_bits)
    L = sb + ks
    if ks < 1 or ks > 8 or sb < 1 or L > 20:
        raise ValueError(f"Unsupported (k_step={ks}, s_bits={sb}, L={L}) for D=64 HYB-INT8 WAVA")
    rms = v4_int8_lut_rms(lut) if lut_rms is None else float(lut_rms)
    if not math.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"lut_rms must be positive and finite, got {rms!r}")

    tb = np.ascontiguousarray(targets_128, dtype=np.float32)
    if tb.ndim != 2 or tb.shape[1] != 128:
        raise ValueError(f"Expected targets_128[N_rings, 128], got shape {tb.shape}")
    if not bool(np.isfinite(tb).all()):
        raise ValueError("targets_128 must contain only finite values")

    win_vals, win_s8, lut0_sq, lut1_sq = _get_v4_int8_window_table(lut, m, L, rms)
    return _run_ring64_v4_wava_core(
        tb,
        h_weights_128,
        ks,
        sb,
        win_vals,
        lut0_sq,
        lut1_sq,
        wava_revs=wava_revs,
        top_k_fallback=top_k_fallback,
        return_v_steps=return_v_steps,
        out_table=win_s8,
    )


def prepare_v4_ldlq_chol(
    H_in: np.ndarray | None,
    K: int,
    *,
    damp: float = 0.03,
    apply_h128: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute upper-triangular ``U_chol`` (``U^T U = H_rot^{-1}``) and damped rotated ``H_rot``."""
    if K <= 0 or (K % 32) != 0:
        raise ValueError(f"Expected positive K % 32 == 0, got {K}")
    if apply_h128 and (K % 128) != 0:
        raise ValueError(f"apply_h128=True requires K % 128 == 0, got {K}")
    if H_in is None:
        eye = np.eye(K, dtype=np.float32)
        return eye, eye.copy()

    H_arr = np.asarray(H_in, dtype=np.float32)
    if H_arr.shape != (K, K):
        raise ValueError(f"Expected H_in shape ({K}, {K}), got {H_arr.shape}")
    if not bool(np.isfinite(H_arr).all()):
        raise ValueError("H_in must contain only finite values")
    H0 = np.float32(0.5) * (H_arr + H_arr.T)
    H_rot = fwht128_np(fwht128_np(H0).T).T if apply_h128 else H0
    H_rot_64 = 0.5 * (H_rot.astype(np.float64) + H_rot.astype(np.float64).T)
    diag_mean = max(float(np.mean(np.diag(H_rot_64))), 1e-6)
    if damp > 0.0:
        H_rot_64 = H_rot_64 + (float(damp) * diag_mean) * np.eye(K, dtype=np.float64)

    L_H, H_rot_psd = _psd_cholesky_f64(H_rot_64)
    L_H_inv = np.linalg.inv(L_H)
    H_inv = 0.5 * (L_H_inv.T @ L_H_inv + (L_H_inv.T @ L_H_inv).T)
    L_inv, _ = _psd_cholesky_f64(H_inv)
    U_chol = L_inv.T
    return (
        np.ascontiguousarray(U_chol, dtype=np.float32),
        np.ascontiguousarray(H_rot_psd, dtype=np.float32),
    )


def _prepare_v4_ldlq_blocks(
    U_chol: np.ndarray,
    K: int,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Precompute per-block ``U_bb^{-1}``, ``h_ring[128]`` weights, and full-matrix ``h_diag[K]``."""
    U = np.ascontiguousarray(U_chol, dtype=np.float32)
    if U.shape != (K, K):
        raise ValueError(f"Expected U_chol shape ({K}, {K}), got {U.shape}")
    n_blk = K // 32
    u_bb_invs: list[np.ndarray] = []
    h_rings: list[np.ndarray] = []
    h_diag = np.empty((K,), dtype=np.float32)
    for b in range(n_blk):
        c0, c1 = 32 * b, 32 * (b + 1)
        U_bb = U[c0:c1, c0:c1]
        u_bb_invs.append(np.ascontiguousarray(np.linalg.inv(U_bb.astype(np.float64)), dtype=np.float32))
        d = np.maximum(np.abs(np.diag(U_bb)), np.float32(1e-6))
        w_k = np.float32(1.0) / (d * d)
        h_diag[c0:c1] = w_k
        h_r = np.broadcast_to(w_k[V4_K32_PERM].reshape(4, 1, 8), (4, 4, 8)).reshape(128).copy()
        h_rings.append(h_r)
    return u_bb_invs, h_rings, h_diag


def _pack_blocks_v_to_superblocks(
    v_blocks: np.ndarray,
    k_step: int,
    s_bits: int,
    n_n32: int,
    n_k32_active: int,
    *,
    pad_k64: bool = True,
) -> tuple[np.ndarray, bool]:
    """Pack ``v_blocks[n_k32_active, n_n32*8, 64]`` into ``[n_n32, n_k32_out, 8, 2*k_step] u32``.

    When ``pad_k64=True`` (default) and ``n_k32_active`` is odd (``K % 64 == 32``), zero-pads
    the trailing ``k32_b`` half-block and returns ``guard_k32_b = True``.
    When ``pad_k64=False``, emits compact ``n_k32_out = n_k32_active`` stride with ``guard_k32_b = False``.
    """
    guard_k32_b = bool(pad_k64) and ((n_k32_active % 2) != 0)
    n_k32_out = n_k32_active + (1 if guard_k32_b else 0)
    sb_u32 = np.zeros((n_n32, n_k32_out, 8, 2 * int(k_step)), dtype=np.uint32)
    for b in range(n_k32_active):
        words = pack_v4_ring_u32(v_blocks[b], k_step, s_bits)  # [n_n32*8, 2*k_step]
        sb_u32[:, b, :, :] = words.reshape(n_n32, 8, 2 * int(k_step))
    return np.ascontiguousarray(sb_u32), guard_k32_b


def encode_sinter_v4_matrix(
    W: np.ndarray,
    rate_id: int | str,
    *,
    sign_xor_mode: str = V4_SIGN_XOR_HASH_MSB_D2,
    s_bits: int | None = None,
    H_in: np.ndarray | None = None,
    U_chol: np.ndarray | None = None,
    lut_u16: np.ndarray | None = None,
    scale_iters: int = 2,
    wava_revs: int = 2,
    top_k_fallback: int = 8,
    flagship_s_bits: bool = False,
    damp: float = 0.03,
    apply_h128: bool = True,
    pad_k64: bool = True,
) -> dict[str, Any]:
    """Encode ``W[N, K]`` to frozen BVT v4 ``hyb_n32k64`` superblocks via Block-32 LDLQ + D=64 WAVA.

    Applies normalized ``FWHT128`` (NO ``qmma_perm``; single ``V4_K32_PERM`` inside ring packing),
    exact block-32 correlated-Hessian LDLQ feedback across ``(4x32)`` rings, and FP16 ``row_scale``
    refinement. Supports ``N % 32 != 0`` row padding (with zeroed WAVA weights on padded rows) and
    ``K % 64 == 32`` tail shapes (when ``apply_h128=False``; set ``pad_k64=False`` for compact ``K // 32`` stride).
    """
    if isinstance(scale_iters, bool) or int(scale_iters) <= 0:
        raise ValueError(f"scale_iters must be a positive integer, got {scale_iters}")
    sp = v4_rate_spec(rate_id)
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    sb = _validate_v4_s_bits_for_rate(
        sp,
        v4_default_s_bits(sp.rate_id, flagship=flagship_s_bits) if s_bits is None else s_bits,
    )

    if lut_u16 is None:
        lut, lut_rms, lut_sha = default_v4_lut_for_mode(m, plane=1)
    else:
        lut = validate_v4_lut_u16(lut_u16, m)
        lf = decode_v4_lut_u16_to_f32(lut).astype(np.float64)
        lut_rms = float(np.sqrt(np.mean(lf * lf)))
        lut_sha = _lut_sha256(lut)

    Wf = np.ascontiguousarray(W, dtype=np.float32)
    if Wf.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix W[N, K], got shape {Wf.shape}")
    if not bool(np.isfinite(Wf).all()):
        raise ValueError("Weight matrix W must contain only finite values")
    N, K = int(Wf.shape[0]), int(Wf.shape[1])
    if N <= 0 or K <= 0 or (K % 32) != 0:
        raise ValueError(f"Expected N > 0 and K % 32 == 0, got {(N, K)}")
    if apply_h128 and (K % 128) != 0:
        raise ValueError(
            f"apply_h128=True requires K % 128 == 0 (got K={K}); "
            "pass apply_h128=False for K % 64 == 32 tail shapes"
        )

    W_rot = fwht128_np(Wf) if apply_h128 else Wf.copy()

    if U_chol is not None:
        U = np.ascontiguousarray(U_chol, dtype=np.float32)
        if not bool(np.isfinite(U).all()):
            raise ValueError("U_chol must contain only finite values")
        if H_in is not None:
            _, H_rot = prepare_v4_ldlq_chol(H_in, K, damp=damp, apply_h128=apply_h128)
        else:
            H_rot = None
    else:
        U, H_rot = prepare_v4_ldlq_chol(H_in, K, damp=damp, apply_h128=apply_h128)
        if H_in is None:
            H_rot = None

    u_bb_invs, h_rings, h_diag = _prepare_v4_ldlq_blocks(U, K)
    n_blk = K // 32
    N_pad = ((N + 31) // 32) * 32
    n_n32 = N_pad // 32
    ring_row_mask = (
        pack_block32_to_v4_rings(np.ones((N, 32), dtype=np.float32)) if N_pad != N else None
    )

    h_w = h_diag / np.float32(max(float(np.mean(h_diag)), 1e-12))
    rms_row = np.sqrt(np.maximum(np.mean((W_rot * W_rot) * h_w[None, :], axis=1), np.float32(1e-16)))
    # Raw E4M3 row scale: W_rot ≈ row_scale_raw * Q_raw (where std(Q_raw) = lut_rms)
    row_scale = np.clip(rms_row / np.float32(lut_rms), _V4_FP16_MIN, _V4_FP16_MAX).astype(
        np.float16
    ).astype(np.float32)

    Q_raw_full = np.empty((N, K), dtype=np.float32)
    v_blocks = np.empty((n_blk, n_n32 * 8, V4_RING_D), dtype=np.uint8)
    n_iters = int(scale_iters)
    inv_rms = np.float32(1.0 / lut_rms)
    f_rms = np.float32(lut_rms)

    for it in range(n_iters):
        last_it = it == n_iters - 1
        W_work = W_rot.copy()
        for b in range(n_blk):
            c0, c1 = 32 * b, 32 * (b + 1)
            # Unit-RMS target for WAVA: (W_work / row_scale) / lut_rms
            target_blk = (W_work[:, c0:c1] / row_scale[:, None]) * inv_rms
            r_in = pack_block32_to_v4_rings(target_blk)
            h_ring_b = h_rings[b] if ring_row_mask is None else (h_rings[b][None, :] * ring_row_mask)
            q_unit_r, v_r = quant_ring64_v4_wava(
                r_in,
                h_ring_b,
                sp.k_step,
                sb,
                lut,
                m,
                lut_rms,
                wava_revs=wava_revs,
                top_k_fallback=top_k_fallback,
                return_v_steps=last_it,
            )
            if last_it and v_r is not None:
                v_blocks[b] = v_r
            q_raw_blk = unpack_v4_rings_to_block32(q_unit_r, rows=N) * f_rms
            Q_raw_full[:, c0:c1] = q_raw_blk
            if b + 1 < n_blk:
                err = W_work[:, c0:c1] - q_raw_blk * row_scale[:, None]
                err_u = err @ u_bb_invs[b]
                W_work[:, c1:] -= err_u @ U[c0:c1, c1:]

        if H_rot is not None:
            QH = Q_raw_full @ H_rot
            num = np.sum(W_rot * QH, axis=1)
            den = np.sum(Q_raw_full * QH, axis=1)
        else:
            num = np.sum(W_rot * Q_raw_full, axis=1)
            den = np.sum(Q_raw_full * Q_raw_full, axis=1)
        rs_opt = np.where(
            den < np.float32(1e-12),
            row_scale,
            np.clip(num / np.maximum(den, np.float32(1e-12)), _V4_FP16_MIN, _V4_FP16_MAX),
        )
        row_scale = np.clip(rs_opt, _V4_FP16_MIN, _V4_FP16_MAX).astype(np.float16).astype(np.float32)

    row_scale_fp16 = np.ascontiguousarray(np.clip(row_scale, _V4_FP16_MIN, _V4_FP16_MAX).astype(np.float16))
    superblocks_u32, guard_k32_b = _pack_blocks_v_to_superblocks(
        v_blocks, sp.k_step, sb, n_n32, n_blk, pad_k64=pad_k64
    )

    W_hat_rot = Q_raw_full * row_scale_fp16.astype(np.float32)[:, None]
    W_hat = fwht128_np(W_hat_rot) if apply_h128 else W_hat_rot

    sig_pow = float(np.mean(Wf.astype(np.float64) ** 2))
    err_pow = float(np.mean((Wf.astype(np.float64) - W_hat.astype(np.float64)) ** 2))
    nmse = err_pow / max(sig_pow, 1e-30)
    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-30) / max(err_pow, 1e-30))

    return {
        "abi": V4_ABI_VERSION,
        "tile_layout": V4_TILE_LAYOUT,
        "rate_id": sp.rate_id,
        "rate_name": sp.name,
        "bpw": sp.bpw,
        "k_step": sp.k_step,
        "s_bits": sb,
        "sign_xor_mode": m,
        "lut_sha256": lut_sha,
        "lut_rms": lut_rms,
        "rows": N,
        "cols": K,
        "guard_k32_b": guard_k32_b,
        "pad_k64": bool(pad_k64),
        "apply_h128": bool(apply_h128),
        "superblocks_u32": superblocks_u32,
        "row_scale_fp16": row_scale_fp16,
        "Q_e4m3": Q_raw_full,
        "W_hat": W_hat,
        "nmse": nmse,
        "sqnr_db": sqnr_db,
    }


def encode_sinter_v4_vernier_matrix(
    W: np.ndarray,
    rate1_id: int | str,
    rate2_id: int | str,
    *,
    delta: int = 2,
    s_bits1: int | None = None,
    s_bits2: int | None = None,
    H_in: np.ndarray | None = None,
    U_chol: np.ndarray | None = None,
    lut1_u16: np.ndarray | None = None,
    lut2_u16: np.ndarray | None = None,
    scale_iters: int = 2,
    wava_revs: int = 2,
    top_k_fallback: int = 8,
    flagship_s_bits: bool = False,
    damp: float = 0.03,
    apply_h128: bool = True,
    pad_k64: bool = True,
) -> dict[str, Any]:
    """Coupled Per-Block ``UE8M0`` Vernier BVT v4 encoder (``P1_4K_D4 + 2^(-delta) * P2_4K_D4``).

    Quantizes Plane 1 and Plane 2 **jointly inside every ``blk_K = 32`` LDLQ step** so Plane 2
    immediately cancels Plane 1's quantization error BEFORE propagating the remaining residual
    to the next ``K = 32`` block (zero extra scale bytes; Blackwell ``sfb = 127 | ((127 - delta) << 8)``).
    """
    if isinstance(scale_iters, bool) or int(scale_iters) <= 0:
        raise ValueError(f"scale_iters must be a positive integer, got {scale_iters}")
    sp1 = v4_rate_spec(rate1_id)
    sp2 = v4_rate_spec(rate2_id)
    if isinstance(delta, bool):
        raise ValueError(f"Vernier delta must be an integer in [1..12], got {delta!r}")
    d_int = int(delta)
    if d_int < 1 or d_int > 12:
        raise ValueError(f"Vernier delta must be an integer in [1..12], got {delta}")
    sb1 = _validate_v4_s_bits_for_rate(
        sp1,
        v4_default_s_bits(sp1.rate_id, flagship=flagship_s_bits) if s_bits1 is None else s_bits1,
    )
    sb2 = _validate_v4_s_bits_for_rate(
        sp2,
        v4_default_s_bits(sp2.rate_id, flagship=flagship_s_bits) if s_bits2 is None else s_bits2,
    )

    m = V4_SIGN_XOR_PAIR_MSB_SWAP
    if lut1_u16 is None:
        lut1, rms1, sha1 = default_v4_lut_for_mode(m, plane=1)
    else:
        lut1 = validate_v4_lut_u16(lut1_u16, m)
        lf1 = decode_v4_lut_u16_to_f32(lut1).astype(np.float64)
        rms1 = float(np.sqrt(np.mean(lf1 * lf1)))
        sha1 = _lut_sha256(lut1)

    if lut2_u16 is None:
        lut2, rms2, sha2 = default_v4_lut_for_mode(m, plane=2)
    else:
        lut2 = validate_v4_lut_u16(lut2_u16, m)
        lf2 = decode_v4_lut_u16_to_f32(lut2).astype(np.float64)
        rms2 = float(np.sqrt(np.mean(lf2 * lf2)))
        sha2 = _lut_sha256(lut2)

    Wf = np.ascontiguousarray(W, dtype=np.float32)
    if Wf.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix W[N, K], got shape {Wf.shape}")
    if not bool(np.isfinite(Wf).all()):
        raise ValueError("Weight matrix W must contain only finite values")
    N, K = int(Wf.shape[0]), int(Wf.shape[1])
    if N <= 0 or K <= 0 or (K % 32) != 0:
        raise ValueError(f"Expected N > 0 and K % 32 == 0, got {(N, K)}")
    if apply_h128 and (K % 128) != 0:
        raise ValueError(f"apply_h128=True requires K % 128 == 0, got K={K}")

    W_rot = fwht128_np(Wf) if apply_h128 else Wf.copy()

    if U_chol is not None:
        U = np.ascontiguousarray(U_chol, dtype=np.float32)
        if not bool(np.isfinite(U).all()):
            raise ValueError("U_chol must contain only finite values")
        if H_in is not None:
            _, H_rot = prepare_v4_ldlq_chol(H_in, K, damp=damp, apply_h128=apply_h128)
        else:
            H_rot = None
    else:
        U, H_rot = prepare_v4_ldlq_chol(H_in, K, damp=damp, apply_h128=apply_h128)
        if H_in is None:
            H_rot = None

    u_bb_invs, h_rings, h_diag = _prepare_v4_ldlq_blocks(U, K)
    n_blk = K // 32
    N_pad = ((N + 31) // 32) * 32
    n_n32 = N_pad // 32
    ring_row_mask = (
        pack_block32_to_v4_rings(np.ones((N, 32), dtype=np.float32)) if N_pad != N else None
    )

    h_w = h_diag / np.float32(max(float(np.mean(h_diag)), 1e-12))
    rms_row = np.sqrt(np.maximum(np.mean((W_rot * W_rot) * h_w[None, :], axis=1), np.float32(1e-16)))
    row_scale = np.clip(rms_row / np.float32(rms1), _V4_FP16_MIN, _V4_FP16_MAX).astype(
        np.float16
    ).astype(np.float32)

    Q1_raw_full = np.empty((N, K), dtype=np.float32)
    Q2_raw_full = np.empty((N, K), dtype=np.float32)
    Q_tot_raw = np.empty((N, K), dtype=np.float32)
    v1_blocks = np.empty((n_blk, n_n32 * 8, V4_RING_D), dtype=np.uint8)
    v2_blocks = np.empty((n_blk, n_n32 * 8, V4_RING_D), dtype=np.uint8)

    n_iters = int(scale_iters)
    inv_rms1, f_rms1 = np.float32(1.0 / rms1), np.float32(rms1)
    inv_rms2, f_rms2 = np.float32(1.0 / rms2), np.float32(rms2)
    pow2_pos = np.float32(float(1 << d_int))
    pow2_neg = np.float32(2.0 ** (-d_int))

    for it in range(n_iters):
        last_it = it == n_iters - 1
        W_work = W_rot.copy()
        for b in range(n_blk):
            c0, c1 = 32 * b, 32 * (b + 1)
            h_ring_b = h_rings[b] if ring_row_mask is None else (h_rings[b][None, :] * ring_row_mask)
            # 1. Plane 1 in raw E4M3 scale
            b_raw = W_work[:, c0:c1] / row_scale[:, None]
            r1_in = pack_block32_to_v4_rings(b_raw * inv_rms1)
            q1_u, v1_r = quant_ring64_v4_wava(
                r1_in,
                h_ring_b,
                sp1.k_step,
                sb1,
                lut1,
                m,
                rms1,
                wava_revs=wava_revs,
                top_k_fallback=top_k_fallback,
                return_v_steps=last_it,
            )
            if last_it and v1_r is not None:
                v1_blocks[b] = v1_r
            q1_raw = unpack_v4_rings_to_block32(q1_u, rows=N) * f_rms1

            # 2. Plane 2 IMMEDIATELY cancels Plane 1's residual inside the SAME K=32 LDLQ block!
            res1_scaled = (b_raw - q1_raw) * pow2_pos
            r2_in = pack_block32_to_v4_rings(res1_scaled * inv_rms2)
            q2_u, v2_r = quant_ring64_v4_wava(
                r2_in,
                h_ring_b,
                sp2.k_step,
                sb2,
                lut2,
                m,
                rms2,
                wava_revs=wava_revs,
                top_k_fallback=top_k_fallback,
                return_v_steps=last_it,
            )
            if last_it and v2_r is not None:
                v2_blocks[b] = v2_r
            q2_raw = unpack_v4_rings_to_block32(q2_u, rows=N) * f_rms2

            q_blk_raw = q1_raw + pow2_neg * q2_raw
            Q1_raw_full[:, c0:c1] = q1_raw
            Q2_raw_full[:, c0:c1] = q2_raw
            Q_tot_raw[:, c0:c1] = q_blk_raw

            # 3. Propagate ONLY the tiny post-Vernier residual to remaining K=32 blocks
            if b + 1 < n_blk:
                err = W_work[:, c0:c1] - q_blk_raw * row_scale[:, None]
                err_u = err @ u_bb_invs[b]
                W_work[:, c1:] -= err_u @ U[c0:c1, c1:]

        if H_rot is not None:
            QH = Q_tot_raw @ H_rot
            num = np.sum(W_rot * QH, axis=1)
            den = np.sum(Q_tot_raw * QH, axis=1)
        else:
            num = np.sum(W_rot * Q_tot_raw, axis=1)
            den = np.sum(Q_tot_raw * Q_tot_raw, axis=1)
        rs_opt = np.where(
            den < np.float32(1e-12),
            row_scale,
            np.clip(num / np.maximum(den, np.float32(1e-12)), _V4_FP16_MIN, _V4_FP16_MAX),
        )
        row_scale = np.clip(rs_opt, _V4_FP16_MIN, _V4_FP16_MAX).astype(np.float16).astype(np.float32)

    row_scale_fp16 = np.ascontiguousarray(np.clip(row_scale, _V4_FP16_MIN, _V4_FP16_MAX).astype(np.float16))
    sb1_u32, guard_k32_b = _pack_blocks_v_to_superblocks(
        v1_blocks, sp1.k_step, sb1, n_n32, n_blk, pad_k64=pad_k64
    )
    sb2_u32, _ = _pack_blocks_v_to_superblocks(
        v2_blocks, sp2.k_step, sb2, n_n32, n_blk, pad_k64=pad_k64
    )

    W_hat_rot = Q_tot_raw * row_scale_fp16.astype(np.float32)[:, None]
    W_hat = fwht128_np(W_hat_rot) if apply_h128 else W_hat_rot

    sig_pow = float(np.mean(Wf.astype(np.float64) ** 2))
    err_pow = float(np.mean((Wf.astype(np.float64) - W_hat.astype(np.float64)) ** 2))
    nmse = err_pow / max(sig_pow, 1e-30)
    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-30) / max(err_pow, 1e-30))

    return {
        "abi": V4_ABI_VERSION,
        "tile_layout": V4_TILE_LAYOUT,
        "coupled_vernier": True,
        "rate_id": sp1.rate_id,
        "rate_name": sp1.name,
        "rate2_id": sp2.rate_id,
        "rate2_name": sp2.name,
        "bpw": sp1.bpw + sp2.bpw,
        "delta": d_int,
        "sfb_u16": 127 | ((127 - d_int) << 8),
        "k_step": sp1.k_step,
        "k_step2": sp2.k_step,
        "s_bits": sb1,
        "s_bits2": sb2,
        "sign_xor_mode": m,
        "lut_sha256": sha1,
        "lut_plane2_sha256": sha2,
        "rows": N,
        "cols": K,
        "guard_k32_b": guard_k32_b,
        "pad_k64": bool(pad_k64),
        "apply_h128": bool(apply_h128),
        "superblocks_u32": sb1_u32,
        "superblocks_plane2_u32": sb2_u32,
        "row_scale_fp16": row_scale_fp16,
        "Q1_e4m3": Q1_raw_full,
        "Q2_e4m3": Q2_raw_full,
        "W_hat": W_hat,
        "nmse": nmse,
        "sqnr_db": sqnr_db,
    }


def quantize_matrix_v4_int8(
    W: np.ndarray,
    rate_id: int | str,
    *,
    sign_xor_mode: str = V4_SIGN_XOR_HASH_MSB_D2,
    s_bits: int | None = None,
    H_in: np.ndarray | None = None,
    U_chol: np.ndarray | None = None,
    lut_u16: np.ndarray | None = None,
    lut_size: int | None = None,
    poc: bool = False,
    scale_iters: int = 2,
    wava_revs: int = 2,
    top_k_fallback: int = 8,
    flagship_s_bits: bool = True,
    damp: float = 0.03,
    apply_h128: bool = True,
    pad_k64: bool = True,
) -> dict[str, Any]:
    """Encode ``W[N, K]`` to ``HYB-INT8`` (``bvt_pair_int8_v1``) ``hyb_n32k64`` superblocks.

    Uses Block-32 correlated-Hessian LDLQ + circular ``D=64`` WAVA with ``unit_rms_fp16`` row
    scales (on-disk ``row_scale_fp16`` stores ``rms(W_rot[n])``, NOT pre-divided by ``lut_rms``,
    preventing FP16 subnormal collapse on small-magnitude weights).

    Dequantized rotated weight contract:
    ``W_rot_hat = Q_s8.astype(np.float32) * (row_scale_fp16.astype(np.float32) / np.float32(lut_rms))[:, None]``.

    Performs fail-closed non-finite input rejection and an explicit bit-exact unpack verification
    (active even under ``python3 -O``).
    """
    if isinstance(scale_iters, bool) or int(scale_iters) <= 0:
        raise ValueError(f"scale_iters must be a positive integer, got {scale_iters}")
    sp = v4_rate_spec(rate_id)
    m = validate_v4_sign_xor_mode(sign_xor_mode)
    sb = _validate_v4_s_bits_for_rate(
        sp,
        v4_default_s_bits(sp.rate_id, flagship=flagship_s_bits) if s_bits is None else s_bits,
    )

    if lut_u16 is None:
        lut, lut_rms, lut_sha = default_v4_int8_lut_for_mode(m, lut_size=lut_size, poc=poc)
    else:
        if lut_size is not None or poc:
            raise ValueError(
                "Cannot combine explicit lut_u16 with lut_size or poc=True in quantize_matrix_v4_int8"
            )
        lut = validate_v4_int8_lut(lut_u16, m)
        lut_rms = v4_int8_lut_rms(lut)
        lut_sha = _lut_sha256(lut)
    if not math.isfinite(lut_rms) or lut_rms <= 0.0:
        raise ValueError(f"HYB-INT8 LUT must have positive finite RMS, got {lut_rms!r}")

    Wf = np.ascontiguousarray(W, dtype=np.float32)
    if Wf.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix W[N, K], got shape {Wf.shape}")
    if not bool(np.isfinite(Wf).all()):
        raise ValueError("Weight matrix W must contain only finite values")
    N, K = int(Wf.shape[0]), int(Wf.shape[1])
    if N <= 0 or K <= 0 or (K % 32) != 0:
        raise ValueError(f"Expected N > 0 and K % 32 == 0, got {(N, K)}")
    if apply_h128 and (K % 128) != 0:
        raise ValueError(
            f"apply_h128=True requires K % 128 == 0 (got K={K}); "
            "pass apply_h128=False for K % 64 == 32 tail shapes"
        )

    W_rot = fwht128_np(Wf) if apply_h128 else Wf.copy()

    if U_chol is not None:
        U = np.ascontiguousarray(U_chol, dtype=np.float32)
        if not bool(np.isfinite(U).all()):
            raise ValueError("U_chol must contain only finite values")
        if H_in is not None:
            _, H_rot = prepare_v4_ldlq_chol(H_in, K, damp=damp, apply_h128=apply_h128)
        else:
            H_rot = None
    else:
        U, H_rot = prepare_v4_ldlq_chol(H_in, K, damp=damp, apply_h128=apply_h128)
        if H_in is None:
            H_rot = None

    u_bb_invs, h_rings, h_diag = _prepare_v4_ldlq_blocks(U, K)
    n_blk = K // 32
    N_pad = ((N + 31) // 32) * 32
    n_n32 = N_pad // 32
    ring_row_mask = (
        pack_block32_to_v4_rings(np.ones((N, 32), dtype=np.float32)) if N_pad != N else None
    )

    # unit_rms_fp16 scale: stores rms(W_rot[n]) directly (NOT pre-divided by lut_rms)
    h_w64 = h_diag.astype(np.float64) / max(float(np.mean(h_diag.astype(np.float64))), 1e-12)
    W_rot64 = W_rot.astype(np.float64)
    rms_row = np.sqrt(np.maximum(np.mean((W_rot64 * W_rot64) * h_w64[None, :], axis=1), 1e-30))
    row_scale = np.clip(rms_row, float(_V4_FP16_MIN), float(_V4_FP16_MAX)).astype(np.float16).astype(
        np.float32
    )

    Q_s8_full = np.empty((N, K), dtype=np.int8)
    v_blocks = np.empty((n_blk, n_n32 * 8, V4_RING_D), dtype=np.uint8)
    n_iters = int(scale_iters)
    f_rms = np.float32(lut_rms)
    H_rot64 = H_rot.astype(np.float64) if H_rot is not None else None

    for it in range(n_iters):
        last_it = it == n_iters - 1
        W_work = W_rot.copy()
        eff_scale = row_scale / f_rms
        for b in range(n_blk):
            c0, c1 = 32 * b, 32 * (b + 1)
            # Unit-RMS target for WAVA: W_work / row_scale (since row_scale is unit-RMS)
            target_blk = W_work[:, c0:c1] / row_scale[:, None]
            r_in = pack_block32_to_v4_rings(target_blk)
            h_ring_b = h_rings[b] if ring_row_mask is None else (h_rings[b][None, :] * ring_row_mask)
            q_s8_r, v_r = quant_ring64_v4_int8_wava(
                r_in,
                h_ring_b,
                sp.k_step,
                sb,
                lut,
                m,
                lut_rms,
                wava_revs=wava_revs,
                top_k_fallback=top_k_fallback,
                return_v_steps=last_it,
            )
            if last_it and v_r is not None:
                v_blocks[b] = v_r
            q_s8_blk = unpack_v4_rings_to_block32(q_s8_r, rows=N)
            Q_s8_full[:, c0:c1] = q_s8_blk
            if b + 1 < n_blk:
                err = W_work[:, c0:c1] - q_s8_blk.astype(np.float32) * eff_scale[:, None]
                err_u = err @ u_bb_invs[b]
                W_work[:, c1:] -= err_u @ U[c0:c1, c1:]

        Q_unit64 = Q_s8_full.astype(np.float64) / float(lut_rms)
        if H_rot64 is not None:
            QH = Q_unit64 @ H_rot64
            num = np.sum(W_rot64 * QH, axis=1)
            den = np.sum(Q_unit64 * QH, axis=1)
        else:
            num = np.sum(W_rot64 * Q_unit64, axis=1)
            den = np.sum(Q_unit64 * Q_unit64, axis=1)
        rs_opt = np.where(
            den < 1e-18,
            row_scale.astype(np.float64),
            np.clip(num / np.maximum(den, 1e-18), float(_V4_FP16_MIN), float(_V4_FP16_MAX)),
        )
        row_scale = np.clip(rs_opt, float(_V4_FP16_MIN), float(_V4_FP16_MAX)).astype(np.float16).astype(
            np.float32
        )

    row_scale_fp16 = np.ascontiguousarray(
        np.clip(row_scale, _V4_FP16_MIN, _V4_FP16_MAX).astype(np.float16)
    )
    superblocks_u32, guard_k32_b = _pack_blocks_v_to_superblocks(
        v_blocks, sp.k_step, sb, n_n32, n_blk, pad_k64=pad_k64
    )

    # Explicit bit-exact unpack verification (fail-closed, active even under python3 -O)
    s8_check = unpack_v4_int8_superblocks_to_s8(
        superblocks_u32,
        sp.rate_id,
        lut_u16=lut,
        sign_xor_mode=m,
        s_bits=sb,
        rows=N,
        cols=K,
        guard_k32_b=guard_k32_b,
        pad_k64=pad_k64,
    )
    if not np.array_equal(s8_check, Q_s8_full):
        raise RuntimeError(
            "HYB-INT8 bit-exact unpack check failed: unpacked s8 weights differ from encoded Q_s8"
        )

    eff_scale_f32 = row_scale_fp16.astype(np.float32) / f_rms
    W_hat_rot = Q_s8_full.astype(np.float32) * eff_scale_f32[:, None]
    W_hat = fwht128_np(W_hat_rot) if apply_h128 else W_hat_rot

    sig_pow = float(np.mean(Wf.astype(np.float64) ** 2))
    err_pow = float(np.mean((Wf.astype(np.float64) - W_hat.astype(np.float64)) ** 2))
    nmse = err_pow / max(sig_pow, 1e-30)
    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-30) / max(err_pow, 1e-30))

    return {
        "abi": V4_ABI_VERSION,
        "codec_token": V4_INT8_CODEC_TOKEN,
        "codec_contract": V4_INT8_CODEC_CONTRACT,
        "row_scale_mode": V4_INT8_ROW_SCALE_MODE,
        "tile_layout": V4_TILE_LAYOUT,
        "rate_id": sp.rate_id,
        "rate_name": sp.name,
        "bpw": sp.bpw,
        "k_step": sp.k_step,
        "s_bits": sb,
        "sign_xor_mode": m,
        "lut_entries": int(lut.shape[0]),
        "lut_sha256": lut_sha,
        "lut_rms": lut_rms,
        "rows": N,
        "cols": K,
        "guard_k32_b": guard_k32_b,
        "pad_k64": bool(pad_k64),
        "apply_h128": bool(apply_h128),
        "superblocks_u32": superblocks_u32,
        "row_scale_fp16": row_scale_fp16,
        "Q_s8": Q_s8_full,
        "W_hat": W_hat,
        "nmse": nmse,
        "sqnr_db": sqnr_db,
    }


__all__ = [
    "CANONICAL_V4_INT8_2K_D4_SHA256",
    "CANONICAL_V4_INT8_4K_D4_SHA256",
    "CANONICAL_V4_INT8_8K_D2_POC_SHA256",
    "CANONICAL_V4_INT8_8K_D2_SHA256",
    "CANONICAL_V4_INT8_LUT_SHA256S_BY_MODE",
    "CANONICAL_V4_P1_4K_D4_SHA256",
    "CANONICAL_V4_P1_8K_D2_SHA256",
    "CANONICAL_V4_P2_4K_D4_SHA256",
    "HYB_HADD",
    "HYB_HMUL",
    "V4_ABI_VERSION",
    "V4_E4M3_CODEC_TOKEN",
    "V4_INT8_2K_D4_RMS",
    "V4_INT8_2K_D4_S8",
    "V4_INT8_2K_D4_SHA256",
    "V4_INT8_2K_D4_U16",
    "V4_INT8_4K_D4_RMS",
    "V4_INT8_4K_D4_S8",
    "V4_INT8_4K_D4_SHA256",
    "V4_INT8_4K_D4_U16",
    "V4_INT8_8K_D2_POC_RMS",
    "V4_INT8_8K_D2_POC_S8",
    "V4_INT8_8K_D2_POC_SHA256",
    "V4_INT8_8K_D2_POC_U16",
    "V4_INT8_8K_D2_RMS",
    "V4_INT8_8K_D2_S8",
    "V4_INT8_8K_D2_SHA256",
    "V4_INT8_8K_D2_U16",
    "V4_INT8_CODEC_CONTRACT",
    "V4_INT8_CODEC_TOKEN",
    "V4_INT8_ROW_SCALE_MODE",
    "V4_INT8_SIGMA_MAX",
    "V4_INT8_VALID_LUT_SIZES",
    "V4_K32_PERM",
    "V4_K32_PERM_INV",
    "V4_LUT_PERM_MUL",
    "V4_P1_4K_D4_F32",
    "V4_P1_4K_D4_RMS",
    "V4_P1_4K_D4_SHA256",
    "V4_P1_4K_D4_U16",
    "V4_P1_8K_D2_F32",
    "V4_P1_8K_D2_RMS",
    "V4_P1_8K_D2_SHA256",
    "V4_P1_8K_D2_U16",
    "V4_P1_SIGMA",
    "V4_P2_4K_D4_F32",
    "V4_P2_4K_D4_RMS",
    "V4_P2_4K_D4_SHA256",
    "V4_P2_4K_D4_U16",
    "V4_P2_SIGMA",
    "V4_RATE_IDS",
    "V4_RATE_K_STEPS",
    "V4_RATE_NAME_TO_ID",
    "V4_RATE_SPECS",
    "V4_RESERVED_RATE_IDS",
    "V4_RESONANT_PERM_MUL",
    "V4_RING_D",
    "V4_SIGN_XOR_HASH_MSB_D2",
    "V4_SIGN_XOR_PAIR_MSB_SWAP",
    "V4_S_BITS_FAST",
    "V4_S_BITS_FLAGSHIP",
    "V4_TILE_LAYOUT",
    "V4_VALID_SIGN_XOR_MODES",
    "V4RateSpec",
    "build_v4_hyb_lut",
    "build_v4_int8_lut",
    "build_v4_int8_poc_lut",
    "decode_v4_int8_lut_u16_to_s8",
    "decode_v4_int8_windows_f32",
    "decode_v4_int8_windows_s8",
    "decode_v4_lut_u16_to_f32",
    "decode_v4_windows_f32",
    "decode_v4_windows_i8",
    "decode_v4_windows_u16",
    "default_v4_int8_lut_for_mode",
    "default_v4_lut_for_mode",
    "encode_sinter_v4_matrix",
    "encode_sinter_v4_vernier_matrix",
    "expand_v4_int8_lut_half2",
    "expand_v4_lut_to_half2",
    "extract_v4_windows_u32",
    "pack_block32_to_v4_rings",
    "pack_v4_ring_u32",
    "pad_v4_k64_superblocks",
    "prepare_v4_ldlq_chol",
    "quant_ring64_v4_int8_wava",
    "quant_ring64_v4_wava",
    "quantize_matrix_v4_int8",
    "quantize_v4_lut_to_int8",
    "resolve_v4_rate_id",
    "shard_v4_tp1_moe_to_tp2",
    "shard_v4_tp1_w1",
    "shard_v4_tp1_w2",
    "strip_v4_k64_padding",
    "unpack_v4_int8_superblocks_to_f32",
    "unpack_v4_int8_superblocks_to_s8",
    "unpack_v4_rings_to_block32",
    "unpack_v4_superblocks_to_f32",
    "unshard_v4_tp2_moe_to_tp1",
    "unshard_v4_tp2_w1",
    "unshard_v4_tp2_w2",
    "v4_default_s_bits",
    "v4_int8_lut_rms",
    "v4_int8_manifest_metadata",
    "v4_matrix_slab_bytes",
    "v4_rate_spec",
    "validate_v4_int8_lut",
    "validate_v4_lut_u16",
    "validate_v4_sign_xor_mode",
]
