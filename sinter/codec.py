"""Pure-NumPy Sinter trellis codec, canonical PAIR8K LUT, bit-packer, and layout converters.

Bit-exact wire interop with the BVT v3.3 (``bvt_pair_e4m3_v1``) wire ABI specification
(PAIR8K, HYB-E4M3-4K, and A1-D32 dual-plane).

Zero mandatory ``torch``, ``scipy``, ``safetensors``, or ``mlx`` dependencies.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np

# ---------------------------------------------------------------------------
# 1. Wire-format Rate IDs & LUT Mode Constants (BVT v3.3 bvt_pair_e4m3_v1 ABI)
# ---------------------------------------------------------------------------

SINTER_R150: Final[int] = 0
SINTER_R200: Final[int] = 1
SINTER_R250: Final[int] = 3
SINTER_R300: Final[int] = 5
SINTER_R350: Final[int] = 6
SINTER_R400: Final[int] = 7
SINTER_R500_D2: Final[int] = 8
SINTER_R550_D2: Final[int] = 9
SINTER_R600_D2: Final[int] = 10
SINTER_A1D32_600: Final[int] = 11

SINTER_LUT_PAIR8K: Final[int] = 0
SINTER_LUT_HYB4K: Final[int] = 1
SINTER_LUT_DUAL4K: Final[int] = 2

SINTER_VALID_LUT_MODES: Final[frozenset[int]] = frozenset(
    {SINTER_LUT_PAIR8K, SINTER_LUT_HYB4K, SINTER_LUT_DUAL4K}
)

BVT32_KMIX: Final[int] = 0x9E3779B1
BVT32_KADD: Final[int] = 0x85EBCA6B

CANONICAL_PAIR8K_LUT_SHA256: Final[str] = (
    "4577dd925de45084fc0885bfc42762ebdeeb4ca0e9489630bc1db2ea4ee1cede"
)


@dataclass(frozen=True, slots=True)
class SinterRateSpec:
    """Wire specification for a Sinter / ``bvt_pair_e4m3_v1`` trellis rate."""

    rate_id: int
    name: str
    bpw: float
    tile_bytes: int  # bytes per 32-weight Apple10 row tile
    B: int  # bytes per 64-weight Blackwell warp lane (sb_bytes = 32 * B)
    k_step: int  # bits advanced per 2-weight trellis step (16 steps = 32 weights)
    L: int  # trellis window width in bits (L = S_bits + k_step)
    S_bits: int  # state overlap bits (S = 2^S_bits states)
    g_nom: float  # nominal unit-RMS scale factor (1 / PAIR8K_RMS)
    n01_mse: float  # reference N(0, 1) normalized MSE
    is_dual2: bool = False
    hi_rate: int = -1
    lo_rate: int = -1
    dual_shift: int = 0

    @property
    def S(self) -> int:
        return 1 << self.S_bits

    @property
    def sb_bytes(self) -> int:
        """Exact 64B-aligned Blackwell ``(N=16, K=128)`` super-block size = ``64 * tile_bytes``."""
        return 32 * self.B


SINTER_RATE_SPECS: Final[dict[int, SinterRateSpec]] = {
    SINTER_R150: SinterRateSpec(
        SINTER_R150, "SINTER_R150", 1.50, 6, 12, 3, 11, 8, 0.4545, 0.145000
    ),
    SINTER_R200: SinterRateSpec(
        SINTER_R200, "SINTER_R200", 2.00, 8, 16, 4, 12, 8, 0.4545, 0.074871
    ),
    SINTER_R250: SinterRateSpec(
        SINTER_R250, "SINTER_R250", 2.50, 10, 20, 5, 13, 8, 0.4545, 0.037795
    ),
    SINTER_R300: SinterRateSpec(
        SINTER_R300, "SINTER_R300", 3.00, 12, 24, 6, 14, 8, 0.4545, 0.019071
    ),
    SINTER_R350: SinterRateSpec(
        SINTER_R350, "SINTER_R350", 3.50, 14, 28, 7, 14, 7, 0.4545, 0.009812
    ),
    SINTER_R400: SinterRateSpec(
        SINTER_R400, "SINTER_R400", 4.00, 16, 32, 8, 14, 6, 0.4545, 0.005145
    ),
    SINTER_R500_D2: SinterRateSpec(
        SINTER_R500_D2,
        "SINTER_R500_D2",
        5.00,
        20,
        40,
        6,
        14,
        8,
        0.4545,
        0.001430,
        is_dual2=True,
        hi_rate=SINTER_R300,
        lo_rate=SINTER_R200,
        dual_shift=3,
    ),
    SINTER_R550_D2: SinterRateSpec(
        SINTER_R550_D2,
        "SINTER_R550_D2",
        5.50,
        22,
        44,
        7,
        14,
        7,
        0.4545,
        0.000735,
        is_dual2=True,
        hi_rate=SINTER_R350,
        lo_rate=SINTER_R200,
        dual_shift=3,
    ),
    SINTER_R600_D2: SinterRateSpec(
        SINTER_R600_D2,
        "SINTER_R600_D2",
        6.00,
        24,
        48,
        8,
        14,
        6,
        0.4545,
        0.000385,
        is_dual2=True,
        hi_rate=SINTER_R400,
        lo_rate=SINTER_R200,
        dual_shift=4,
    ),
    SINTER_A1D32_600: SinterRateSpec(
        SINTER_A1D32_600,
        "SINTER_A1D32_600",
        6.00,
        24,
        48,
        6,
        14,
        8,
        0.4545,
        0.000380,
        is_dual2=True,
        hi_rate=SINTER_R300,
        lo_rate=SINTER_R300,
        dual_shift=3,
    ),
}

SINTER_SINGLE_PLANE_RATES: Final[tuple[int, ...]] = (
    SINTER_R150,
    SINTER_R200,
    SINTER_R250,
    SINTER_R300,
    SINTER_R350,
    SINTER_R400,
)
SINTER_DUAL_PLANE_RATES: Final[tuple[int, ...]] = (
    SINTER_R500_D2,
    SINTER_R550_D2,
    SINTER_R600_D2,
    SINTER_A1D32_600,
)
SINTER_ALL_RATES: Final[tuple[int, ...]] = SINTER_SINGLE_PLANE_RATES + SINTER_DUAL_PLANE_RATES
SINTER_LOW_RATE_MENU: Final[tuple[int, ...]] = SINTER_SINGLE_PLANE_RATES
SINTER_STANDARD_MENU: Final[tuple[int, ...]] = (
    SINTER_R200,
    SINTER_R250,
    SINTER_R300,
    SINTER_R350,
    SINTER_R400,
)
SINTER_FULL_MENU: Final[tuple[int, ...]] = (
    SINTER_R150,
    SINTER_R200,
    SINTER_R250,
    SINTER_R300,
    SINTER_R350,
    SINTER_R400,
    SINTER_R500_D2,
    SINTER_R550_D2,
    SINTER_R600_D2,
)

SINTER_RATE_NAME_TO_ID: Final[dict[str, int]] = {
    **{spec.name: spec.rate_id for spec in SINTER_RATE_SPECS.values()},
    **{spec.name.removeprefix("SINTER_"): spec.rate_id for spec in SINTER_RATE_SPECS.values()},
    "P8K_R150": SINTER_R150,
    "P8K_R200": SINTER_R200,
    "P8K_R250": SINTER_R250,
    "P8K_R300": SINTER_R300,
    "P8K_R350": SINTER_R350,
    "P8K_R400": SINTER_R400,
    "P8K_R500_DUAL2": SINTER_R500_D2,
    "P8K_R550_DUAL2": SINTER_R550_D2,
    "P8K_R600_DUAL2": SINTER_R600_D2,
}


def resolve_rate_id(rate: int | str) -> int:
    """Resolve an integer rate ID or canonical rate name (e.g. ``'R300'``) to a Sinter rate ID."""
    if isinstance(rate, (int, np.integer)):
        rid = int(rate)
        if rid not in SINTER_RATE_SPECS:
            raise ValueError(f"Unsupported Sinter rate_id={rid}; valid={SINTER_ALL_RATES}")
        return rid
    key = str(rate).strip().upper()
    if key.isdigit():
        return resolve_rate_id(int(key))
    if key not in SINTER_RATE_NAME_TO_ID:
        raise ValueError(
            f"Unsupported Sinter rate name {rate!r}; valid={sorted(SINTER_RATE_NAME_TO_ID)}"
        )
    return SINTER_RATE_NAME_TO_ID[key]


def sinter_rate_spec(rate_id: int) -> SinterRateSpec:
    """Return the validated :class:`SinterRateSpec` for ``rate_id``."""
    rid = int(rate_id)
    if rid not in SINTER_RATE_SPECS:
        raise ValueError(f"Unsupported Sinter rate_id={rid}; valid={SINTER_ALL_RATES}")
    return SINTER_RATE_SPECS[rid]


def sinter_tile_bytes(rate_id: int) -> int:
    """Return exact Apple10 32-weight row-tile byte size for ``bvt_pair_e4m3_v1``."""
    return sinter_rate_spec(rate_id).tile_bytes


def sinter_sb_bytes(rate_id: int) -> int:
    """Return exact Blackwell ``(N=16, K=128)`` super-block byte size."""
    return sinter_rate_spec(rate_id).sb_bytes


# ---------------------------------------------------------------------------
# 2. Exact Static Permutations & Orthonormal FWHT128 / FWHT512
# ---------------------------------------------------------------------------

K32_PERM: Final[np.ndarray] = np.array(
    [
        0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15,
        20, 21, 28, 29, 16, 17, 24, 25, 22, 23, 30, 31, 18, 19, 26, 27,
    ],
    dtype=np.int64,
)

QMMA_LANE128_TO_H128: Final[np.ndarray] = np.array(
    [
        ks * 32 + (int(K32_PERM[t * 4 + j]) if half == 0 else int(K32_PERM[16 + t * 4 + j]))
        for t in range(4)
        for ks in range(4)
        for half in range(2)
        for j in range(4)
    ],
    dtype=np.int64,
)

QMMA_H128_TO_LANE128: Final[np.ndarray] = np.argsort(QMMA_LANE128_TO_H128).astype(np.int64)

QMMA_LANE128_TO_K32: Final[np.ndarray] = np.array(
    [
        ks * 32 + half * 16 + t * 4 + j
        for t in range(4)
        for ks in range(4)
        for half in range(2)
        for j in range(4)
    ],
    dtype=np.int64,
)

QMMA_K32_TO_LANE128: Final[np.ndarray] = np.argsort(QMMA_LANE128_TO_K32).astype(np.int64)


def fwht128_np(x: np.ndarray) -> np.ndarray:
    """Orthonormal 128-point Walsh-Hadamard transform along the last dimension."""
    arr = np.asarray(x, dtype=np.float32)
    orig = arr.shape
    if arr.ndim == 0 or orig[-1] <= 0 or (orig[-1] % 128) != 0:
        raise ValueError(f"fwht128_np requires last dimension to be a positive multiple of 128; got {orig}")
    y = np.ascontiguousarray(arr).reshape(-1, orig[-1] // 128, 128)
    for step in (1, 2, 4, 8, 16, 32, 64):
        y = y.reshape(-1, 128 // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2)
    return np.ascontiguousarray(y.reshape(orig) * np.float32(1.0 / math.sqrt(128.0)))


def fwht512_np(x: np.ndarray) -> np.ndarray:
    """Orthonormal 512-point Walsh-Hadamard transform along the last dimension."""
    arr = np.asarray(x, dtype=np.float32)
    orig = arr.shape
    if arr.ndim == 0 or orig[-1] <= 0 or (orig[-1] % 512) != 0:
        raise ValueError(f"fwht512_np requires last dimension to be a positive multiple of 512; got {orig}")
    y = np.ascontiguousarray(arr).reshape(-1, orig[-1] // 512, 512)
    for step in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        y = y.reshape(-1, 512 // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2)
    return np.ascontiguousarray(y.reshape(orig) * np.float32(1.0 / math.sqrt(512.0)))


def fuse_w2_h512_left_np(w2: np.ndarray) -> np.ndarray:
    """Pre-fuse orthonormal H512 onto the output rows of ``W2``: ``W2_rot = H512 @ W2``."""
    arr = np.asarray(w2, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or (arr.shape[0] % 512) != 0:
        raise ValueError(f"Expected 2D W2 [H, I] with H % 512 == 0, got shape {arr.shape}")
    return np.ascontiguousarray(fwht512_np(np.ascontiguousarray(arr.T)).T)


def permute_h128_to_lane128_np(w_rot: np.ndarray) -> np.ndarray:
    """Permute each 128-element column block from natural H128 order to ``QMMA_LANE128_TO_H128``."""
    arr = np.asarray(w_rot)
    orig = arr.shape
    if arr.ndim == 0 or orig[-1] <= 0 or (orig[-1] % 128) != 0:
        raise ValueError(f"Expected last dim positive multiple of 128, got {orig}")
    out = arr.reshape(*orig[:-1], orig[-1] // 128, 128)[..., QMMA_LANE128_TO_H128]
    return np.ascontiguousarray(out.reshape(orig))


def unpermute_lane128_to_h128_np(w_lane: np.ndarray) -> np.ndarray:
    """Invert ``permute_h128_to_lane128_np`` back to natural H128 order."""
    arr = np.asarray(w_lane)
    orig = arr.shape
    if arr.ndim == 0 or orig[-1] <= 0 or (orig[-1] % 128) != 0:
        raise ValueError(f"Expected last dim positive multiple of 128, got {orig}")
    out = arr.reshape(*orig[:-1], orig[-1] // 128, 128)[..., QMMA_H128_TO_LANE128]
    return np.ascontiguousarray(out.reshape(orig))


def unpermute_lane128_to_k32_np(w_lane: np.ndarray) -> np.ndarray:
    """Convert ``QMMA_LANE128_TO_H128`` order to ``K32_PERM`` order."""
    arr = np.asarray(w_lane)
    orig = arr.shape
    if arr.ndim == 0 or orig[-1] <= 0 or (orig[-1] % 128) != 0:
        raise ValueError(f"Expected last dim positive multiple of 128, got {orig}")
    out = arr.reshape(*orig[:-1], orig[-1] // 128, 128)[..., QMMA_K32_TO_LANE128]
    return np.ascontiguousarray(out.reshape(orig))


# ---------------------------------------------------------------------------
# 3. OCP FP8 E4M3 Helpers, Canonical PAIR8K LUT & Pre-Expanded Apple10 LUTs
# ---------------------------------------------------------------------------


def _erfinv_f64(y: float) -> float:
    """Pure-stdlib float64 inverse error function via Winitzki init + Newton-Raphson."""
    if not (-1.0 < y < 1.0):
        raise ValueError(f"erfinv domain is (-1, 1), got {y}")
    if y == 0.0:
        return 0.0
    sign = -1.0 if y < 0.0 else 1.0
    ay = abs(y)
    a = 0.147
    ln1my2 = math.log(1.0 - ay * ay)
    t1 = 2.0 / (math.pi * a) + 0.5 * ln1my2
    x = sign * math.sqrt(max(0.0, math.sqrt(t1 * t1 - ln1my2 / a) - t1))
    c = 2.0 / math.sqrt(math.pi)
    for _ in range(10):
        err = math.erf(x) - y
        if err == 0.0:
            break
        dx = err / (c * math.exp(-x * x))
        x -= dx
        if abs(dx) <= 1e-16 * max(1.0, abs(x)):
            break
    return x


def _all_pos_e4m3() -> tuple[np.ndarray, np.ndarray]:
    """All 127 finite non-negative OCP FP8 E4M3 magnitudes and byte codes (zero NaNs)."""
    vals: list[float] = []
    codes: list[int] = []
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        v = (man / 8.0) * (2.0**-6) if exp == 0 else (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
        codes.append(code)
    return np.array(vals, dtype=np.float64), np.array(codes, dtype=np.uint8)


_E4M3_DECODE_TABLE_F32: Final[np.ndarray] = np.array(
    [
        math.nan
        if (code & 0x7F) == 0x7F
        else (
            (-1.0 if (code & 0x80) else 1.0)
            * (
                ((code & 0x7) / 8.0) * (2.0**-6)
                if ((code >> 3) & 0xF) == 0
                else (1.0 + (code & 0x7) / 8.0) * (2.0 ** (((code >> 3) & 0xF) - 7))
            )
        )
        for code in range(256)
    ],
    dtype=np.float32,
)


def decode_e4m3_u8_to_f32(codes_u8: np.ndarray) -> np.ndarray:
    """Decode OCP FP8 E4M3 uint8 bytes to FP32 (``0x7F``/``0xFF`` map to NaN)."""
    u8 = np.asarray(codes_u8, dtype=np.uint8)
    return _E4M3_DECODE_TABLE_F32[u8]


def validate_codebook_lut_u16(lut_u16: np.ndarray) -> np.ndarray:
    """Fail-closed validation for a ``bvt_pair_e4m3_v1`` codebook LUT.

    Requires 1D ``[entries]`` or 2D ``[num_luts, entries]`` ``uint16`` array with
    power-of-two ``entries in [16, 16384]`` and zero OCP FP8 E4M3 NaN/Inf bytes
    (``0x7F`` or ``0xFF``) in either the low or high byte.
    """
    arr = np.ascontiguousarray(lut_u16)
    if arr.dtype != np.uint16 or arr.ndim not in (1, 2):
        raise ValueError(
            f"codebook_lut_u16 must be 1D or 2D uint16; got dtype={arr.dtype}, shape={arr.shape}"
        )
    lut_entries = int(arr.shape[-1])
    if lut_entries < 16 or lut_entries > 16384 or (lut_entries & (lut_entries - 1)) != 0:
        raise ValueError(
            f"codebook_lut_u16 entries must be a power of 2 in [16, 16384]; got {lut_entries}"
        )
    if arr.ndim == 2 and int(arr.shape[0]) < 1:
        raise ValueError(f"codebook_lut_u16 num_luts must be >= 1; got {arr.shape[0]}")
    lo = arr & np.uint16(0xFF)
    hi = (arr >> np.uint16(8)) & np.uint16(0xFF)
    if bool(
        ((lo & np.uint16(0x7F)) == np.uint16(0x7F)).any()
        or ((hi & np.uint16(0x7F)) == np.uint16(0x7F)).any()
    ):
        raise ValueError(
            "codebook_lut_u16 contains forbidden OCP FP8 E4M3 NaN/Inf byte (0x7F or 0xFF)"
        )
    return arr


def decode_lut_u16_to_f32(lut_u16: np.ndarray) -> np.ndarray:
    """Validate and decode a packed ``uint16`` E4M3-pair LUT to ``float32[..., entries, 2]``."""
    arr = validate_codebook_lut_u16(lut_u16)
    lo = (arr & np.uint16(0xFF)).astype(np.uint8)
    hi = ((arr >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
    out = np.empty((*arr.shape, 2), dtype=np.float32)
    out[..., 0] = _E4M3_DECODE_TABLE_F32[lo]
    out[..., 1] = _E4M3_DECODE_TABLE_F32[hi]
    return out


def build_canonical_pair8k_table() -> tuple[np.ndarray, np.ndarray]:
    """Build the deterministic 4,096-entry E4M3 x E4M3 pair table ``(uint16[4096], float32[4096, 2])``.

    Pure NumPy + stdlib Newton ``erfinv`` (zero PyTorch/SciPy dependency).
    """
    e4m3_vals, e4m3_codes = _all_pos_e4m3()
    i = np.arange(128, dtype=np.float64)
    u = (i + 0.5) / 128.0
    q = np.array([math.sqrt(2.0) * _erfinv_f64(float(ui)) for ui in u], dtype=np.float64)
    q = q / np.sqrt(np.mean(q**2)) * 2.2
    idx = np.argmin(np.abs(e4m3_vals[None, :] - q[:, None]), axis=1)
    pal_f32 = e4m3_vals[idx].astype(np.float32)
    pal_u8 = e4m3_codes[idx].astype(np.uint8)

    s12 = np.arange(4096, dtype=np.uint32)
    h12 = (
        (s12.astype(np.uint64) * np.uint64(BVT32_KMIX) + np.uint64(BVT32_KADD))
        & np.uint64(0xFFFFFFFF)
    ).astype(np.uint32)
    b0 = (h12 >> np.uint32(16)) & np.uint32(0xFF)
    b1 = (h12 >> np.uint32(24)) & np.uint32(0xFF)
    m0, s0 = b0 & 0x7F, (b0 >> 7).astype(np.uint8)
    m1, s1 = b1 & 0x7F, (b1 >> 7).astype(np.uint8)

    c0 = (pal_u8[m0] | (s0 << 7)).astype(np.uint16)
    c1 = (pal_u8[m1] | (s1 << 7)).astype(np.uint16)
    pair_u16 = validate_codebook_lut_u16((c0 | (c1 << np.uint16(8))).astype(np.uint16))

    pair_f32 = np.empty((4096, 2), dtype=np.float32)
    pair_f32[:, 0] = np.where(s0 != 0, -pal_f32[m0], pal_f32[m0])
    pair_f32[:, 1] = np.where(s1 != 0, -pal_f32[m1], pal_f32[m1])
    return pair_u16, pair_f32


def build_canonical_pair8k_lut() -> np.ndarray:
    """Build and validate the canonical 4,096 x ``uint16`` E4M3 PAIR8K LUT."""
    pair_u16, _ = build_canonical_pair8k_table()
    return pair_u16


def expand_lut_to_half2(lut_u16: np.ndarray) -> np.ndarray:
    """Expand a validated ``uint16`` E4M3 pair LUT to lossless Apple10 ``float16[..., entries, 2]``."""
    return np.ascontiguousarray(decode_lut_u16_to_f32(lut_u16).astype(np.float16))


def quantize_lut_to_int8(lut_u16: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize a validated ``uint16`` E4M3 pair LUT to symmetric ``int8[..., entries, 2]`` + ``lut_scale``.

    Achieves > 43 dB SQNR on canonical PAIR8K for 2x-throughput Apple10 INT8 NAX staging.
    """
    vals = decode_lut_u16_to_f32(lut_u16)
    max_abs = float(np.max(np.abs(vals)))
    if max_abs == 0.0:
        return np.zeros(vals.shape, dtype=np.int8), 1.0
    lut_scale = max_abs / 127.0
    q_i8 = np.clip(np.rint(vals / lut_scale), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q_i8), float(lut_scale)


PAIR8K_U16, PAIR8K_F32 = build_canonical_pair8k_table()
PAIR8K_LUT_SHA256: Final[str] = hashlib.sha256(PAIR8K_U16.astype("<u2", copy=False).tobytes()).hexdigest()
PAIR8K_RMS: Final[float] = float(np.sqrt(np.mean(PAIR8K_F32**2)))

if PAIR8K_LUT_SHA256 != CANONICAL_PAIR8K_LUT_SHA256:  # pragma: no cover - invariant guard
    raise RuntimeError(
        f"Canonical PAIR8K LUT SHA-256 mismatch: {PAIR8K_LUT_SHA256} != {CANONICAL_PAIR8K_LUT_SHA256}"
    )


def expand_window_lut_f32(
    lut_u16: np.ndarray | None,
    L: int,
    *,
    lut_mode: int = SINTER_LUT_PAIR8K,
    lut_base: int = 0,
) -> np.ndarray:
    """Expand a packed ``uint16`` LUT into a ``float32[2^L, 2]`` BVT v3.3 window lookup table."""
    mode = int(lut_mode)
    if mode not in SINTER_VALID_LUT_MODES:
        raise ValueError(f"Unsupported lut_mode={mode}; valid={sorted(SINTER_VALID_LUT_MODES)}")
    if L < 11 or L > 14:
        raise ValueError(f"Unsupported trellis window width L={L}; expected 11..14")
    if int(lut_base) < 0:
        raise ValueError(f"lut_base must be non-negative, got {lut_base}")
    if lut_u16 is None:
        base_f32 = PAIR8K_F32
    else:
        lut_arr = validate_codebook_lut_u16(lut_u16)
        if lut_arr.ndim == 2:
            lut_arr = lut_arr.reshape(-1)
        base_f32 = decode_lut_u16_to_f32(lut_arr)

    n = 1 << int(L)
    win = np.arange(n, dtype=np.uint32)
    if mode == SINTER_LUT_PAIR8K:
        idx = win & np.uint32(0xFFF)
        if base_f32.shape[0] < int(idx.max()) + 1:
            raise ValueError(
                f"PAIR8K LUT requires at least {int(idx.max()) + 1} entries, got {base_f32.shape[0]}"
            )
        out = base_f32[idx].copy()
    else:
        idx = np.uint32(int(lut_base)) + (win & np.uint32(0x7FF))
        if base_f32.shape[0] < int(idx.max()) + 1:
            raise ValueError(
                f"HYB4K/DUAL4K LUT requires at least {int(idx.max()) + 1} entries, got {base_f32.shape[0]}"
            )
        out = base_f32[idx].copy()
        if L >= 12:
            swap = ((win >> np.uint32(11)) & np.uint32(1)) != 0
            out[swap] = out[swap][:, ::-1]

    if L == 13:
        flip = ((win >> np.uint32(12)) & np.uint32(1)) != 0
        out[flip, 0] = -out[flip, 0]
        out[flip, 1] = -out[flip, 1]
    elif L == 14:
        f0 = ((win >> np.uint32(12)) & np.uint32(1)) != 0
        f1 = ((win >> np.uint32(13)) & np.uint32(1)) != 0
        out[f0, 0] = -out[f0, 0]
        out[f1, 1] = -out[f1, 1]
    return np.ascontiguousarray(out, dtype=np.float32)


def expand_window_lut_i8(
    lut_i8: np.ndarray,
    L: int,
    *,
    lut_mode: int = SINTER_LUT_PAIR8K,
    lut_base: int = 0,
) -> np.ndarray:
    """Expand an ``int8[entries, 2]`` LUT into an ``int8[2^L, 2]`` BVT v3.3 window lookup table."""
    mode = int(lut_mode)
    if mode not in SINTER_VALID_LUT_MODES:
        raise ValueError(f"Unsupported lut_mode={mode}; valid={sorted(SINTER_VALID_LUT_MODES)}")
    if L < 11 or L > 14:
        raise ValueError(f"Unsupported trellis window width L={L}; expected 11..14")
    if int(lut_base) < 0:
        raise ValueError(f"lut_base must be non-negative, got {lut_base}")
    base = np.asarray(lut_i8, dtype=np.int8)
    if base.ndim == 3:
        base = base.reshape(-1, 2)
    if base.ndim != 2 or base.shape[1] != 2:
        raise ValueError(f"Expected int8 LUT of shape [entries, 2], got {base.shape}")
    n = 1 << int(L)
    win = np.arange(n, dtype=np.uint32)
    if mode == SINTER_LUT_PAIR8K:
        idx = win & np.uint32(0xFFF)
        if base.shape[0] < int(idx.max()) + 1:
            raise ValueError(
                f"PAIR8K int8 LUT requires at least {int(idx.max()) + 1} entries, got {base.shape[0]}"
            )
        out = base[idx].astype(np.int16).copy()
    else:
        idx = np.uint32(int(lut_base)) + (win & np.uint32(0x7FF))
        if base.shape[0] < int(idx.max()) + 1:
            raise ValueError(
                f"HYB4K/DUAL4K int8 LUT requires at least {int(idx.max()) + 1} entries, got {base.shape[0]}"
            )
        out = base[idx].astype(np.int16).copy()
        if L >= 12:
            swap = ((win >> np.uint32(11)) & np.uint32(1)) != 0
            out[swap] = out[swap][:, ::-1]
    if L == 13:
        flip = ((win >> np.uint32(12)) & np.uint32(1)) != 0
        out[flip] = -out[flip]
    elif L == 14:
        f0 = ((win >> np.uint32(12)) & np.uint32(1)) != 0
        f1 = ((win >> np.uint32(13)) & np.uint32(1)) != 0
        out[f0, 0] = -out[f0, 0]
        out[f1, 1] = -out[f1, 1]
    return np.ascontiguousarray(np.clip(out, -127, 127).astype(np.int8))


# ---------------------------------------------------------------------------
# 4. Bit-Exact Circular Bitstream Packer & Unpacker (BVT v3.3 bvt_pair_e4m3_v1)
# ---------------------------------------------------------------------------


def _pack_single_plane_v_steps_to_words(v_steps: np.ndarray, sp: SinterRateSpec) -> np.ndarray:
    v = np.asarray(v_steps, dtype=np.uint64)
    if v.ndim == 0 or v.shape[-1] != 16:
        raise ValueError(f"Expected single-plane v_steps[..., 16], got shape {v.shape}")
    lead = v.shape[:-1]
    total_bits = 16 * sp.k_step
    k = sp.k_step
    s_bits = sp.S_bits
    mask = np.uint64((1 << k) - 1)
    words = np.zeros((*lead, 4), dtype=np.uint32)

    for t in range(16):
        val = v[..., t] & mask
        bit_pos = (t * k + s_bits) % total_bits
        if bit_pos + k <= total_bits:
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            words[..., w_idx] |= ((val << np.uint64(b_off)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            if b_off + k > 32:
                words[..., w_idx + 1] |= (val >> np.uint64(32 - b_off)).astype(np.uint32)
        else:
            n_lo = total_bits - bit_pos
            lo_val = val & np.uint64((1 << n_lo) - 1)
            hi_val = val >> np.uint64(n_lo)
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            words[..., w_idx] |= ((lo_val << np.uint64(b_off)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            if b_off + n_lo > 32:
                words[..., w_idx + 1] |= (lo_val >> np.uint64(32 - b_off)).astype(np.uint32)
            words[..., 0] |= (hi_val & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return words


def pack_v_steps_to_tile_words(v_steps: np.ndarray, rate_id: int) -> np.ndarray:
    """Pack step symbols into ``uint32`` circular tile words.

    - Single-plane rates: ``v_steps[..., 16]`` -> ``uint32[..., 4]``
    - Dual-plane rates: ``v_steps[..., 2, 16]`` -> ``uint32[..., 2, 4]``
    """
    sp = sinter_rate_spec(rate_id)
    v = np.asarray(v_steps)
    if sp.is_dual2:
        if v.ndim < 2 or v.shape[-2:] != (2, 16):
            raise ValueError(
                f"Dual-plane rate {sp.name} expects v_steps[..., 2, 16], got shape {v.shape}"
            )
        w_hi = _pack_single_plane_v_steps_to_words(v[..., 0, :], sinter_rate_spec(sp.hi_rate))
        w_lo = _pack_single_plane_v_steps_to_words(v[..., 1, :], sinter_rate_spec(sp.lo_rate))
        return np.ascontiguousarray(np.stack([w_hi, w_lo], axis=-2))
    return _pack_single_plane_v_steps_to_words(v, sp)


def _words_to_tile_bytes(words_u32: np.ndarray, tile_bytes: int) -> np.ndarray:
    w = np.ascontiguousarray(words_u32, dtype="<u4")
    if w.ndim == 0 or w.shape[-1] != 4:
        raise ValueError(f"Expected words[..., 4], got shape {w.shape}")
    raw = w.view(np.uint8).reshape(*w.shape[:-1], 16)
    return np.ascontiguousarray(raw[..., :tile_bytes])


def _tile_bytes_to_words(tile_bytes_arr: np.ndarray, tile_bytes: int) -> np.ndarray:
    tb = np.ascontiguousarray(tile_bytes_arr, dtype=np.uint8)
    if tb.ndim == 0 or tb.shape[-1] != tile_bytes:
        raise ValueError(f"Expected tile bytes[..., {tile_bytes}], got shape {tb.shape}")
    padded = np.zeros((*tb.shape[:-1], 16), dtype=np.uint8)
    padded[..., :tile_bytes] = tb
    return np.ascontiguousarray(padded.view("<u4").reshape(*tb.shape[:-1], 4).astype(np.uint32, copy=False))


def pack_v_steps_to_tile_bytes(v_steps: np.ndarray, rate_id: int) -> np.ndarray:
    """Pack circular trellis step symbols into Apple10 Sinter tile bytes ``uint8[..., tile_bytes]``.

    - Single-plane rates (``R150..R400``): ``v_steps[..., 16]`` -> ``uint8[..., 6..16]``
    - Dual-plane rates (``R500_D2..A1D32_600``): ``v_steps[..., 2, 16]`` -> ``uint8[..., 20..24]``
    """
    sp = sinter_rate_spec(rate_id)
    v = np.asarray(v_steps)
    if sp.is_dual2:
        if v.ndim < 2 or v.shape[-2:] != (2, 16):
            raise ValueError(
                f"Dual-plane rate {sp.name} expects v_steps[..., 2, 16], got shape {v.shape}"
            )
        hi_sp = sinter_rate_spec(sp.hi_rate)
        lo_sp = sinter_rate_spec(sp.lo_rate)
        b_hi = _words_to_tile_bytes(
            _pack_single_plane_v_steps_to_words(v[..., 0, :], hi_sp), hi_sp.tile_bytes
        )
        b_lo = _words_to_tile_bytes(
            _pack_single_plane_v_steps_to_words(v[..., 1, :], lo_sp), lo_sp.tile_bytes
        )
        return np.ascontiguousarray(np.concatenate([b_hi, b_lo], axis=-1))
    words = _pack_single_plane_v_steps_to_words(v, sp)
    return _words_to_tile_bytes(words, sp.tile_bytes)


def _extract_plane_windows(words_u32: np.ndarray, sp: SinterRateSpec) -> np.ndarray:
    """Extract all 16 circular ``L``-bit windows per ``bvt_pair_e4m3_v1`` wire ABI."""
    w = np.asarray(words_u32, dtype=np.uint64)
    lead = w.shape[:-1]
    total_bits = 16 * sp.k_step
    k = sp.k_step
    L = sp.L
    l_mask = np.uint64((1 << L) - 1)
    wins = np.empty((*lead, 16), dtype=np.int64)

    for t in range(16):
        bit_pos = t * k
        w_idx = bit_pos // 32
        b_off = bit_pos % 32
        if bit_pos + L <= total_bits:
            win = w[..., w_idx] >> np.uint64(b_off)
            if b_off + L > 32:
                win = win | (w[..., w_idx + 1] << np.uint64(32 - b_off))
            wins[..., t] = (win & l_mask).astype(np.int64)
        else:
            n_lo = total_bits - bit_pos
            lo = w[..., w_idx] >> np.uint64(b_off)
            if b_off + n_lo > 32:
                lo = lo | (w[..., w_idx + 1] << np.uint64(32 - b_off))
            lo = lo & np.uint64((1 << n_lo) - 1)
            hi = w[..., 0] & np.uint64((1 << (L - n_lo)) - 1)
            wins[..., t] = (lo | (hi << np.uint64(n_lo))).astype(np.int64)
    return wins


def _decode_single_plane_tile_bytes_f32(
    tile_bytes_arr: np.ndarray,
    sp: SinterRateSpec,
    *,
    lut_u16: np.ndarray | None,
    lut_mode: int,
    lut_base: int = 0,
) -> np.ndarray:
    words = _tile_bytes_to_words(tile_bytes_arr, sp.tile_bytes)
    wins = _extract_plane_windows(words, sp)
    lut = expand_window_lut_f32(lut_u16, sp.L, lut_mode=lut_mode, lut_base=lut_base)
    pairs = lut[wins]  # [..., 16, 2]
    return np.ascontiguousarray(pairs.reshape(*words.shape[:-1], 32), dtype=np.float32)


def unpack_tile_bytes_to_f32(
    tile_bytes_arr: np.ndarray,
    rate_id: int,
    *,
    lut_u16: np.ndarray | None = None,
    lut_mode: int = SINTER_LUT_PAIR8K,
) -> np.ndarray:
    """Bit-exact Apple10 Sinter tile decoder (``uint8[..., tile_bytes]`` -> ``float32[..., 32]``).

    Matches the BVT v3.3 (``bvt_pair_e4m3_v1``) wire specification for all 10 rates
    and all 3 LUT modes (``PAIR8K``, ``HYB4K``, ``DUAL4K``).
    """
    sp = sinter_rate_spec(rate_id)
    tb = np.asarray(tile_bytes_arr, dtype=np.uint8)
    if tb.ndim == 0 or tb.shape[-1] != sp.tile_bytes:
        raise ValueError(
            f"Rate {sp.name} expects tile_bytes[..., {sp.tile_bytes}], got shape {tb.shape}"
        )
    if not sp.is_dual2:
        return _decode_single_plane_tile_bytes_f32(
            tb, sp, lut_u16=lut_u16, lut_mode=lut_mode, lut_base=0
        )

    hi_sp = sinter_rate_spec(sp.hi_rate)
    lo_sp = sinter_rate_spec(sp.lo_rate)
    lo_base = 2048 if (sp.rate_id == SINTER_A1D32_600 and int(lut_mode) == SINTER_LUT_DUAL4K) else 0
    hi = _decode_single_plane_tile_bytes_f32(
        tb[..., : hi_sp.tile_bytes], hi_sp, lut_u16=lut_u16, lut_mode=lut_mode, lut_base=0
    )
    lo = _decode_single_plane_tile_bytes_f32(
        tb[..., hi_sp.tile_bytes :], lo_sp, lut_u16=lut_u16, lut_mode=lut_mode, lut_base=lo_base
    )
    lo_scale = np.float32(2.0 ** (-sp.dual_shift))
    return np.ascontiguousarray(hi + lo_scale * lo, dtype=np.float32)


def unpack_tile_bytes_to_i8(
    tile_bytes_arr: np.ndarray,
    rate_id: int,
    *,
    lut_i8: np.ndarray | None = None,
    lut_u16: np.ndarray | None = None,
    lut_mode: int = SINTER_LUT_PAIR8K,
) -> np.ndarray:
    """Bit-exact Apple10 INT8 NAX tile decoder for ``bvt_pair_e4m3_v1``."""
    sp = sinter_rate_spec(rate_id)
    tb = np.asarray(tile_bytes_arr, dtype=np.uint8)
    if tb.ndim == 0 or tb.shape[-1] != sp.tile_bytes:
        raise ValueError(
            f"Rate {sp.name} expects tile_bytes[..., {sp.tile_bytes}], got shape {tb.shape}"
        )
    if lut_i8 is None:
        lut_i8, _ = quantize_lut_to_int8(PAIR8K_U16 if lut_u16 is None else lut_u16)

    def _dec_plane(raw_tb: np.ndarray, p_sp: SinterRateSpec, l_base: int) -> np.ndarray:
        words = _tile_bytes_to_words(raw_tb, p_sp.tile_bytes)
        wins = _extract_plane_windows(words, p_sp)
        lut = expand_window_lut_i8(lut_i8, p_sp.L, lut_mode=lut_mode, lut_base=l_base)
        return np.ascontiguousarray(lut[wins].reshape(*words.shape[:-1], 32), dtype=np.int8)

    if not sp.is_dual2:
        return _dec_plane(tb, sp, 0)

    hi_sp = sinter_rate_spec(sp.hi_rate)
    lo_sp = sinter_rate_spec(sp.lo_rate)
    lo_base = 2048 if (sp.rate_id == SINTER_A1D32_600 and int(lut_mode) == SINTER_LUT_DUAL4K) else 0
    hi = _dec_plane(tb[..., : hi_sp.tile_bytes], hi_sp, 0).astype(np.int32)
    lo = _dec_plane(tb[..., hi_sp.tile_bytes :], lo_sp, lo_base).astype(np.int32)
    shift = int(sp.dual_shift)
    half_rnd = 1 << (shift - 1)
    delta = np.where(lo >= 0, (lo + half_rnd) >> shift, -(((-lo) + half_rnd) >> shift))
    return np.ascontiguousarray(np.clip(hi + delta, -127, 127).astype(np.int8))


# ---------------------------------------------------------------------------
# 5. Bit-Exact Blackwell (N16, K128) Super-Block <-> Apple10 Row-Tile Repacker
# ---------------------------------------------------------------------------


def _pack_single_plane_words_to_bvt_sb(tile_words_u32: np.ndarray, B: int) -> np.ndarray:
    w_u32 = np.asarray(tile_words_u32, dtype=np.uint32)
    if w_u32.ndim != 3 or w_u32.shape[2] != 4:
        raise ValueError(f"Expected tile_words_u32[N, K//32, 4], got shape {w_u32.shape}")
    N, n_blk32, _ = w_u32.shape
    K = n_blk32 * 32
    if N <= 0 or (N % 16) != 0 or K <= 0 or (K % 128) != 0:
        raise ValueError(f"Blackwell SB requires N%16==0 and K%128==0, got {(N, K)}")
    n_n16, n_k128 = N // 16, K // 128
    sb_b = 32 * int(B)

    arr = np.ascontiguousarray(
        w_u32.reshape(n_n16, 2, 8, n_k128, 4, 4).transpose(0, 3, 1, 2, 4, 5)
    ).reshape(n_n16, n_k128, 2, 32, 4)
    a = arr[:, :, 0, :, :]
    b = arr[:, :, 1, :, :]

    out = np.zeros((n_n16, n_k128, sb_b), dtype=np.uint8)
    if B == 12:
        out[:, :, 0:256] = (
            np.stack([a[..., 0], b[..., 0]], axis=-1)
            .astype("<u4")
            .view(np.uint8)
            .reshape(n_n16, n_k128, 256)
        )
        m16 = (a[..., 1] & np.uint32(0xFFFF)) | ((b[..., 1] & np.uint32(0xFFFF)) << np.uint32(16))
        out[:, :, 256:384] = m16.astype("<u4").view(np.uint8).reshape(n_n16, n_k128, 128)
    elif B == 14:
        out[:, :, 0:256] = (
            np.stack([a[..., 0], b[..., 0]], axis=-1)
            .astype("<u4")
            .view(np.uint8)
            .reshape(n_n16, n_k128, 256)
        )
        m16 = (a[..., 1] & np.uint32(0xFFFF)) | ((b[..., 1] & np.uint32(0xFFFF)) << np.uint32(16))
        out[:, :, 256:384] = m16.astype("<u4").view(np.uint8).reshape(n_n16, n_k128, 128)
        h8 = ((a[..., 1] >> np.uint32(16)) & np.uint32(0xFF)) | (
            ((b[..., 1] >> np.uint32(16)) & np.uint32(0xFF)) << np.uint32(8)
        )
        out[:, :, 384:448] = h8.astype("<u2").view(np.uint8).reshape(n_n16, n_k128, 64)
    else:
        out[:, :, 0:512] = (
            np.stack([a[..., 0], a[..., 1], b[..., 0], b[..., 1]], axis=-1)
            .astype("<u4")
            .view(np.uint8)
            .reshape(n_n16, n_k128, 512)
        )
        if B == 16:
            pass
        elif B == 18:
            e8 = (a[..., 2] & np.uint32(0xFF)) | ((b[..., 2] & np.uint32(0xFF)) << np.uint32(8))
            out[:, :, 512:576] = e8.astype("<u2").view(np.uint8).reshape(n_n16, n_k128, 64)
        elif B == 20:
            e16 = (a[..., 2] & np.uint32(0xFFFF)) | (
                (b[..., 2] & np.uint32(0xFFFF)) << np.uint32(16)
            )
            out[:, :, 512:640] = e16.astype("<u4").view(np.uint8).reshape(n_n16, n_k128, 128)
        elif B == 22:
            e16 = (a[..., 2] & np.uint32(0xFFFF)) | (
                (b[..., 2] & np.uint32(0xFFFF)) << np.uint32(16)
            )
            e8 = ((a[..., 2] >> np.uint32(16)) & np.uint32(0xFF)) | (
                ((b[..., 2] >> np.uint32(16)) & np.uint32(0xFF)) << np.uint32(8)
            )
            out[:, :, 512:640] = e16.astype("<u4").view(np.uint8).reshape(n_n16, n_k128, 128)
            out[:, :, 640:704] = e8.astype("<u2").view(np.uint8).reshape(n_n16, n_k128, 64)
        elif B == 24:
            out[:, :, 512:768] = (
                np.stack([a[..., 2], b[..., 2]], axis=-1)
                .astype("<u4")
                .view(np.uint8)
                .reshape(n_n16, n_k128, 256)
            )
        elif B == 28:
            out[:, :, 512:768] = (
                np.stack([a[..., 2], b[..., 2]], axis=-1)
                .astype("<u4")
                .view(np.uint8)
                .reshape(n_n16, n_k128, 256)
            )
            h16 = (a[..., 3] & np.uint32(0xFFFF)) | (
                (b[..., 3] & np.uint32(0xFFFF)) << np.uint32(16)
            )
            out[:, :, 768:896] = h16.astype("<u4").view(np.uint8).reshape(n_n16, n_k128, 128)
        elif B == 32:
            out[:, :, 512:1024] = (
                np.stack([a[..., 2], a[..., 3], b[..., 2], b[..., 3]], axis=-1)
                .astype("<u4")
                .view(np.uint8)
                .reshape(n_n16, n_k128, 512)
            )
        else:
            raise ValueError(f"Unsupported BVT lane byte width B={B}")
    return np.ascontiguousarray(out.reshape(-1))


def _unpack_single_plane_bvt_sb_to_words(
    codes_sb: np.ndarray, B: int, N: int, K: int
) -> np.ndarray:
    if N <= 0 or (N % 16) != 0 or K <= 0 or (K % 128) != 0:
        raise ValueError(f"Blackwell SB requires N%16==0 and K%128==0, got {(N, K)}")
    n_n16, n_k128 = N // 16, K // 128
    sb_b = 32 * int(B)
    raw = np.ascontiguousarray(codes_sb, dtype=np.uint8)
    expected = n_n16 * n_k128 * sb_b
    if raw.size != expected:
        raise ValueError(f"Expected {expected} SB bytes for {(N, K)} B={B}, got {raw.size}")
    sb = raw.reshape(n_n16, n_k128, sb_b)

    a = np.zeros((n_n16, n_k128, 32, 4), dtype=np.uint32)
    b = np.zeros((n_n16, n_k128, 32, 4), dtype=np.uint32)
    if B == 12:
        v0 = sb[:, :, 0:256].view("<u4").reshape(n_n16, n_k128, 32, 2)
        m16 = sb[:, :, 256:384].view("<u4").reshape(n_n16, n_k128, 32)
        a[..., 0], b[..., 0] = v0[..., 0], v0[..., 1]
        a[..., 1] = m16 & np.uint32(0xFFFF)
        b[..., 1] = m16 >> np.uint32(16)
    elif B == 14:
        v0 = sb[:, :, 0:256].view("<u4").reshape(n_n16, n_k128, 32, 2)
        m16 = sb[:, :, 256:384].view("<u4").reshape(n_n16, n_k128, 32)
        h8 = sb[:, :, 384:448].view("<u2").reshape(n_n16, n_k128, 32).astype(np.uint32)
        a[..., 0], b[..., 0] = v0[..., 0], v0[..., 1]
        a[..., 1] = (m16 & np.uint32(0xFFFF)) | ((h8 & np.uint32(0xFF)) << np.uint32(16))
        b[..., 1] = (m16 >> np.uint32(16)) | (((h8 >> np.uint32(8)) & np.uint32(0xFF)) << np.uint32(16))
    else:
        v0 = sb[:, :, 0:512].view("<u4").reshape(n_n16, n_k128, 32, 4)
        a[..., 0], a[..., 1], b[..., 0], b[..., 1] = v0[..., 0], v0[..., 1], v0[..., 2], v0[..., 3]
        if B == 16:
            pass
        elif B == 18:
            e8 = sb[:, :, 512:576].view("<u2").reshape(n_n16, n_k128, 32).astype(np.uint32)
            a[..., 2] = e8 & np.uint32(0xFF)
            b[..., 2] = (e8 >> np.uint32(8)) & np.uint32(0xFF)
        elif B == 20:
            e16 = sb[:, :, 512:640].view("<u4").reshape(n_n16, n_k128, 32)
            a[..., 2] = e16 & np.uint32(0xFFFF)
            b[..., 2] = e16 >> np.uint32(16)
        elif B == 22:
            e16 = sb[:, :, 512:640].view("<u4").reshape(n_n16, n_k128, 32)
            e8 = sb[:, :, 640:704].view("<u2").reshape(n_n16, n_k128, 32).astype(np.uint32)
            a[..., 2] = (e16 & np.uint32(0xFFFF)) | ((e8 & np.uint32(0xFF)) << np.uint32(16))
            b[..., 2] = (e16 >> np.uint32(16)) | (((e8 >> np.uint32(8)) & np.uint32(0xFF)) << np.uint32(16))
        elif B == 24:
            v1 = sb[:, :, 512:768].view("<u4").reshape(n_n16, n_k128, 32, 2)
            a[..., 2], b[..., 2] = v1[..., 0], v1[..., 1]
        elif B == 28:
            v1 = sb[:, :, 512:768].view("<u4").reshape(n_n16, n_k128, 32, 2)
            h16 = sb[:, :, 768:896].view("<u4").reshape(n_n16, n_k128, 32)
            a[..., 2], b[..., 2] = v1[..., 0], v1[..., 1]
            a[..., 3] = h16 & np.uint32(0xFFFF)
            b[..., 3] = h16 >> np.uint32(16)
        elif B == 32:
            v1 = sb[:, :, 512:1024].view("<u4").reshape(n_n16, n_k128, 32, 4)
            a[..., 2], a[..., 3], b[..., 2], b[..., 3] = v1[..., 0], v1[..., 1], v1[..., 2], v1[..., 3]
        else:
            raise ValueError(f"Unsupported BVT lane byte width B={B}")

    ab = np.stack([a, b], axis=2).reshape(n_n16, n_k128, 2, 8, 4, 4)
    return np.ascontiguousarray(ab.transpose(0, 2, 3, 1, 4, 5)).reshape(N, K // 32, 4)


def repack_bvt_sb_to_sinter_tiles(
    codes_sb: np.ndarray,
    rate_id: int,
    N: int,
    K: int,
) -> np.ndarray:
    """Bit-exact Blackwell ``(N16, K128)`` super-block -> Apple10 coalesced row-tile converter.

    Returns ``uint8[N, K // 32, tile_bytes]`` with 0.0 max diff across all 10 Sinter rates.
    """
    sp = sinter_rate_spec(rate_id)
    if N <= 0 or (N % 16) != 0 or K <= 0 or (K % 128) != 0:
        raise ValueError(f"Expected N%16==0 and K%128==0, got {(N, K)}")
    raw = np.ascontiguousarray(codes_sb, dtype=np.uint8)
    n_sb = (N // 16) * (K // 128)
    expected = n_sb * sp.sb_bytes
    if raw.size != expected:
        raise ValueError(
            f"Expected {expected} bytes for {sp.name} {(N, K)}, got {raw.size}"
        )
    if not sp.is_dual2:
        tw = _unpack_single_plane_bvt_sb_to_words(raw, sp.B, N, K)
        return _words_to_tile_bytes(tw, sp.tile_bytes)

    hi_sp = sinter_rate_spec(sp.hi_rate)
    lo_sp = sinter_rate_spec(sp.lo_rate)
    sb_all = raw.reshape(n_sb, hi_sp.sb_bytes + lo_sp.sb_bytes)
    t_hi = repack_bvt_sb_to_sinter_tiles(sb_all[:, : hi_sp.sb_bytes], sp.hi_rate, N, K)
    t_lo = repack_bvt_sb_to_sinter_tiles(sb_all[:, hi_sp.sb_bytes :], sp.lo_rate, N, K)
    return np.ascontiguousarray(np.concatenate([t_hi, t_lo], axis=-1))


def repack_sinter_tiles_to_bvt_sb(
    tiles: np.ndarray,
    rate_id: int,
) -> np.ndarray:
    """Bit-exact Apple10 coalesced row-tile -> Blackwell ``(N16, K128)`` super-block converter.

    Accepts ``uint8[N, K // 32, tile_bytes]`` or ``uint8[N, W_row_bytes]`` and returns
    flat contiguous ``uint8[n_sb * sb_bytes]`` with 0.0 max diff across all 10 Sinter rates.
    """
    sp = sinter_rate_spec(rate_id)
    arr = np.ascontiguousarray(tiles, dtype=np.uint8)
    if arr.ndim == 2:
        N, row_bytes = arr.shape
        if row_bytes <= 0 or (row_bytes % sp.tile_bytes) != 0:
            raise ValueError(
                f"2D tiles row_bytes={row_bytes} must be positive multiple of {sp.tile_bytes}"
            )
        arr = arr.reshape(N, row_bytes // sp.tile_bytes, sp.tile_bytes)
    if arr.ndim != 3 or arr.shape[2] != sp.tile_bytes:
        raise ValueError(
            f"Expected tiles[N, K//32, {sp.tile_bytes}], got shape {arr.shape}"
        )
    N, n_blk32, _ = arr.shape
    K = n_blk32 * 32
    if N <= 0 or (N % 16) != 0 or K <= 0 or (K % 128) != 0:
        raise ValueError(f"Expected N%16==0 and K%128==0, got {(N, K)}")

    if not sp.is_dual2:
        tw = _tile_bytes_to_words(arr, sp.tile_bytes)
        return _pack_single_plane_words_to_bvt_sb(tw, sp.B)

    hi_sp = sinter_rate_spec(sp.hi_rate)
    lo_sp = sinter_rate_spec(sp.lo_rate)
    n_sb = (N // 16) * (K // 128)
    sb_hi = repack_sinter_tiles_to_bvt_sb(arr[..., : hi_sp.tile_bytes], sp.hi_rate).reshape(
        n_sb, hi_sp.sb_bytes
    )
    sb_lo = repack_sinter_tiles_to_bvt_sb(arr[..., hi_sp.tile_bytes :], sp.lo_rate).reshape(
        n_sb, lo_sp.sb_bytes
    )
    return np.ascontiguousarray(np.concatenate([sb_hi, sb_lo], axis=1).reshape(-1))


# ---------------------------------------------------------------------------
# 6. Bit-Exact TP2 <-> TP1 MoE Re-Sharder (W1 along N, W2 along K)
# ---------------------------------------------------------------------------


def _matrix_slab_bytes(N: int, K: int, rate_id: int, layout: str) -> int:
    sp = sinter_rate_spec(rate_id)
    if layout == "sinter_tiles":
        return N * (K // 32) * sp.tile_bytes
    if layout == "bvt_sb":
        return (N // 16) * (K // 128) * sp.sb_bytes
    raise ValueError(f"Unsupported layout={layout!r}; expected 'sinter_tiles' or 'bvt_sb'")


def shard_tp1_w1(
    w1_codes: np.ndarray,
    w1_row_scales: np.ndarray,
    *,
    rate_id: int,
    hidden_in: int,
    inter_full: int,
    gated: bool = True,
    layout: str = "sinter_tiles",
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Bit-exact TP1 -> TP2 split of a single ``W1`` matrix along ``N``."""
    if (inter_full % 2) != 0:
        raise ValueError(f"inter_full={inter_full} must be even for TP2")
    inter_local = inter_full // 2
    if (inter_local % 16) != 0 or (hidden_in % 128) != 0:
        raise ValueError(f"Requires inter_local%16==0 and hidden_in%128==0, got {(inter_local, hidden_in)}")
    fc1_full = 2 * inter_full if gated else inter_full
    sp = sinter_rate_spec(rate_id)
    rs = np.ascontiguousarray(w1_row_scales, dtype=np.float16)
    if rs.shape != (fc1_full,):
        raise ValueError(f"Expected w1_row_scales shape ({fc1_full},), got {rs.shape}")

    raw = np.ascontiguousarray(w1_codes, dtype=np.uint8)
    expected = _matrix_slab_bytes(fc1_full, hidden_in, rate_id, layout)
    if raw.size != expected:
        raise ValueError(f"Expected {expected} bytes for W1, got {raw.size}")

    if layout == "sinter_tiles":
        grid = raw.reshape(fc1_full, hidden_in // 32, sp.tile_bytes)
        r_unit = 1
    else:
        grid = raw.reshape(fc1_full // 16, hidden_in // 128, sp.sb_bytes)
        r_unit = 16

    n_full = inter_full // r_unit
    n_loc = inter_local // r_unit
    if gated:
        g_grid, u_grid = grid[:n_full], grid[n_full:]
        g_rs, u_rs = rs[:inter_full], rs[inter_full:]
        c0 = np.ascontiguousarray(np.concatenate([g_grid[:n_loc], u_grid[:n_loc]], axis=0).reshape(-1))
        c1 = np.ascontiguousarray(np.concatenate([g_grid[n_loc:], u_grid[n_loc:]], axis=0).reshape(-1))
        s0 = np.ascontiguousarray(np.concatenate([g_rs[:inter_local], u_rs[:inter_local]], axis=0))
        s1 = np.ascontiguousarray(np.concatenate([g_rs[inter_local:], u_rs[inter_local:]], axis=0))
        return (c0, s0), (c1, s1)

    c0 = np.ascontiguousarray(grid[:n_loc].reshape(-1))
    c1 = np.ascontiguousarray(grid[n_loc:].reshape(-1))
    s0 = np.ascontiguousarray(rs[:inter_local])
    s1 = np.ascontiguousarray(rs[inter_local:])
    return (c0, s0), (c1, s1)


def unshard_tp2_w1(
    w1_codes_r0: np.ndarray,
    w1_row_scales_r0: np.ndarray,
    w1_codes_r1: np.ndarray,
    w1_row_scales_r1: np.ndarray,
    *,
    rate_id: int,
    hidden_in: int,
    inter_local: int,
    gated: bool = True,
    layout: str = "sinter_tiles",
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact TP2 -> TP1 merge of a single ``W1`` matrix along ``N``."""
    if (inter_local % 16) != 0 or (hidden_in % 128) != 0:
        raise ValueError(f"Requires inter_local%16==0 and hidden_in%128==0, got {(inter_local, hidden_in)}")
    fc1_local = 2 * inter_local if gated else inter_local
    sp = sinter_rate_spec(rate_id)
    rs0 = np.ascontiguousarray(w1_row_scales_r0, dtype=np.float16)
    rs1 = np.ascontiguousarray(w1_row_scales_r1, dtype=np.float16)
    if rs0.shape != (fc1_local,) or rs1.shape != (fc1_local,):
        raise ValueError(f"Expected w1_row_scales shape ({fc1_local},), got {rs0.shape} and {rs1.shape}")

    raw0 = np.ascontiguousarray(w1_codes_r0, dtype=np.uint8)
    raw1 = np.ascontiguousarray(w1_codes_r1, dtype=np.uint8)
    expected = _matrix_slab_bytes(fc1_local, hidden_in, rate_id, layout)
    if raw0.size != expected or raw1.size != expected:
        raise ValueError(f"Expected {expected} bytes per rank for W1, got {raw0.size} and {raw1.size}")

    if layout == "sinter_tiles":
        g0 = raw0.reshape(fc1_local, hidden_in // 32, sp.tile_bytes)
        g1 = raw1.reshape(fc1_local, hidden_in // 32, sp.tile_bytes)
        r_unit = 1
    else:
        g0 = raw0.reshape(fc1_local // 16, hidden_in // 128, sp.sb_bytes)
        g1 = raw1.reshape(fc1_local // 16, hidden_in // 128, sp.sb_bytes)
        r_unit = 16

    n_loc = inter_local // r_unit
    if gated:
        codes = np.ascontiguousarray(
            np.concatenate([g0[:n_loc], g1[:n_loc], g0[n_loc:], g1[n_loc:]], axis=0).reshape(-1)
        )
        scales = np.ascontiguousarray(
            np.concatenate([rs0[:inter_local], rs1[:inter_local], rs0[inter_local:], rs1[inter_local:]], axis=0)
        )
        return codes, scales

    codes = np.ascontiguousarray(np.concatenate([g0, g1], axis=0).reshape(-1))
    scales = np.ascontiguousarray(np.concatenate([rs0, rs1], axis=0))
    return codes, scales


def shard_tp1_w2(
    w2_codes: np.ndarray,
    w2_row_scales: np.ndarray,
    *,
    rate_id: int,
    hidden_out: int,
    inter_full: int,
    layout: str = "sinter_tiles",
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Bit-exact TP1 -> TP2 split of a single ``W2`` matrix along ``K`` (requires ``I_local % 128 == 0``)."""
    if (inter_full % 256) != 0:
        raise ValueError(f"TP2 W2 sharding requires inter_full % 256 == 0 (I_local % 128 == 0), got {inter_full}")
    if (hidden_out % 16) != 0:
        raise ValueError(f"Requires hidden_out % 16 == 0, got {hidden_out}")
    inter_local = inter_full // 2
    sp = sinter_rate_spec(rate_id)
    rs = np.ascontiguousarray(w2_row_scales, dtype=np.float16)
    if rs.shape != (hidden_out,):
        raise ValueError(f"Expected w2_row_scales shape ({hidden_out},), got {rs.shape}")

    raw = np.ascontiguousarray(w2_codes, dtype=np.uint8)
    expected = _matrix_slab_bytes(hidden_out, inter_full, rate_id, layout)
    if raw.size != expected:
        raise ValueError(f"Expected {expected} bytes for W2, got {raw.size}")

    if layout == "sinter_tiles":
        grid = raw.reshape(hidden_out, inter_full // 32, sp.tile_bytes)
        k_loc = inter_local // 32
    else:
        grid = raw.reshape(hidden_out // 16, inter_full // 128, sp.sb_bytes)
        k_loc = inter_local // 128

    c0 = np.ascontiguousarray(grid[:, :k_loc, :].reshape(-1))
    c1 = np.ascontiguousarray(grid[:, k_loc:, :].reshape(-1))
    return (c0, rs.copy()), (c1, rs.copy())


def unshard_tp2_w2(
    w2_codes_r0: np.ndarray,
    w2_row_scales_r0: np.ndarray,
    w2_codes_r1: np.ndarray,
    w2_row_scales_r1: np.ndarray,
    *,
    rate_id: int,
    hidden_out: int,
    inter_local: int,
    layout: str = "sinter_tiles",
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact TP2 -> TP1 merge of a single ``W2`` matrix along ``K`` (requires ``I_local % 128 == 0``)."""
    if (inter_local % 128) != 0:
        raise ValueError(f"TP2 W2 unsharding requires inter_local % 128 == 0, got {inter_local}")
    if (hidden_out % 16) != 0:
        raise ValueError(f"Requires hidden_out % 16 == 0, got {hidden_out}")
    sp = sinter_rate_spec(rate_id)
    rs0 = np.ascontiguousarray(w2_row_scales_r0, dtype=np.float16)
    rs1 = np.ascontiguousarray(w2_row_scales_r1, dtype=np.float16)
    if rs0.shape != (hidden_out,) or rs1.shape != (hidden_out,):
        raise ValueError(f"Expected w2_row_scales shape ({hidden_out},), got {rs0.shape} and {rs1.shape}")
    if not np.array_equal(rs0.view(np.uint16), rs1.view(np.uint16)):
        raise ValueError(
            "Bit-exact W2 TP2->TP1 unsharding requires identical FP16 w2_row_scales across rank 0 and rank 1"
        )

    raw0 = np.ascontiguousarray(w2_codes_r0, dtype=np.uint8)
    raw1 = np.ascontiguousarray(w2_codes_r1, dtype=np.uint8)
    expected = _matrix_slab_bytes(hidden_out, inter_local, rate_id, layout)
    if raw0.size != expected or raw1.size != expected:
        raise ValueError(f"Expected {expected} bytes per rank for W2, got {raw0.size} and {raw1.size}")

    if layout == "sinter_tiles":
        g0 = raw0.reshape(hidden_out, inter_local // 32, sp.tile_bytes)
        g1 = raw1.reshape(hidden_out, inter_local // 32, sp.tile_bytes)
    else:
        g0 = raw0.reshape(hidden_out // 16, inter_local // 128, sp.sb_bytes)
        g1 = raw1.reshape(hidden_out // 16, inter_local // 128, sp.sb_bytes)

    codes = np.ascontiguousarray(np.concatenate([g0, g1], axis=1).reshape(-1))
    return codes, rs0.copy()


def shard_tp1_moe_to_tp2(
    tp1_layer: Mapping[str, np.ndarray],
    *,
    hidden_in: int,
    inter_full: int,
    gated: bool = True,
    layout: str = "sinter_tiles",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Bit-exact TP1 -> TP2 MoE layer sharder for both ``W1`` (split N) and ``W2`` (split K)."""
    if (inter_full % 256) != 0:
        raise ValueError(f"TP2 MoE sharding requires inter_full % 256 == 0 (I_local % 128 == 0), got {inter_full}")
    inter_local = inter_full // 2
    fc1_full = 2 * inter_full if gated else inter_full
    fc1_local = 2 * inter_local if gated else inter_local

    w1_codes = np.ascontiguousarray(tp1_layer["w1_codes"], dtype=np.uint8)
    w1_offs = np.asarray(tp1_layer["w1_expert_offsets"], dtype=np.int64)
    w1_rates = np.asarray(tp1_layer["w1_expert_rates"], dtype=np.uint8)
    w1_scales = np.ascontiguousarray(tp1_layer["w1_row_scales"], dtype=np.float16)

    w2_codes = np.ascontiguousarray(tp1_layer["w2_codes"], dtype=np.uint8)
    w2_offs = np.asarray(tp1_layer["w2_expert_offsets"], dtype=np.int64)
    w2_rates = np.asarray(tp1_layer["w2_expert_rates"], dtype=np.uint8)
    w2_scales = np.ascontiguousarray(tp1_layer["w2_row_scales"], dtype=np.float16)

    if w1_rates.ndim != 1:
        raise ValueError(f"Expected 1D w1_expert_rates, got shape {w1_rates.shape}")
    E = int(w1_rates.shape[0])
    if E <= 0:
        raise ValueError("MoE layer must contain at least one expert (E > 0)")
    if w2_rates.shape != (E,) or w1_offs.shape != (E,) or w2_offs.shape != (E,):
        raise ValueError("Inconsistent expert metadata shapes in TP1 MoE layer")
    if w1_scales.size != E * fc1_full or w2_scales.size != E * hidden_in:
        raise ValueError("Inconsistent row_scales sizes in TP1 MoE layer")
    w1_scales_2d = w1_scales.reshape(E, fc1_full)
    w2_scales_2d = w2_scales.reshape(E, hidden_in)

    r0_w1_slabs: list[np.ndarray] = []
    r1_w1_slabs: list[np.ndarray] = []
    r0_w2_slabs: list[np.ndarray] = []
    r1_w2_slabs: list[np.ndarray] = []
    r0_w1_rs = np.empty((E, fc1_local), dtype=np.float16)
    r1_w1_rs = np.empty((E, fc1_local), dtype=np.float16)
    r0_w2_rs = np.empty((E, hidden_in), dtype=np.float16)
    r1_w2_rs = np.empty((E, hidden_in), dtype=np.float16)
    r0_w1_offs = np.empty((E,), dtype=np.int64)
    r1_w1_offs = np.empty((E,), dtype=np.int64)
    r0_w2_offs = np.empty((E,), dtype=np.int64)
    r1_w2_offs = np.empty((E,), dtype=np.int64)

    cur_w1_0 = cur_w1_1 = cur_w2_0 = cur_w2_1 = 0
    for e in range(E):
        r1 = int(w1_rates[e])
        r2 = int(w2_rates[e])
        n1 = _matrix_slab_bytes(fc1_full, hidden_in, r1, layout)
        n2 = _matrix_slab_bytes(hidden_in, inter_full, r2, layout)
        o1 = int(w1_offs[e])
        o2 = int(w2_offs[e])
        if o1 < 0 or o1 + n1 > w1_codes.size:
            raise ValueError(
                f"Expert {e} w1_expert_offsets={o1} (len {n1}) out of bounds for w1_codes size {w1_codes.size}"
            )
        if o2 < 0 or o2 + n2 > w2_codes.size:
            raise ValueError(
                f"Expert {e} w2_expert_offsets={o2} (len {n2}) out of bounds for w2_codes size {w2_codes.size}"
            )

        (c1_0, s1_0), (c1_1, s1_1) = shard_tp1_w1(
            w1_codes[o1 : o1 + n1],
            w1_scales_2d[e],
            rate_id=r1,
            hidden_in=hidden_in,
            inter_full=inter_full,
            gated=gated,
            layout=layout,
        )
        (c2_0, s2_0), (c2_1, s2_1) = shard_tp1_w2(
            w2_codes[o2 : o2 + n2],
            w2_scales_2d[e],
            rate_id=r2,
            hidden_out=hidden_in,
            inter_full=inter_full,
            layout=layout,
        )

        r0_w1_offs[e] = cur_w1_0
        r1_w1_offs[e] = cur_w1_1
        r0_w2_offs[e] = cur_w2_0
        r1_w2_offs[e] = cur_w2_1
        cur_w1_0 += int(c1_0.nbytes)
        cur_w1_1 += int(c1_1.nbytes)
        cur_w2_0 += int(c2_0.nbytes)
        cur_w2_1 += int(c2_1.nbytes)
        r0_w1_slabs.append(c1_0)
        r1_w1_slabs.append(c1_1)
        r0_w2_slabs.append(c2_0)
        r1_w2_slabs.append(c2_1)
        r0_w1_rs[e] = s1_0
        r1_w1_rs[e] = s1_1
        r0_w2_rs[e] = s2_0
        r1_w2_rs[e] = s2_1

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
    if "codebook_lut_u16" in tp1_layer:
        lut = validate_codebook_lut_u16(tp1_layer["codebook_lut_u16"])
        out0["codebook_lut_u16"] = lut.copy()
        out1["codebook_lut_u16"] = lut.copy()
    return out0, out1


def unshard_tp2_moe_to_tp1(
    rank0_layer: Mapping[str, np.ndarray],
    rank1_layer: Mapping[str, np.ndarray],
    *,
    hidden_in: int,
    inter_local: int,
    gated: bool = True,
    layout: str = "sinter_tiles",
) -> dict[str, np.ndarray]:
    """Bit-exact TP2 -> TP1 MoE layer unsharder for both ``W1`` (concat N) and ``W2`` (concat K)."""
    if (inter_local % 128) != 0:
        raise ValueError(f"TP2 MoE unsharding requires inter_local % 128 == 0, got {inter_local}")
    inter_full = 2 * inter_local
    fc1_local = 2 * inter_local if gated else inter_local
    fc1_full = 2 * inter_full if gated else inter_full

    w1_rates0 = np.asarray(rank0_layer["w1_expert_rates"], dtype=np.uint8)
    w1_rates1 = np.asarray(rank1_layer["w1_expert_rates"], dtype=np.uint8)
    w2_rates0 = np.asarray(rank0_layer["w2_expert_rates"], dtype=np.uint8)
    w2_rates1 = np.asarray(rank1_layer["w2_expert_rates"], dtype=np.uint8)
    if not np.array_equal(w1_rates0, w1_rates1) or not np.array_equal(w2_rates0, w2_rates1):
        raise ValueError("Rank 0 and rank 1 expert rate tables must match for TP2->TP1 unsharding")

    if w1_rates0.ndim != 1:
        raise ValueError(f"Expected 1D w1_expert_rates, got shape {w1_rates0.shape}")
    E = int(w1_rates0.shape[0])
    if E <= 0:
        raise ValueError("MoE layer must contain at least one expert (E > 0)")
    w1_codes0 = np.ascontiguousarray(rank0_layer["w1_codes"], dtype=np.uint8)
    w1_codes1 = np.ascontiguousarray(rank1_layer["w1_codes"], dtype=np.uint8)
    w1_offs0 = np.asarray(rank0_layer["w1_expert_offsets"], dtype=np.int64)
    w1_offs1 = np.asarray(rank1_layer["w1_expert_offsets"], dtype=np.int64)
    w2_codes0 = np.ascontiguousarray(rank0_layer["w2_codes"], dtype=np.uint8)
    w2_codes1 = np.ascontiguousarray(rank1_layer["w2_codes"], dtype=np.uint8)
    w2_offs0 = np.asarray(rank0_layer["w2_expert_offsets"], dtype=np.int64)
    w2_offs1 = np.asarray(rank1_layer["w2_expert_offsets"], dtype=np.int64)
    if (
        w2_rates0.shape != (E,)
        or w1_offs0.shape != (E,)
        or w1_offs1.shape != (E,)
        or w2_offs0.shape != (E,)
        or w2_offs1.shape != (E,)
    ):
        raise ValueError("Inconsistent expert metadata shapes in TP2 MoE layers")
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
        raise ValueError("Inconsistent row_scales sizes in TP2 MoE layers")
    w1_rs0 = w1_rs0_raw.reshape(E, fc1_local)
    w1_rs1 = w1_rs1_raw.reshape(E, fc1_local)
    w2_rs0 = w2_rs0_raw.reshape(E, hidden_in)
    w2_rs1 = w2_rs1_raw.reshape(E, hidden_in)

    w1_slabs: list[np.ndarray] = []
    w2_slabs: list[np.ndarray] = []
    w1_rs_out = np.empty((E, fc1_full), dtype=np.float16)
    w2_rs_out = np.empty((E, hidden_in), dtype=np.float16)
    w1_offs_out = np.empty((E,), dtype=np.int64)
    w2_offs_out = np.empty((E,), dtype=np.int64)

    cur1 = cur2 = 0
    for e in range(E):
        r1 = int(w1_rates0[e])
        r2 = int(w2_rates0[e])
        n1 = _matrix_slab_bytes(fc1_local, hidden_in, r1, layout)
        n2 = _matrix_slab_bytes(hidden_in, inter_local, r2, layout)
        o1_0, o1_1 = int(w1_offs0[e]), int(w1_offs1[e])
        o2_0, o2_1 = int(w2_offs0[e]), int(w2_offs1[e])
        if o1_0 < 0 or o1_0 + n1 > w1_codes0.size or o1_1 < 0 or o1_1 + n1 > w1_codes1.size:
            raise ValueError(f"Expert {e} w1_expert_offsets out of bounds")
        if o2_0 < 0 or o2_0 + n2 > w2_codes0.size or o2_1 < 0 or o2_1 + n2 > w2_codes1.size:
            raise ValueError(f"Expert {e} w2_expert_offsets out of bounds")

        c1, s1 = unshard_tp2_w1(
            w1_codes0[o1_0 : o1_0 + n1],
            w1_rs0[e],
            w1_codes1[o1_1 : o1_1 + n1],
            w1_rs1[e],
            rate_id=r1,
            hidden_in=hidden_in,
            inter_local=inter_local,
            gated=gated,
            layout=layout,
        )
        c2, s2 = unshard_tp2_w2(
            w2_codes0[o2_0 : o2_0 + n2],
            w2_rs0[e],
            w2_codes1[o2_1 : o2_1 + n2],
            w2_rs1[e],
            rate_id=r2,
            hidden_out=hidden_in,
            inter_local=inter_local,
            layout=layout,
        )

        w1_offs_out[e] = cur1
        w2_offs_out[e] = cur2
        cur1 += int(c1.nbytes)
        cur2 += int(c2.nbytes)
        w1_slabs.append(c1)
        w2_slabs.append(c2)
        w1_rs_out[e] = s1
        w2_rs_out[e] = s2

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
    has_lut0 = "codebook_lut_u16" in rank0_layer
    has_lut1 = "codebook_lut_u16" in rank1_layer
    if has_lut0 != has_lut1:
        raise ValueError("codebook_lut_u16 must be present in both rank 0 and rank 1 or neither")
    if has_lut0 and has_lut1:
        lut0 = validate_codebook_lut_u16(rank0_layer["codebook_lut_u16"])
        lut1 = validate_codebook_lut_u16(rank1_layer["codebook_lut_u16"])
        if not np.array_equal(lut0, lut1):
            raise ValueError("Rank 0 and rank 1 codebook_lut_u16 tensors do not match")
        out["codebook_lut_u16"] = lut0.copy()
    return out


__all__ = [
    "BVT32_KADD",
    "BVT32_KMIX",
    "CANONICAL_PAIR8K_LUT_SHA256",
    "K32_PERM",
    "PAIR8K_F32",
    "PAIR8K_LUT_SHA256",
    "PAIR8K_RMS",
    "PAIR8K_U16",
    "QMMA_H128_TO_LANE128",
    "QMMA_K32_TO_LANE128",
    "QMMA_LANE128_TO_H128",
    "QMMA_LANE128_TO_K32",
    "SINTER_A1D32_600",
    "SINTER_ALL_RATES",
    "SINTER_DUAL_PLANE_RATES",
    "SINTER_FULL_MENU",
    "SINTER_LOW_RATE_MENU",
    "SINTER_LUT_DUAL4K",
    "SINTER_LUT_HYB4K",
    "SINTER_LUT_PAIR8K",
    "SINTER_R150",
    "SINTER_R200",
    "SINTER_R250",
    "SINTER_R300",
    "SINTER_R350",
    "SINTER_R400",
    "SINTER_R500_D2",
    "SINTER_R550_D2",
    "SINTER_R600_D2",
    "SINTER_RATE_NAME_TO_ID",
    "SINTER_RATE_SPECS",
    "SINTER_SINGLE_PLANE_RATES",
    "SINTER_STANDARD_MENU",
    "SINTER_VALID_LUT_MODES",
    "SinterRateSpec",
    "build_canonical_pair8k_lut",
    "build_canonical_pair8k_table",
    "decode_e4m3_u8_to_f32",
    "decode_lut_u16_to_f32",
    "expand_lut_to_half2",
    "expand_window_lut_f32",
    "expand_window_lut_i8",
    "fuse_w2_h512_left_np",
    "fwht128_np",
    "fwht512_np",
    "pack_v_steps_to_tile_bytes",
    "pack_v_steps_to_tile_words",
    "permute_h128_to_lane128_np",
    "quantize_lut_to_int8",
    "repack_bvt_sb_to_sinter_tiles",
    "repack_sinter_tiles_to_bvt_sb",
    "resolve_rate_id",
    "shard_tp1_moe_to_tp2",
    "shard_tp1_w1",
    "shard_tp1_w2",
    "sinter_rate_spec",
    "sinter_sb_bytes",
    "sinter_tile_bytes",
    "unpack_tile_bytes_to_f32",
    "unpack_tile_bytes_to_i8",
    "unpermute_lane128_to_h128_np",
    "unpermute_lane128_to_k32_np",
    "unshard_tp2_moe_to_tp1",
    "unshard_tp2_w1",
    "unshard_tp2_w2",
    "validate_codebook_lut_u16",
]
