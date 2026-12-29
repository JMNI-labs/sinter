#!/usr/bin/env python3
"""Self-contained, resumable Nebius Serverless GPU quantizer for tencent/Hy4.1-flash
BF16 -> Sinter v4 R400 (4.00 bpw, bvt_v4_n32k64 / HYB-E4M3 P1_8K_D2).

Zero custom Docker image: inject via Nebius `--inject-file` (< 64 KiB limit) into an
official PyTorch+CUDA devel container (e.g. pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel).

Note: Emits a sharded multi-layer MoE `bvt_manifest.json` (plus `SHA256SUMS.txt`),
which is distinct from single-tensor `SCHEMA_BVT_V4_STANDALONE` used by `sinter verify`.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ABI_VERSION = "bvt_v4_n32k64"
TILE_LAYOUT = "hyb_n32k64"
RATE_ID, RATE_NAME, BPW, K_STEP, S_BITS, S_STATES, WIN_L, RING_D = 7, "R400", 4.0, 8, 8, 256, 16, 64
SIGN_XOR_MODE = "hash_msb_d2"
HYB_HMUL, HYB_HADD, LUT_PERM_MUL, P1_SIGMA = 0x61C86A4D, 0x85EBCA6B, 0xCB622CEC, 16.0
CANONICAL_P1_8K_D2_SHA256 = "40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49"
FP16_MIN, FP16_MAX = np.float32(1e-6), np.float32(65504.0)
MAX_ST_HEADER_BYTES = 100 * 1024 * 1024
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")

V4_K32_PERM = np.array(
    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23,
     8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31], dtype=np.int64
)
V4_K32_PERM_INV = np.argsort(V4_K32_PERM).astype(np.int64)

_E4M3_DECODE_F32 = np.array([
    math.nan if (c & 0x7F) == 0x7F else (
        (-1.0 if (c & 0x80) else 1.0) * (
            ((c & 0x7) / 8.0) * (2.0**-6) if ((c >> 3) & 0xF) == 0
            else (1.0 + (c & 0x7) / 8.0) * (2.0 ** (((c >> 3) & 0xF) - 7))
        )
    ) for c in range(256)
], dtype=np.float32)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


# --- Canonical P1_8K_D2 LUT, FWHT128, and Bit-Exact v4 CPU Decode/Pack ---


def build_canonical_p1_8k_d2_lut() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build and fail-closed verify canonical MUL_0xCB622CEC P1_8K_D2 LUT."""
    pos = _E4M3_DECODE_F32[:127].astype(np.float64)

    def snap(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, 0.0, pos[-1])
        idx = np.clip(np.searchsorted(pos, xc), 0, 126)
        prv = np.maximum(idx - 1, 0)
        return np.where(np.abs(xc - pos[prv]) <= np.abs(pos[idx] - xc), prv, idx).astype(np.uint8)

    n_lut, g = 4096, 1.32471795724474602596
    k = np.arange(1, n_lut + 1, dtype=np.float64)
    u_r = np.clip((0.5 + k / g) % 1.0, 0.5 / n_lut, 1.0 - 0.5 / n_lut)
    u_t = (0.5 + k / (g * g)) % 1.0
    r, th = P1_SIGMA * np.sqrt(-2.0 * np.log(1.0 - u_r)), (math.pi / 2.0) * u_t
    c0, c1 = snap(r * np.sin(th)), snap(r * np.cos(th))
    perm = np.argsort((np.arange(n_lut, dtype=np.uint64) * np.uint64(LUT_PERM_MUL)) & np.uint64(0xFFFFFFFF))
    p0, p1 = c0[perm], c1[perm]
    lut_u16 = np.ascontiguousarray(p0.astype(np.uint16) | (p1.astype(np.uint16) << np.uint16(8)), dtype=np.uint16)

    lo, hi = lut_u16 & np.uint16(0xFF), (lut_u16 >> np.uint16(8)) & np.uint16(0xFF)
    if lut_u16.shape != (4096,) or lut_u16.dtype != np.uint16:
        raise RuntimeError("Invalid P1_8K_D2 LUT shape/dtype")
    if bool(((lo & np.uint16(0x7F)) == np.uint16(0x7F)).any() or ((hi & np.uint16(0x7F)) == np.uint16(0x7F)).any()):
        raise RuntimeError("NaN codepoint found in P1_8K_D2 LUT")
    if bool((lo >= np.uint16(0x80)).any() or (hi >= np.uint16(0x80)).any()):
        raise RuntimeError("Negative codepoint found in P1_8K_D2 LUT")
    sha = hashlib.sha256(np.ascontiguousarray(lut_u16, dtype="<u2").tobytes()).hexdigest()
    if sha != CANONICAL_P1_8K_D2_SHA256:
        raise RuntimeError(f"Canonical P1_8K_D2 SHA-256 mismatch: {sha} != {CANONICAL_P1_8K_D2_SHA256}")

    lut_f32 = np.ascontiguousarray(np.stack((_E4M3_DECODE_F32[p0], _E4M3_DECODE_F32[p1]), axis=-1), dtype=np.float32)
    lut_h2 = np.ascontiguousarray(lut_f32.astype(np.float16))
    if float(np.max(np.abs(lut_h2.astype(np.float32) - lut_f32))) != 0.0:
        raise RuntimeError("FP16 LUT representation is not lossless for E4M3")
    return lut_u16, lut_f32, lut_h2, float(np.sqrt(np.mean(lut_f32.astype(np.float64) ** 2)))


def build_h128_matrix() -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(7):
        H = np.block([[H, H], [H, -H]])
    return np.ascontiguousarray((H / math.sqrt(128.0)).astype(np.float32))


def fwht128_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    orig = arr.shape
    if not orig or orig[-1] % 128 != 0:
        raise ValueError(f"fwht128_np requires last dim divisible by 128, got {orig}")
    y = np.ascontiguousarray(arr).reshape(-1, orig[-1] // 128, 128)
    for step in (1, 2, 4, 8, 16, 32, 64):
        y = y.reshape(-1, 128 // (2 * step), 2, step)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2)
    return np.ascontiguousarray(y.reshape(orig) * np.float32(1.0 / math.sqrt(128.0)))


def decode_r400_windows_f32(wins: np.ndarray, lut_u16: np.ndarray) -> np.ndarray:
    """Bit-exact hash_msb_d2 decoder matching sinter.v4.decode_v4_windows_f32."""
    h = ((np.asarray(wins, dtype=np.uint64) * np.uint64(HYB_HMUL) + np.uint64(HYB_HADD)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    p = lut_u16[(h >> np.uint32(18)) & np.uint32(0xFFF)].astype(np.uint32)
    p = (p ^ (((h >> np.uint32(30)) & np.uint32(1)) << np.uint32(7)) ^ (((h >> np.uint32(31)) & np.uint32(1)) << np.uint32(15))).astype(np.uint16)
    out = np.empty((*p.shape, 2), dtype=np.float32)
    out[..., 0] = _E4M3_DECODE_F32[(p & np.uint16(0xFF)).astype(np.uint8)]
    out[..., 1] = _E4M3_DECODE_F32[(p >> np.uint16(8)).astype(np.uint8)]
    return out


def pack_r400_v_to_superblocks_u32(v_u8: np.ndarray) -> np.ndarray:
    """Bit-exact R400 (k_step=8, s_bits=8, D=64) circular packer (roll+1 == pack_v4_ring_u32)."""
    arr = np.asarray(v_u8, dtype=np.uint8)
    if arr.ndim < 1 or arr.shape[-1] != 64:
        raise ValueError(f"Expected last dim 64 for R400 ring packer, got {arr.shape}")
    return np.ascontiguousarray(np.ascontiguousarray(np.roll(arr, 1, axis=-1)).view("<u4").astype(np.uint32))


def unpack_r400_superblocks_to_f32(sb_u32: np.ndarray, lut_u16: np.ndarray) -> np.ndarray:
    """Bit-exact CPU decoder matching sinter.v4.unpack_v4_superblocks_to_f32 for R400."""
    arr = np.ascontiguousarray(sb_u32, dtype="<u4")
    if arr.ndim != 4 or arr.shape[2:] != (8, 16):
        raise ValueError(f"Expected R400 superblocks shape [n_n32, n_k32, 8, 16], got {arr.shape}")
    n_n32, n_k32 = arr.shape[0], arr.shape[1]
    raw = arr.view(np.uint8).reshape(n_n32, n_k32, 8, 64)
    wins = raw.astype(np.uint32) | (np.roll(raw, -1, axis=-1).astype(np.uint32) << np.uint32(8))
    pairs = decode_r400_windows_f32(wins, lut_u16).reshape(n_n32, n_k32, 8, 4, 4, 8)
    out = pairs.transpose(0, 4, 2, 1, 3, 5).reshape(n_n32 * 32, n_k32, 32)
    return np.ascontiguousarray(out[:, :, V4_K32_PERM_INV].reshape(n_n32 * 32, n_k32 * 32))


def pack_matrix_to_rings_np(W_rot: np.ndarray) -> np.ndarray:
    B, N, K = W_rot.shape
    n_n32, n_k32 = N // 32, K // 32
    x = W_rot.reshape(B, N, n_k32, 32)[:, :, :, V4_K32_PERM].reshape(B, n_n32, 4, 8, n_k32, 4, 8)
    return np.ascontiguousarray(x.transpose(0, 1, 4, 3, 5, 2, 6).reshape(B, n_n32, n_k32, 8, 128))


def unpack_rings_to_matrix_np(rings: np.ndarray) -> np.ndarray:
    B, n_n32, n_k32 = rings.shape[:3]
    x = rings.reshape(B, n_n32, n_k32, 8, 4, 4, 8).transpose(0, 1, 5, 3, 2, 4, 6).reshape(B, n_n32 * 32, n_k32, 32)
    return np.ascontiguousarray(x[:, :, :, V4_K32_PERM_INV].reshape(B, n_n32 * 32, n_k32 * 32))


# --- Inline Portable CUDA R400 (S=256, k_step=8) WAVA Kernel (sm_80..sm_120) ---

CUDA_R400_SOURCE = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;
static constexpr uint32_t H_STEP_32 = (32u << 8) * HYB_HMUL;

__device__ __forceinline__ float2 decode_pair_h2(uint32_t h, const uint32_t* __restrict__ s_lut) {
  uint32_t bits = s_lut[(h >> 18) & 0xFFFu];
  bits ^= (((h & 0x40000000u) >> 15) | (h & 0x80000000u));
  half2 h2 = __halves2half2(__ushort_as_half((unsigned short)(bits & 0xFFFFu)),
                            __ushort_as_half((unsigned short)(bits >> 16)));
  return __half22float2(h2);
}

__device__ __forceinline__ uint32_t swz_idx(uint32_t idx) {
  return idx ^ ((idx >> 5) & 7u);
}

template <bool CHECK_INF>
__device__ __forceinline__ void wava_step_r400(
    const float* __restrict__ dp_cur, float* __restrict__ dp_nxt,
    const uint32_t* __restrict__ s_lut, uint8_t* __restrict__ bp_step,
    float x0, float x1, uint32_t h_lane_off, int lane) {
  float best_c[8];
  uint32_t best_p[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) { best_c[j] = INFINITY; best_p[j] = 0u; }
  for (uint32_t pidx = 0; pidx < 256u; ++pidx) {
    const float prev_c = dp_cur[swz_idx(pidx)];
    if (CHECK_INF && isinf(prev_c)) continue;
    uint32_t h = pidx * HYB_HMUL + HYB_HADD + h_lane_off;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float2 w = decode_pair_h2(h, s_lut);
      float d0 = x0 - w.x, d1 = x1 - w.y;
      float c = fmaf(d1, d1, fmaf(d0, d0, prev_c));
      if (c < best_c[j]) { best_c[j] = c; best_p[j] = pidx; }
      h += H_STEP_32;
    }
  }
  float lane_min = INFINITY;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    int s_next = lane + 32 * j;
    dp_nxt[swz_idx((uint32_t)s_next)] = best_c[j];
    if (bp_step != nullptr) bp_step[s_next] = (uint8_t)best_p[j];
    if (best_c[j] < lane_min) lane_min = best_c[j];
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float other = __shfl_xor_sync(0xFFFFFFFFu, lane_min, off);
    if (other < lane_min) lane_min = other;
  }
  if (isfinite(lane_min)) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t si = swz_idx((uint32_t)(lane + 32 * j));
      if (isfinite(dp_nxt[si])) dp_nxt[si] -= lane_min;
    }
  }
  __syncwarp();
}

// 8 warps/CTA -> 16 KiB LUT + 16 KiB DP + 0.5 KiB best_v = 32.5 KiB <= 48 KiB (2 CTAs/SM).
template <int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 2)
void bvt4_r400_wava_kernel(
    const float* __restrict__ target_raw, const uint32_t* __restrict__ g_lut_h2_u32,
    uint8_t* __restrict__ g_bp_scratch, float* __restrict__ q_raw_out,
    uint8_t* __restrict__ v_out, int* __restrict__ direct_closed_cnt,
    int N_rings, int mode_halo) {
  constexpr int D_PAIRS = 64, S = 256, CTA_THREADS = WARPS_PER_CTA * 32;
  __shared__ __align__(16) uint32_t s_lut[4096];
  __shared__ __align__(16) float s_dp[WARPS_PER_CTA][2][S];
  __shared__ __align__(16) uint8_t s_best_v[WARPS_PER_CTA][D_PAIRS];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 4096; i += CTA_THREADS) s_lut[i] = g_lut_h2_u32[i];
  __syncthreads();

  const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
  const int total_warps = gridDim.x * WARPS_PER_CTA;
  uint8_t* my_bp = g_bp_scratch + (size_t)global_warp * D_PAIRS * S;
  const uint32_t h_lane_off = ((uint32_t)lane << 8) * HYB_HMUL;

  for (int row = global_warp; row < N_rings; row += total_warps) {
    const float* t_row = target_raw + (size_t)row * 128;
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_dp[warp][0][swz_idx((uint32_t)(lane + 32 * j))] = 0.0f;
    __syncwarp();

    int cur = 0;
    const int total_steps = mode_halo ? (16 + D_PAIRS) : (2 * D_PAIRS);
    const int bp_start = total_steps - D_PAIRS;
    for (int st = 0; st < total_steps; ++st) {
      const int p = (mode_halo ? (st + (D_PAIRS - 16)) : st) & 63;
      const int nxt = cur ^ 1;
      uint8_t* bp_step = (st >= bp_start) ? (my_bp + (size_t)p * S) : nullptr;
      wava_step_r400<false>(s_dp[warp][cur], s_dp[warp][nxt], s_lut, bp_step,
                            t_row[2 * p], t_row[2 * p + 1], h_lane_off, lane);
      cur = nxt;
    }

    float best_val = INFINITY;
    int best_s = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      int s = lane + 32 * j;
      float v = s_dp[warp][cur][swz_idx((uint32_t)s)];
      if (v < best_val) { best_val = v; best_s = s; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
      int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
      if (ov < best_val || (ov == best_val && os < best_s)) { best_val = ov; best_s = os; }
    }

    int closed = 0;
    if (lane == 0) {
      int s_try = best_s;
      uint8_t cand_v[D_PAIRS];
      for (int hop = 0; hop < 2; ++hop) {
        int s = s_try;
        for (int p = D_PAIRS - 1; p >= 0; --p) {
          uint8_t pidx = my_bp[(size_t)p * S + s];
          cand_v[p] = (uint8_t)s;
          s = (int)pidx;
        }
        if (s == s_try) {
          closed = 1;
          if (direct_closed_cnt) atomicAdd(direct_closed_cnt, 1);
          break;
        }
        s_try = s;
      }
      for (int p = 0; p < D_PAIRS; ++p) s_best_v[warp][p] = cand_v[p];
    }
    closed = __shfl_sync(0xFFFFFFFFu, closed, 0);

    if (!closed) {
      int s_anchor = __shfl_sync(0xFFFFFFFFu, (lane == 0) ? (int)s_best_v[warp][31] : 0, 0);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int s = lane + 32 * j;
        s_dp[warp][0][swz_idx((uint32_t)s)] = (s == s_anchor) ? 0.0f : INFINITY;
      }
      __syncwarp();
      cur = 0;
      for (int st = 0; st < D_PAIRS; ++st) {
        const int p = (32 + st) & 63;
        const int nxt = cur ^ 1;
        wava_step_r400<true>(s_dp[warp][cur], s_dp[warp][nxt], s_lut, my_bp + (size_t)p * S,
                             t_row[2 * p], t_row[2 * p + 1], h_lane_off, lane);
        cur = nxt;
      }
      if (lane == 0) {
        int s = s_anchor;
        for (int st = D_PAIRS - 1; st >= 0; --st) {
          int p = (32 + st) & 63;
          uint8_t pidx = my_bp[(size_t)p * S + s];
          s_best_v[warp][p] = (uint8_t)s;
          s = (int)pidx;
        }
      }
      __syncwarp();
    }

    __syncwarp();
    for (int p = lane; p < D_PAIRS; p += 32) {
      uint32_t s_prev = (uint32_t)s_best_v[warp][(p + 63) & 63];
      uint32_t v_cur = (uint32_t)s_best_v[warp][p];
      float2 w = decode_pair_h2((s_prev | (v_cur << 8)) * HYB_HMUL + HYB_HADD, s_lut);
      q_raw_out[(size_t)row * 128 + 2 * p] = w.x;
      q_raw_out[(size_t)row * 128 + 2 * p + 1] = w.y;
      if (v_out != nullptr) v_out[(size_t)row * 64 + p] = (uint8_t)v_cur;
    }
    __syncwarp();
  }
}

extern "C" int bvt4_r400_encode_cuda(
    const float* target_raw, const uint32_t* g_lut_h2_u32, uint8_t* g_bp_scratch,
    float* q_raw_out, uint8_t* v_out, int* direct_closed_cnt,
    int N_rings, int grid_ctas, int mode_halo, void* stream_ptr) {
  if (N_rings <= 0) return 0;
  constexpr int WPC = 8;
  int max_g = (N_rings + WPC - 1) / WPC;
  int g = (grid_ctas < max_g) ? grid_ctas : max_g;
  if (g < 1) g = 1;
  bvt4_r400_wava_kernel<WPC><<<g, WPC * 32, 0, (cudaStream_t)stream_ptr>>>(
      target_raw, g_lut_h2_u32, g_bp_scratch, q_raw_out, v_out, direct_closed_cnt, N_rings, mode_halo);
  return (int)cudaGetLastError();
}
"""


def compile_cuda_r400_lib(build_dir: Path) -> ctypes.CDLL:
    if build_dir.is_symlink():
        raise ValueError(f"Refusing symlinked CUDA build_dir: {build_dir}")
    build_dir.mkdir(parents=True, exist_ok=True)
    try:
        if build_dir.stat().st_uid == os.getuid():
            os.chmod(build_dir, 0o700)
    except OSError:
        pass
    cu_path, so_path = build_dir / "bvt4_r400_wava.cu", build_dir / "libbvt4_r400_wava.so"
    for p in (cu_path, so_path):
        if p.is_symlink():
            raise ValueError(f"Refusing symlinked CUDA build artifact: {p}")
    so_path.unlink(missing_ok=True)
    cu_path.write_text(CUDA_R400_SOURCE, encoding="utf-8")
    last_err = ""
    for arch_flags in (["-arch=native"], ["-gencode=arch=compute_80,code=compute_80"]):
        cmd = ["nvcc", "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", *arch_flags, str(cu_path), "-o", str(so_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and so_path.exists() and not so_path.is_symlink():
            log(f"Compiled CUDA R400 WAVA kernel ({' '.join(arch_flags)}) -> {so_path}")
            lib = ctypes.CDLL(str(so_path))
            lib.bvt4_r400_encode_cuda.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.bvt4_r400_encode_cuda.restype = ctypes.c_int
            return lib
        last_err = (res.stderr or res.stdout or "").strip()
    raise RuntimeError(f"nvcc failed to compile inline CUDA R400 kernel:\n{last_err}")


# --- Pure-NumPy CPU R400 Reference Encoder (for --cpu-test & Mac validation) ---


def _build_r400_win_table_cpu(lut_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = decode_r400_windows_f32(np.arange(1 << WIN_L, dtype=np.uint32), lut_u16)
    return raw, np.ascontiguousarray(raw[:, 0] ** 2), np.ascontiguousarray(raw[:, 1] ** 2)


def quant_r400_rings_cpu(
    targets_raw: np.ndarray, lut_u16: np.ndarray,
    *, mode_halo: int = 0, win_table: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    tb = np.ascontiguousarray(targets_raw, dtype=np.float32)
    N = tb.shape[0]
    win_vals, sq0, sq1 = win_table or _build_r400_win_table_cpu(lut_u16)
    eb = (sq0 + sq1).reshape(256, 256)
    wt = np.stack((-np.float32(2.0) * win_vals[:, 0], -np.float32(2.0) * win_vals[:, 1]), axis=0)
    q_out, v_out = np.empty((N, 128), dtype=np.float32), np.empty((N, RING_D), dtype=np.uint8)
    direct_closed = 0
    total_steps = (16 + RING_D) if mode_halo else (2 * RING_D)
    bp_start = total_steps - RING_D

    for i0 in range(0, N, 8):
        i1 = min(i0 + 8, N)
        C = i1 - i0
        xb = tb[i0:i1].reshape(C, RING_D, 2)
        dp = np.zeros((C, 256), dtype=np.float32)
        bp = np.empty((RING_D, C, 256), dtype=np.uint8)
        for st in range(total_steps):
            p = ((st + (RING_D - 16)) if mode_halo else st) & 63
            cand = (xb[:, p, :] @ wt).reshape(C, 256, 256) + eb[None, :, :] + dp[:, None, :]
            if st >= bp_start:
                best_p = np.argmin(cand, axis=-1)
                dp_new = np.take_along_axis(cand, best_p[..., None], axis=-1)[..., 0]
                bp[p] = best_p.astype(np.uint8)
            else:
                dp_new = np.min(cand, axis=-1)
            m = np.min(dp_new, axis=-1, keepdims=True)
            dp = np.where(np.isfinite(m), dp_new - m, dp_new)

        best_s = np.argmin(dp, axis=-1)
        for ci in range(C):
            s_try, closed = int(best_s[ci]), False
            v_seq = np.empty(RING_D, dtype=np.uint8)
            for _ in range(2):
                s = s_try
                for p in range(RING_D - 1, -1, -1):
                    v_seq[p], s = s, int(bp[p, ci, s])
                if s == s_try:
                    closed = True; direct_closed += 1; break
                s_try = s
            if not closed:
                s_anc = int(v_seq[31])
                dp_a = np.full(256, np.float32(np.inf), dtype=np.float32)
                dp_a[s_anc] = np.float32(0.0)
                bp_a = np.empty((RING_D, 256), dtype=np.uint8)
                for st in range(RING_D):
                    p = (32 + st) & 63
                    cand_a = (xb[ci, p, :] @ wt).reshape(256, 256) + eb + dp_a[None, :]
                    bp_p = np.argmin(cand_a, axis=-1)
                    dp_a = cand_a[np.arange(256), bp_p]
                    ma = np.min(dp_a)
                    if np.isfinite(ma):
                        dp_a = np.where(np.isfinite(dp_a), dp_a - ma, dp_a)
                    bp_a[p] = bp_p.astype(np.uint8)
                s = s_anc
                for st in range(RING_D - 1, -1, -1):
                    p = (32 + st) & 63
                    v_seq[p], s = s, int(bp_a[p, s])
                if s != s_anc:
                    raise RuntimeError(f"Anchored R400 cycle failed to close: {s} != {s_anc}")
            v_out[i0 + ci] = v_seq
            q_out[i0 + ci] = win_vals[np.roll(v_seq, 1).astype(np.uint32) | (v_seq.astype(np.uint32) << np.uint32(8))].reshape(128)
    return q_out, v_out, direct_closed


# --- Zero-Dep Spec-Compliant Safetensors Reader (BF16 mmap) & Writer ---

_ST_DTYPE_BY_NAME = {"uint32": ("U32", "<u4"), "uint16": ("U16", "<u2"), "float16": ("F16", "<f2"), "float32": ("F32", "<f4"), "uint8": ("U8", "|u1")}
_ST_LOAD_DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "U32": "<u4", "U16": "<u2", "U8": "|u1"}


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int, int]:
    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"Truncated safetensors: {path}")
        hlen = struct.unpack("<Q", raw)[0]
        if hlen == 0 or hlen > MAX_ST_HEADER_BYTES or 8 + hlen > file_size:
            raise ValueError(f"Invalid safetensors header length {hlen} for {path} (size={file_size})")
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError(f"Invalid safetensors header object in {path}")
        return hdr, 8 + hlen, file_size


def _validate_st_entry(key: str, meta: Any, payload_len: int, path: Path) -> tuple[str, str, tuple[int, ...], int, int]:
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid tensor metadata for {key!r} in {path}")
    dt_str = meta.get("dtype")
    if dt_str not in _ST_LOAD_DTYPES:
        raise ValueError(f"Unsupported dtype {dt_str!r} for {key!r} in {path}")
    shape_raw, offs = meta.get("shape"), meta.get("data_offsets")
    if not isinstance(shape_raw, list) or not all(type(d) is int and d >= 0 for d in shape_raw):
        raise ValueError(f"Invalid shape {shape_raw!r} for {key!r} in {path}")
    if not isinstance(offs, list) or len(offs) != 2 or type(offs[0]) is not int or type(offs[1]) is not int:
        raise ValueError(f"Invalid data_offsets {offs!r} for {key!r} in {path}")
    off0, off1 = offs
    np_dt = _ST_LOAD_DTYPES[dt_str]
    shape = tuple(shape_raw)
    if off0 < 0 or off1 < off0 or off1 > payload_len or off1 - off0 != int(math.prod(shape)) * np.dtype(np_dt).itemsize:
        raise ValueError(f"Out-of-bounds/size mismatch for {key!r} in {path}")
    return dt_str, np_dt, shape, off0, off1


def open_safetensors_tensor_mmap(path: Path, key: str) -> tuple[np.memmap, str, tuple[int, ...]]:
    hdr, data_start, file_size = read_safetensors_header(path)
    if key not in hdr or key == "__metadata__":
        raise KeyError(f"Tensor {key!r} missing in {path}")
    dt_str, np_dt, shape, off0, _ = _validate_st_entry(key, hdr[key], file_size - data_start, path)
    return np.memmap(path, mode="r", dtype=np_dt, offset=data_start + off0, shape=shape), dt_str, shape


def bf16_or_float_to_f32(arr: np.ndarray, dtype_str: str) -> np.ndarray:
    if dtype_str == "BF16":
        return np.ascontiguousarray((np.ascontiguousarray(arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32))
    return np.ascontiguousarray(arr, dtype=np.float32)


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}} if metadata else {}
    ordered, offset = [], 0
    for k in sorted(tensors):
        arr = np.ascontiguousarray(tensors[k])
        if arr.dtype.name not in _ST_DTYPE_BY_NAME:
            raise ValueError(f"Unsupported output dtype {arr.dtype} for {k!r}")
        st_dt, le_dt = _ST_DTYPE_BY_NAME[arr.dtype.name]
        arr_le = np.ascontiguousarray(arr, dtype=le_dt)
        header[k] = {"dtype": st_dt, "shape": list(arr_le.shape), "data_offsets": [offset, offset + arr_le.nbytes]}
        offset += arr_le.nbytes
        ordered.append(arr_le)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - (len(hb) % 8)) % 8)
    prefix = struct.pack("<Q", len(hb))
    h = hashlib.sha256()
    with open(path, "wb") as f:
        for b in (prefix, hb):
            f.write(b); h.update(b)
        for arr_le in ordered:
            mv = memoryview(arr_le).cast("B")
            for pos in range(0, len(mv), 64 * 1024 * 1024):
                chunk = mv[pos : pos + 64 * 1024 * 1024]
                f.write(chunk); h.update(chunk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while buf := f.read(16 * 1024 * 1024):
            h.update(buf)
    return h.hexdigest()


def copy_data_only(src: Path, dst: Path) -> None:
    """Atomic FUSE-safe data-only copy (shutil.copyfile -> os.replace; never copy2/chmod/utime)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# --- Quantization Engine (GPU CUDA + CPU Fallback) & Spot-Check Verifier ---


def _extract_v4_windows_ref(sb_u32: np.ndarray) -> np.ndarray:
    w = np.asarray(sb_u32, dtype=np.uint64)
    wins = np.empty((*w.shape[:-1], RING_D), dtype=np.uint32)
    for t in range(RING_D):
        wi, bo = (t * 8) // 32, (t * 8) % 32
        if t * 8 + 16 <= 512:
            val = w[..., wi] >> np.uint64(bo)
            if bo + 16 > 32:
                val = val | (w[..., wi + 1] << np.uint64(32 - bo))
            wins[..., t] = (val & np.uint64(0xFFFF)).astype(np.uint32)
        else:
            wins[..., t] = (((w[..., wi] >> np.uint64(bo)) & np.uint64(0xFF)) | ((w[..., 0] & np.uint64(0xFF)) << np.uint64(8))).astype(np.uint32)
    return wins


class QuantBackend:
    def __init__(self, lut_u16: np.ndarray, lut_h2: np.ndarray, lut_rms: float,
                 *, cpu_only: bool = False, mode_halo: int = 0, build_dir: Path | None = None) -> None:
        self.lut_u16, self.lut_h2, self.lut_rms = lut_u16, lut_h2, lut_rms
        self.mode_halo, self.cpu_only = int(mode_halo), bool(cpu_only)
        self.h128_np = build_h128_matrix()
        self.win_table_cpu = self.torch = self.cuda_lib = None
        self.gpu_ctx: list[dict[str, Any]] = []
        if not self.cpu_only:
            import torch  # noqa: PLC0415
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable (pass --cpu-test for CPU)")
            torch.backends.cuda.matmul.allow_tf32 = False
            self.torch = torch
            if build_dir is None:
                bdir = Path(tempfile.mkdtemp(prefix="sinter_cuda_build_"))
                atexit.register(shutil.rmtree, bdir, True)
            else:
                bdir = build_dir
            self.cuda_lib = compile_cuda_r400_lib(bdir)
            lut_u32 = np.ascontiguousarray(lut_h2).view(np.uint32).reshape(4096)
            for dev_id in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(dev_id)
                grid_ctas = props.multi_processor_count * 2
                with torch.cuda.device(dev_id):
                    dev = torch.device(f"cuda:{dev_id}")
                    self.gpu_ctx.append({
                        "dev_id": dev_id, "device": dev, "name": props.name, "grid_ctas": grid_ctas,
                        "h128": torch.from_numpy(self.h128_np).to(dev),
                        "k32_perm": torch.from_numpy(V4_K32_PERM).to(dev),
                        "k32_perm_inv": torch.from_numpy(V4_K32_PERM_INV).to(dev),
                        "lut_h2_u32": torch.from_numpy(lut_u32.view(np.int32)).to(dev),
                        "bp_scratch": torch.empty((grid_ctas * 8, RING_D, S_STATES), dtype=torch.uint8, device=dev),
                    })
            log(f"Initialized CUDA backend on {len(self.gpu_ctx)} GPU(s): {[c['name'] for c in self.gpu_ctx]}")
        else:
            self.win_table_cpu = _build_r400_win_table_cpu(lut_u16)
            log("Initialized pure-NumPy CPU R400 backend")

    def _quant_batch_gpu(self, ctx: dict[str, Any], w_f32_np: np.ndarray, scale_iters: int, capture_local: list[int]):
        torch = self.torch
        B, N, K = w_f32_np.shape
        n_n32, n_k32 = N // 32, K // 32
        n_rings, dev = B * n_n32 * n_k32 * 8, ctx["device"]
        with torch.cuda.device(ctx["dev_id"]):
            w_rot = (torch.from_numpy(w_f32_np).to(dev).reshape(B, N, K // 128, 128) @ ctx["h128"]).reshape(B, N, K)
            rms = torch.sqrt(torch.clamp(torch.mean(w_rot * w_rot, dim=-1), min=1e-16))
            rs = torch.clamp(rms / self.lut_rms, min=1e-6, max=65504.0).to(torch.float16).to(torch.float32)
            q_rings = torch.empty((n_rings, 128), dtype=torch.float32, device=dev)
            v_rings = torch.empty((n_rings, RING_D), dtype=torch.uint8, device=dev)
            dc_t = torch.zeros((1,), dtype=torch.int32, device=dev)
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            q_raw = None
            for it in range(scale_iters):
                last_it = it == scale_iters - 1
                x = (w_rot / rs.unsqueeze(-1)).reshape(B, N, n_k32, 32).index_select(-1, ctx["k32_perm"])
                r_in = x.reshape(B, n_n32, 4, 8, n_k32, 4, 8).permute(0, 1, 4, 3, 5, 2, 6).contiguous().reshape(n_rings, 128)
                dc_t.zero_()
                rc = self.cuda_lib.bvt4_r400_encode_cuda(
                    r_in.data_ptr(), ctx["lut_h2_u32"].data_ptr(), ctx["bp_scratch"].data_ptr(),
                    q_rings.data_ptr(), v_rings.data_ptr() if last_it else 0,
                    dc_t.data_ptr() if last_it else 0, n_rings, ctx["grid_ctas"], self.mode_halo, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"CUDA kernel failed: cudaError={rc}")
                q_raw = (q_rings.reshape(B, n_n32, n_k32, 8, 4, 4, 8).permute(0, 1, 5, 3, 2, 4, 6)
                         .contiguous().reshape(B, N, n_k32, 32).index_select(-1, ctx["k32_perm_inv"]).reshape(B, N, K))
                num, den = torch.sum(w_rot * q_raw, dim=-1), torch.sum(q_raw * q_raw, dim=-1)
                rs = torch.clamp(torch.where(den < 1e-12, rs, torch.clamp(num / torch.clamp(den, min=1e-12), min=1e-6, max=65504.0)), min=1e-6, max=65504.0).to(torch.float16).to(torch.float32)
            rs_fp16 = torch.clamp(rs, min=1e-6, max=65504.0).to(torch.float16)
            w_hat_rot = q_raw * rs_fp16.to(torch.float32).unsqueeze(-1)
            ss = float(torch.sum(w_rot.double() ** 2).item())
            es = float(torch.sum((w_rot.double() - w_hat_rot.double()) ** 2).item())
            cap = {li: q_raw[li].cpu().numpy() for li in capture_local}
            sb = pack_r400_v_to_superblocks_u32(v_rings.reshape(B, n_n32, n_k32, 8, RING_D).cpu().numpy())
            return sb, rs_fp16.cpu().numpy(), cap, ss, es, int(dc_t.item())

    def _quant_batch_cpu(self, w_f32_np: np.ndarray, scale_iters: int, capture_local: list[int]):
        B, N, K = w_f32_np.shape
        n_n32, n_k32 = N // 32, K // 32
        w_rot = fwht128_np(w_f32_np)
        rs = np.clip(np.sqrt(np.maximum(np.mean(w_rot * w_rot, axis=-1), np.float32(1e-16))) / np.float32(self.lut_rms), FP16_MIN, FP16_MAX).astype(np.float16).astype(np.float32)
        q_raw, v_last, dc = np.empty_like(w_rot), np.empty((B * n_n32 * n_k32 * 8, RING_D), dtype=np.uint8), 0
        for it in range(scale_iters):
            q_r, v_r, dc = quant_r400_rings_cpu(pack_matrix_to_rings_np(w_rot / rs[..., None]).reshape(-1, 128), self.lut_u16, mode_halo=self.mode_halo, win_table=self.win_table_cpu)
            if it == scale_iters - 1:
                v_last = v_r
            q_raw = unpack_rings_to_matrix_np(q_r.reshape(B, n_n32, n_k32, 8, 128))
            num, den = np.sum(w_rot * q_raw, axis=-1), np.sum(q_raw * q_raw, axis=-1)
            rs = np.clip(np.where(den < np.float32(1e-12), rs, np.clip(num / np.maximum(den, np.float32(1e-12)), FP16_MIN, FP16_MAX)), FP16_MIN, FP16_MAX).astype(np.float16).astype(np.float32)
        rs_fp16 = np.ascontiguousarray(np.clip(rs, FP16_MIN, FP16_MAX).astype(np.float16))
        w_hat_rot = q_raw * rs_fp16.astype(np.float32)[..., None]
        ss = float(np.sum(w_rot.astype(np.float64) ** 2))
        es = float(np.sum((w_rot.astype(np.float64) - w_hat_rot.astype(np.float64)) ** 2))
        return pack_r400_v_to_superblocks_u32(v_last.reshape(B, n_n32, n_k32, 8, RING_D)), rs_fp16, {li: q_raw[li].copy() for li in capture_local}, ss, es, dc

    def quantize_3d_experts(self, mm_arr: np.memmap, dtype_str: str, transpose_kn: bool,
                            *, scale_iters: int, batch_experts: int, spot_check_ids: list[int]) -> dict[str, Any]:
        if scale_iters < 1 or batch_experts < 1:
            raise ValueError(f"scale_iters ({scale_iters}) and batch_experts ({batch_experts}) must be >= 1")
        E = int(mm_arr.shape[0])
        N, K = (int(mm_arr.shape[2]), int(mm_arr.shape[1])) if transpose_kn else (int(mm_arr.shape[1]), int(mm_arr.shape[2]))
        if E <= 0 or N <= 0 or (N % 32) != 0 or K <= 0 or (K % 128) != 0:
            raise ValueError(f"Invalid expert dims (E={E}, N={N}, K={K}); require E>0, N%32==0, K%128==0")
        n_n32, n_k32 = N // 32, K // 32
        sb_all = np.empty((E, n_n32, n_k32, 8, 16), dtype=np.uint32)
        rs_all = np.empty((E, N), dtype=np.float16)
        captured_q: dict[int, np.ndarray] = {}
        total_sig = total_err = 0.0; total_dc = 0

        def load_slice(e0: int, e1: int) -> np.ndarray:
            f32 = bf16_or_float_to_f32(mm_arr[e0:e1], dtype_str)
            if not bool(np.isfinite(f32).all()):
                raise ValueError(f"Non-finite input weights in expert slice [{e0}:{e1})")
            return np.ascontiguousarray(f32.transpose(0, 2, 1)) if transpose_kn else f32

        def run_range(gi: int, g0: int, g1: int):
            s_l = e_l = 0.0; dc_l = 0; cap_l: dict[int, np.ndarray] = {}
            for e0 in range(g0, g1, batch_experts):
                e1 = min(e0 + batch_experts, g1)
                c_loc = [eid - e0 for eid in spot_check_ids if e0 <= eid < e1]
                fn = self._quant_batch_cpu if self.cpu_only else (lambda w, si, cl: self._quant_batch_gpu(self.gpu_ctx[gi], w, si, cl))
                sb, rs, cap, ss, es, dc = fn(load_slice(e0, e1), scale_iters, c_loc)
                sb_all[e0:e1], rs_all[e0:e1] = sb, rs
                for li, arr in cap.items():
                    cap_l[e0 + li] = arr
                s_l += ss; e_l += es; dc_l += dc
            return s_l, e_l, dc_l, cap_l

        n_w = 1 if self.cpu_only else len(self.gpu_ctx)
        ranges = [(gi, (E * gi) // n_w, (E * (gi + 1)) // n_w) for gi in range(n_w) if (E * gi) // n_w < (E * (gi + 1)) // n_w]
        if len(ranges) == 1:
            total_sig, total_err, total_dc, captured_q = run_range(*ranges[0])
        else:
            with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
                for ss, es, dc, cap in (f.result() for f in [ex.submit(run_range, *r) for r in ranges]):
                    total_sig += ss; total_err += es; total_dc += dc; captured_q.update(cap)

        if not bool(np.isfinite(rs_all).all()):
            raise RuntimeError("Non-finite row_scale_fp16 produced during quantization")
        for eid in spot_check_ids:
            q_u = unpack_r400_superblocks_to_f32(sb_all[eid], self.lut_u16)
            q_ref = unpack_rings_to_matrix_np(decode_r400_windows_f32(_extract_v4_windows_ref(sb_all[eid]), self.lut_u16).reshape(1, n_n32, n_k32, 8, 128))[0]
            d1 = float(np.max(np.abs(q_u - q_ref)))
            d2 = float(np.max(np.abs(q_u - captured_q[eid])))
            if not (math.isfinite(d1) and math.isfinite(d2) and d1 == 0.0 and d2 == 0.0):
                raise RuntimeError(f"Spot-check bit-exact unpack FAILED on expert {eid}: d1={d1}, d2={d2}")
        nmse = total_err / max(total_sig, 1e-30)
        sqnr_db = 10.0 * math.log10(max(total_sig, 1e-30) / max(total_err, 1e-30))
        if not (math.isfinite(nmse) and math.isfinite(sqnr_db)):
            raise RuntimeError(f"Non-finite quantization metrics: nmse={nmse}, sqnr_db={sqnr_db}")
        return {
            "superblocks_u32": sb_all, "row_scale_fp16": rs_all, "shape_nk": [E, N, K],
            "nmse": nmse, "sqnr_db": sqnr_db, "max_abs_diff": 0.0,
            "direct_closed_pct": 100.0 * total_dc / max(E * n_n32 * n_k32 * 8, 1),
        }


# --- Path Safety, HuggingFace & Local I/O Helpers (Resumable, Disk-Bounded, Secret-Safe) ---


def _validate_rel_posix(name: str) -> str:
    if not name or "\x00" in name or "\\" in name or name.startswith("/"):
        raise ValueError(f"Unsafe relative path: {name!r}")
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"Path traversal rejected: {name!r}")
    return name


def _safe_under(root: Path, rel: str) -> Path:
    _validate_rel_posix(rel)
    root_res = root.resolve()
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if cur.is_symlink() and not cur.resolve().is_relative_to(root_res):
            raise ValueError(f"Symlink escape rejected: {rel!r}")
    target = cur.resolve()
    if not target.is_relative_to(root_res):
        raise ValueError(f"Path escapes root directory: {rel!r}")
    return target


def _validate_model_id(model_id: str) -> str:
    if not _MODEL_ID_RE.fullmatch(model_id) or any(p in (".", "..") for p in model_id.split("/")):
        raise ValueError(f"Invalid HuggingFace model_id: {model_id!r}")
    return model_id


class _SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and urllib.parse.urlparse(newurl).netloc != urllib.parse.urlparse(req.full_url).netloc:
            new_req.remove_header("Authorization")
        return new_req


def ensure_hf_hub(*, auto_install: bool = False) -> Any:
    try:
        import huggingface_hub  # noqa: PLC0415
        return huggingface_hub
    except ImportError as exc:
        if not auto_install:
            raise ImportError("huggingface_hub is required (install `pip install 'huggingface_hub>=0.26,<2.0'` or pass --auto-install-deps)") from exc
        log("Installing huggingface_hub>=0.26,<2.0 (+ hf_xet if available)...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.26,<2.0"])
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "hf_xet"], check=False)
        import huggingface_hub  # noqa: PLC0415
        return huggingface_hub


def _upload_hf_with_retry(hf_api: Any, src: Path, path_in_repo: str, repo_id: str, attempts: int = 3) -> None:
    for i in range(1, attempts + 1):
        try:
            hf_api.upload_file(path_or_fileobj=str(src), path_in_repo=path_in_repo, repo_id=repo_id, repo_type="model")
            return
        except Exception as exc:
            if i == attempts:
                raise
            wait = 2 ** i
            log(f"HF upload retry {i}/{attempts} for {path_in_repo} after {wait}s ({type(exc).__name__})")
            time.sleep(wait)


def fetch_model_json(filename: str, *, model_id: str, local_model_dir: Path | None, hf_token: str | None) -> dict[str, Any]:
    _validate_rel_posix(filename)
    if local_model_dir is not None:
        return json.loads(_safe_under(local_model_dir, filename).read_text(encoding="utf-8"))
    _validate_model_id(model_id)
    headers = {"User-Agent": "sinter-v4-quantizer/1.0", **({"Authorization": f"Bearer {hf_token}"} if hf_token else {})}
    opener = urllib.request.build_opener(_SafeAuthRedirectHandler)
    with opener.open(urllib.request.Request(f"https://huggingface.co/{model_id}/resolve/main/{filename}", headers=headers), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def download_shard(shard_name: str, dst_dir: Path, *, model_id: str, local_model_dir: Path | None,
                   hf_token: str | None, auto_install: bool = False) -> Path:
    _validate_rel_posix(shard_name)
    if local_model_dir is not None:
        p = _safe_under(local_model_dir, shard_name)
        if not p.exists():
            raise FileNotFoundError(f"Missing local shard {p}")
        return p
    _validate_model_id(model_id)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    hf = ensure_hf_hub(auto_install=auto_install)
    cache_dir = dst_dir / "_hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf.hf_hub_download(repo_id=model_id, filename=shard_name, local_dir=str(dst_dir), cache_dir=str(cache_dir), token=hf_token))


def parse_layers_spec(spec: str) -> list[int]:
    out: list[int] = []
    for part in (s.strip() for s in spec.split(",") if s.strip()):
        sep = ".." if ".." in part else ("-" if "-" in part else "")
        if sep:
            pieces = part.split(sep, 1)
            if not pieces[0] or not pieces[1]:
                raise ValueError(f"Invalid layer range: {part!r}")
            lo, hi = int(pieces[0]), int(pieces[1])
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid layer range {lo}..{hi}")
            out.extend(range(lo, hi + 1))
        else:
            v = int(part)
            if v < 0:
                raise ValueError(f"Negative layer index: {v}")
            out.append(v)
    if not out:
        raise ValueError(f"Empty --layers specification: {spec!r}")
    return sorted(set(out))


def is_valid_completed_layer_shard(path: Path, layer: int) -> bool:
    if not path.exists() or path.stat().st_size < 64:
        return False
    try:
        hdr, data_start, file_size = read_safetensors_header(path)
        px = f"model.layers.{layer}.mlp.experts"
        req = {f"{px}.gate_up_proj.superblocks_u32", f"{px}.gate_up_proj.row_scale_fp16",
               f"{px}.down_proj.superblocks_u32", f"{px}.down_proj.row_scale_fp16"}
        if not req.issubset(hdr.keys()):
            return False
        payload_len, max_end = file_size - data_start, 0
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            _, _, _, _, off1 = _validate_st_entry(k, meta, payload_len, path)
            if off1 > max_end:
                max_end = off1
        return data_start + max_end == file_size
    except Exception:
        return False


def resolve_layout(shape: tuple[int, ...], is_gate_up: bool, routed_h: int, moe_inter: int,
                   prefer_transpose: bool | None = None) -> tuple[bool, int, int]:
    if len(shape) != 3:
        raise ValueError(f"Expected 3D expert tensor [E, N, K], got {shape}")
    _, d1, d2 = shape
    exp_n, exp_k = (2 * moe_inter, routed_h) if is_gate_up else (routed_h, moe_inter)
    if d1 == d2 == exp_n == exp_k:
        return bool(prefer_transpose), d1, d2
    if (d1, d2) == (exp_n, exp_k):
        return False, d1, d2
    if (d1, d2) == (exp_k, exp_n):
        return True, d2, d1
    if d1 % 32 == 0 and d2 % 128 == 0:
        return False, d1, d2
    if d2 % 32 == 0 and d1 % 128 == 0:
        return True, d2, d1
    raise ValueError(f"Incompatible expert shape {shape} (expected [E,{exp_n},{exp_k}] or transposed; N%32==0, K%128==0)")


# --- Main Streaming Layer-by-Layer Orchestrator ---


def run_quantization(args: argparse.Namespace) -> dict[str, Any]:
    if args.scale_iters < 1 or args.batch_experts < 1:
        raise ValueError("--scale-iters and --batch-experts must be >= 1")
    t_all = time.time()
    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None  # Strictly in memory; never printed
    if args.hf_repo:
        log(f"HF auth check: token_present={hf_token is not None} token_len={len(hf_token) if hf_token else 0}")
        if hf_token is None:
            raise RuntimeError("HF_TOKEN env var is empty/unset; check Nebius MysteryBox secret key name 'HF_TOKEN'")
    local_dir = Path(args.local_model_dir) if args.local_model_dir else None
    out_dir = Path(args.output_dir) if args.output_dir else None
    auto_work = not bool(args.work_dir)
    work_dir = Path(tempfile.mkdtemp(prefix="sinter_v4_work_")) if auto_work else Path(args.work_dir)
    try:
        stage_dir = work_dir / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        lut_u16, _, lut_h2, lut_rms = build_canonical_p1_8k_d2_lut()
        log(f"Verified canonical P1_8K_D2 LUT: shape={lut_u16.shape} rms={lut_rms:.6f} sha256={CANONICAL_P1_8K_D2_SHA256[:16]}...")

        cfg = fetch_model_json("config.json", model_id=args.model_id, local_model_dir=local_dir, hf_token=hf_token)
        tc = cfg.get("text_config") or cfg
        routed_h = int(tc.get("routed_expert_hidden_size") or tc.get("hidden_size") or 1536)
        moe_inter = int(tc.get("moe_intermediate_size") or 1536)
        weight_map: dict[str, str] = fetch_model_json("model.safetensors.index.json", model_id=args.model_id, local_model_dir=local_dir, hf_token=hf_token)["weight_map"]
        layers = parse_layers_spec(args.layers)
        log(f"Model={args.model_id} routed_h={routed_h} moe_inter={moe_inter} layers={layers[0]}..{layers[-1]} ({len(layers)}) scale_iters={args.scale_iters}")

        hf_api, hf_existing = None, set()
        if args.hf_repo:
            hf = ensure_hf_hub(auto_install=args.auto_install_deps)
            hf_api = hf.HfApi(token=hf_token)
            hf_api.create_repo(repo_id=args.hf_repo, repo_type="model", exist_ok=True)
            hf_existing = set(hf_api.list_repo_files(repo_id=args.hf_repo, repo_type="model"))
            log(f"HF repo={args.hf_repo} ({len(hf_existing)} existing files)")

        lut_fname = "codebook_lut_p1_8k_d2.safetensors"
        lut_stage = stage_dir / lut_fname
        lut_file_sha = write_safetensors(
            lut_stage, {"codebook_lut_u16": lut_u16},
            metadata={"abi": ABI_VERSION, "tile_layout": TILE_LAYOUT, "sign_xor_mode": SIGN_XOR_MODE,
                      "lut_sha256": CANONICAL_P1_8K_D2_SHA256, "lut_sigma": f"{P1_SIGMA:.6f}", "lut_rms": f"{lut_rms:.8f}"},
        )
        if out_dir is not None:
            copy_data_only(lut_stage, out_dir / lut_fname)
        if hf_api is not None and lut_fname not in hf_existing:
            _upload_hf_with_retry(hf_api, lut_stage, lut_fname, args.hf_repo)
            hf_existing.add(lut_fname)

        backend: QuantBackend | None = None
        manifest_layers: dict[str, Any] = {}
        sha_entries: dict[str, str] = {}
        if out_dir is not None and (out_dir / "bvt_manifest.json").exists():
            try:
                prev = json.loads((out_dir / "bvt_manifest.json").read_text(encoding="utf-8"))
                manifest_layers.update(prev.get("layers", {})); sha_entries.update(prev.get("sha256", {}))
            except Exception:
                pass
        sha_entries.pop("bvt_manifest.json", None)
        sha_entries[lut_fname] = lut_file_sha

        skipped_layers, processed_layers = [], []
        for layer in layers:
            shard_fname = f"layer_{layer:02d}_sinter_v4_r400.safetensors"
            out_shard = (out_dir / shard_fname) if out_dir is not None else None
            already_local = out_shard is not None and is_valid_completed_layer_shard(out_shard, layer)
            already_hf = bool(args.hf_repo) and (shard_fname in hf_existing)
            if already_local and hf_api is not None and not already_hf:
                log(f"Layer {layer:02d}: uploading existing valid local shard ({shard_fname}) -> SKIP quant")
                _upload_hf_with_retry(hf_api, out_shard, shard_fname, args.hf_repo)
                hf_existing.add(shard_fname)
                already_hf = True
            if (already_local and (not args.hf_repo or already_hf)) or (already_hf and out_dir is None):
                log(f"Layer {layer:02d}: already completed ({shard_fname}) -> SKIP")
                if already_local and out_shard is not None:
                    lsha = sha_entries.get(shard_fname) or sha256_file(out_shard)
                    sha_entries[shard_fname] = lsha
                    if str(layer) not in manifest_layers:
                        manifest_layers[str(layer)] = {"file": shard_fname, "sha256": lsha, "bytes": out_shard.stat().st_size, "resumed_local": True}
                skipped_layers.append(layer); continue

            if backend is None:
                backend = QuantBackend(lut_u16, lut_h2, lut_rms, cpu_only=args.cpu_test,
                                       mode_halo=1 if args.halo_wrap else 0, build_dir=work_dir / "cuda_build")

            t_layer = time.time()
            gu_key, dn_key = f"model.layers.{layer}.mlp.experts.gate_up_proj", f"model.layers.{layer}.mlp.experts.down_proj"
            if gu_key not in weight_map or dn_key not in weight_map:
                raise KeyError(f"Layer {layer} missing expert keys in index")
            dl_dir = work_dir / f"dl_layer_{layer:02d}"
            dl_dir.mkdir(parents=True, exist_ok=True)
            try:
                gu_p = download_shard(weight_map[gu_key], dl_dir, model_id=args.model_id, local_model_dir=local_dir, hf_token=hf_token, auto_install=args.auto_install_deps)
                dn_p = gu_p if weight_map[dn_key] == weight_map[gu_key] else download_shard(weight_map[dn_key], dl_dir, model_id=args.model_id, local_model_dir=local_dir, hf_token=hf_token, auto_install=args.auto_install_deps)
                gu_mm, gu_dt, gu_sh = open_safetensors_tensor_mmap(gu_p, gu_key)
                dn_mm, dn_dt, dn_sh = open_safetensors_tensor_mmap(dn_p, dn_key)
                if len(gu_sh) != 3 or len(dn_sh) != 3 or gu_sh[0] <= 0 or gu_sh[0] != dn_sh[0]:
                    raise ValueError(f"Expert count mismatch in layer {layer}: gate_up={gu_sh}, down={dn_sh}")
                gu_tr, gu_n, gu_k = resolve_layout(gu_sh, True, routed_h, moe_inter)
                dn_tr, dn_n, dn_k = resolve_layout(dn_sh, False, routed_h, moe_inter, prefer_transpose=gu_tr)
                log(f"Layer {layer:02d}: gate_up={gu_sh}({gu_dt},trans={gu_tr}->N={gu_n},K={gu_k}) down={dn_sh}({dn_dt},trans={dn_tr}->N={dn_n},K={dn_k})")

                spot_ids = sorted(int(x) for x in np.random.default_rng(1000 + layer).choice(int(gu_sh[0]), size=min(4, int(gu_sh[0])), replace=False))
                r_gu = backend.quantize_3d_experts(gu_mm, gu_dt, gu_tr, scale_iters=args.scale_iters, batch_experts=args.batch_experts, spot_check_ids=spot_ids)
                r_dn = backend.quantize_3d_experts(dn_mm, dn_dt, dn_tr, scale_iters=args.scale_iters, batch_experts=args.batch_experts, spot_check_ids=spot_ids)
                del gu_mm, dn_mm

                staged = stage_dir / shard_fname
                shard_sha = write_safetensors(
                    staged,
                    {f"{gu_key}.superblocks_u32": r_gu["superblocks_u32"], f"{gu_key}.row_scale_fp16": r_gu["row_scale_fp16"],
                     f"{dn_key}.superblocks_u32": r_dn["superblocks_u32"], f"{dn_key}.row_scale_fp16": r_dn["row_scale_fp16"]},
                    metadata={"abi": ABI_VERSION, "tile_layout": TILE_LAYOUT, "rate_id": str(RATE_ID), "rate_name": RATE_NAME,
                              "k_step": str(K_STEP), "s_bits": str(S_BITS), "sign_xor_mode": SIGN_XOR_MODE,
                              "lut_sha256": CANONICAL_P1_8K_D2_SHA256, "layer": str(layer), "apply_h128": "true",
                              "sqnr_gate_up_db": f"{r_gu['sqnr_db']:.4f}", "sqnr_down_db": f"{r_dn['sqnr_db']:.4f}", "max_abs_diff": "0.0"},
                )
                shard_bytes = staged.stat().st_size
                if out_shard is not None:
                    copy_data_only(staged, out_shard)
                if hf_api is not None:
                    _upload_hf_with_retry(hf_api, staged, shard_fname, args.hf_repo)
                    hf_existing.add(shard_fname)
                if out_shard is not None or hf_api is not None:
                    staged.unlink(missing_ok=True)

                el = time.time() - t_layer
                log(f"Layer {layer:02d} DONE in {el:.1f}s | gate_up SQNR={r_gu['sqnr_db']:.2f}dB (NMSE={r_gu['nmse']:.5f}, closed={r_gu['direct_closed_pct']:.1f}%) | "
                    f"down SQNR={r_dn['sqnr_db']:.2f}dB (NMSE={r_dn['nmse']:.5f}, closed={r_dn['direct_closed_pct']:.1f}%) | spot max_abs_diff=0.0 | {shard_bytes / 1e6:.1f} MB")
                manifest_layers[str(layer)] = {
                    "file": shard_fname, "sha256": shard_sha, "bytes": shard_bytes, "elapsed_s": round(el, 2),
                    "spot_check_experts": spot_ids, "max_abs_diff": 0.0,
                    "gate_up_proj": {"shape_nk": r_gu["shape_nk"], "sqnr_db": round(r_gu["sqnr_db"], 4), "nmse": round(r_gu["nmse"], 7)},
                    "down_proj": {"shape_nk": r_dn["shape_nk"], "sqnr_db": round(r_dn["sqnr_db"], 4), "nmse": round(r_dn["nmse"], 7)},
                }
                sha_entries[shard_fname] = shard_sha
                processed_layers.append(layer)
            finally:
                if local_dir is None:
                    shutil.rmtree(dl_dir, ignore_errors=True)

        if hf_api is not None:
            try:
                for item in hf_api.list_repo_tree(repo_id=args.hf_repo, repo_type="model"):
                    rpath = getattr(item, "path", "")
                    if rpath.startswith("layer_") and rpath.endswith("_sinter_v4_r400.safetensors"):
                        try:
                            lnum = str(int(rpath.split("_")[1]))
                        except (IndexError, ValueError):
                            continue
                        lfs = getattr(item, "lfs", None)
                        lsha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs is not None else None
                        lsize = getattr(item, "size", None)
                        if lsha and rpath not in sha_entries:
                            sha_entries[rpath] = str(lsha)
                        if lnum not in manifest_layers:
                            manifest_layers[lnum] = {"file": rpath, "sha256": str(lsha or ""), "bytes": int(lsize or 0), "resumed_from_hf": True}
            except Exception as exc:
                log(f"Note: could not backfill HF LFS sha256 metadata for resumed layers: {exc}")

        manifest = {
            "abi": ABI_VERSION, "tile_layout": TILE_LAYOUT, "model_id": args.model_id,
            "rate_id": RATE_ID, "rate_name": RATE_NAME, "bpw": BPW, "k_step": K_STEP, "s_bits": S_BITS,
            "window_L": WIN_L, "sign_xor_mode": SIGN_XOR_MODE, "apply_h128": True, "scale_iters": args.scale_iters,
            "wava_mode": "halo_wrap_16" if args.halo_wrap else "wava_2rev",
            "lut": {"file": lut_fname, "entries": 4096, "sigma": P1_SIGMA, "rms": lut_rms,
                    "lut_sha256": CANONICAL_P1_8K_D2_SHA256, "file_sha256": lut_file_sha},
            "layers": manifest_layers, "sha256": sha_entries, "total_elapsed_s": round(time.time() - t_all, 2),
        }
        m_stage = stage_dir / "bvt_manifest.json"
        m_stage.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        s_stage = stage_dir / "SHA256SUMS.txt"
        s_stage.write_text("\n".join([f"{sha_entries[k]}  {k}" for k in sorted(sha_entries)] + [f"{sha256_file(m_stage)}  bvt_manifest.json"]) + "\n", encoding="utf-8")
        if out_dir is not None:
            copy_data_only(m_stage, out_dir / "bvt_manifest.json")
            copy_data_only(s_stage, out_dir / "SHA256SUMS.txt")
        if hf_api is not None:
            for fn, sp in (("bvt_manifest.json", m_stage), ("SHA256SUMS.txt", s_stage)):
                _upload_hf_with_retry(hf_api, sp, fn, args.hf_repo)

        log(f"COMPLETE: processed={len(processed_layers)} skipped={len(skipped_layers)} elapsed={time.time() - t_all:.1f}s")
        return {"processed": processed_layers, "skipped": skipped_layers, "manifest": manifest}
    finally:
        if auto_work:
            shutil.rmtree(work_dir, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Nebius Serverless Sinter v4 R400 Quantizer for Hy4.1-flash")
    p.add_argument("--model-id", default="tencent/Hy4.1-flash")
    p.add_argument("--local-model-dir", default="")
    p.add_argument("--layers", default="1..41")
    p.add_argument("--output-dir", default="")
    p.add_argument("--hf-repo", default="")
    p.add_argument("--work-dir", default="")
    p.add_argument("--scale-iters", type=int, default=2)
    p.add_argument("--batch-experts", type=int, default=16)
    p.add_argument("--halo-wrap", action="store_true")
    p.add_argument("--cpu-test", action="store_true")
    p.add_argument("--auto-install-deps", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.output_dir and not args.hf_repo:
        args.output_dir = tempfile.mkdtemp(prefix="sinter_v4_out_")
    run_quantization(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
