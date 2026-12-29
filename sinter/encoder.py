"""Vectorized NumPy (plus optional PyTorch MPS/CUDA) Sinter WAVA/LDLQ encoder,
lossless Safe256(max) dead-neuron compactor, and convex-hull rate allocator.

Zero mandatory PyTorch, SciPy, CUDA, or MLX dependencies.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from sinter.codec import (
    PAIR8K_U16,
    QMMA_LANE128_TO_H128,
    SINTER_A1D32_600,
    SINTER_LOW_RATE_MENU,
    SINTER_LUT_DUAL4K,
    SINTER_LUT_PAIR8K,
    SINTER_RATE_SPECS,
    expand_window_lut_f32,
    fuse_w2_h512_left_np,
    fwht128_np,
    pack_v_steps_to_tile_bytes,
    permute_h128_to_lane128_np,
    repack_sinter_tiles_to_bvt_sb,
    resolve_rate_id,
    sinter_rate_spec,
    sinter_sb_bytes,
    sinter_tile_bytes,
    unpermute_lane128_to_h128_np,
    unpermute_lane128_to_k32_np,
)

# ---------------------------------------------------------------------------
# 1. Viterbi Transition Table Cache & Optional PyTorch Accelerator Probe
# ---------------------------------------------------------------------------

_VITERBI_TABLES_NP: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_viterbi_tables_np(rate_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rid = int(rate_id)
    cached = _VITERBI_TABLES_NP.get(rid)
    if cached is not None:
        return cached
    sp = sinter_rate_spec(rid)
    S = sp.S
    B = 1 << sp.k_step
    s_bits = sp.S_bits
    k = sp.k_step
    s_prev = np.broadcast_to(np.arange(S, dtype=np.int64)[:, None], (S, B))
    v_sym = np.broadcast_to(np.arange(B, dtype=np.int64)[None, :], (S, B))
    win = s_prev | (v_sym << s_bits)
    s_next = win >> k
    order = np.argsort(s_next.reshape(-1), kind="stable")
    in_s_prev = np.ascontiguousarray(s_prev.reshape(-1)[order].reshape(S, B))
    in_win = np.ascontiguousarray(win.reshape(-1)[order].reshape(S, B))
    in_v = np.ascontiguousarray(v_sym.reshape(-1)[order].reshape(S, B))
    _VITERBI_TABLES_NP[rid] = (in_s_prev, in_win, in_v)
    return in_s_prev, in_win, in_v


def _try_get_torch_device(device: str | None = None) -> tuple[Any, Any] | None:
    """Return ``(torch_module, torch_device)`` if PyTorch is installed and requested/accelerated."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None
    if device is not None:
        return torch, torch.device(device)
    if torch.cuda.is_available():
        return torch, torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch, torch.device("mps")
    return None


_FP16_MAX: np.float32 = np.float32(np.finfo(np.float16).max)
_FP16_MIN: np.float32 = np.float32(1e-6)


def _normalize_h_diag_np(h_diag32: np.ndarray | None, N: int) -> np.ndarray:
    """Normalize diagonal Hessian weights into ``[0, 1]`` so Viterbi costs stay well-scaled."""
    if h_diag32 is None:
        return np.ones((32,), dtype=np.float32)
    hd_raw = np.asarray(h_diag32, dtype=np.float32)
    if not bool(np.isfinite(hd_raw).all()):
        raise ValueError("h_diag32 must contain only finite values")
    hd = np.maximum(hd_raw, np.float32(0.0))
    if hd.ndim == 2:
        if hd.shape != (N, 32):
            raise ValueError(f"Expected h_diag32 shape ({N}, 32), got {hd.shape}")
        row_max = np.max(hd, axis=1, keepdims=True)
        valid = np.isfinite(row_max) & (row_max > 0.0)
        return np.where(valid, hd / np.maximum(row_max, np.float32(1e-30)), np.ones_like(hd))
    if hd.size != 32:
        raise ValueError(f"Expected h_diag32 shape (32,) or ({N}, 32), got {hd.shape}")
    hd = hd.reshape(32)
    h_max = float(np.max(hd))
    if math.isfinite(h_max) and h_max > 0.0:
        return hd / np.float32(h_max)
    return np.ones((32,), dtype=np.float32)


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


# ---------------------------------------------------------------------------
# 2. O(S) Circular Tail-Biting WAVA Encoder (NumPy + Optional Torch MPS/CUDA)
# ---------------------------------------------------------------------------


def _quant_blk32_single_plane_torch(
    target_blk32: np.ndarray,
    hd_norm: np.ndarray,
    rid: int,
    lut_np: np.ndarray,
    *,
    return_v_steps: bool,
    prev_v_steps: np.ndarray | None,
    hyst_tau: float,
    top_k_fallback: int,
    wava_revs: int,
    torch_mod: Any,
    dev: Any,
) -> tuple[np.ndarray, np.ndarray | None]:
    sp = sinter_rate_spec(rid)
    N = int(target_blk32.shape[0])
    S, B = sp.S, 1 << sp.k_step
    in_sp_np, in_w_np, in_v_np = _get_viterbi_tables_np(rid)
    in_sp = torch_mod.from_numpy(in_sp_np).to(device=dev, dtype=torch_mod.long)
    in_w = torch_mod.from_numpy(in_w_np).to(device=dev, dtype=torch_mod.long)
    in_v = torch_mod.from_numpy(in_v_np).to(device=dev, dtype=torch_mod.long)
    lut = torch_mod.from_numpy(lut_np).to(device=dev, dtype=torch_mod.float32)
    lut0, lut1 = lut[:, 0], lut[:, 1]
    lut0_sq, lut1_sq = lut0 * lut0, lut1 * lut1

    tb_t = torch_mod.from_numpy(np.ascontiguousarray(target_blk32, dtype=np.float32)).to(device=dev)
    hd_t = torch_mod.from_numpy(np.ascontiguousarray(hd_norm, dtype=np.float32)).to(device=dev)
    h_per_row = hd_t.ndim == 2
    h_pairs_shared = None if h_per_row else hd_t.view(16, 2)
    h_mean = float(hd_t.mean().clamp(min=1e-8).item())
    use_hyst = prev_v_steps is not None and hyst_tau > 0.0
    hyst_bonus = float(hyst_tau) * h_mean
    pv_all = (
        torch_mod.from_numpy(np.ascontiguousarray(prev_v_steps)).to(device=dev, dtype=torch_mod.long)
        if use_hyst
        else None
    )

    Q_out = torch_mod.empty((N, 32), device=dev, dtype=torch_mod.float32)
    V_out = torch_mod.empty((N, 16), device=dev, dtype=torch_mod.uint8) if return_v_steps else None
    chunk = 1024 if (S * B) <= 8192 else 512
    n_revs = max(1, int(wava_revs))

    with torch_mod.no_grad():
        for i0 in range(0, N, chunk):
            i1 = min(i0 + chunk, N)
            C = i1 - i0
            xb = tb_t[i0:i1].view(C, 16, 2)
            pv = pv_all[i0:i1] if pv_all is not None else None
            h_chunk = hd_t[i0:i1].view(C, 16, 2) if h_per_row else None

            edges = torch_mod.empty((16, C, 1 << sp.L), device=dev, dtype=torch_mod.float32)
            for t in range(16):
                if h_per_row:
                    h0 = h_chunk[:, t, 0:1]
                    h1 = h_chunk[:, t, 1:2]
                    x0 = xb[:, t, 0:1]
                    x1 = xb[:, t, 1:2]
                    edges[t] = (
                        h0 * lut0_sq[None, :]
                        + h1 * lut1_sq[None, :]
                        - 2.0 * ((h0 * x0) * lut0[None, :] + (h1 * x1) * lut1[None, :])
                    )
                else:
                    h0, h1 = h_pairs_shared[t, 0], h_pairs_shared[t, 1]
                    eb = (h0 * lut0_sq + h1 * lut1_sq).unsqueeze(0)
                    wt = torch_mod.stack((-2.0 * h0 * lut0, -2.0 * h1 * lut1), dim=0)
                    edges[t] = eb + xb[:, t, :] @ wt

            dp = torch_mod.zeros((C, S), device=dev, dtype=torch_mod.float32)
            bp = torch_mod.empty((16, C, S), device=dev, dtype=torch_mod.int16)
            for rev in range(n_revs):
                last_rev = rev == n_revs - 1
                for t in range(16):
                    cand = dp[:, in_sp] + edges[t][:, in_w]
                    if use_hyst and pv is not None:
                        match = in_v[None, :, :] == pv[:, t][:, None, None]
                        cand = cand - match.float() * hyst_bonus
                    dp_new, best_b = cand.min(dim=-1)
                    dp = dp_new - dp_new.amin(dim=-1, keepdim=True)
                    if last_rev:
                        bp[t] = best_b.to(torch_mod.int16)

            ar_c = torch_mod.arange(C, device=dev)[:, None]
            cur_all = torch_mod.arange(S, device=dev, dtype=torch_mod.long)[None, :].expand(C, S).clone()
            cyc_cost_all = torch_mod.zeros((C, S), device=dev, dtype=torch_mod.float32)
            for t in range(15, -1, -1):
                bi_all = bp[t, ar_c, cur_all].long()
                w_all = in_w[cur_all, bi_all]
                cyc_cost_all = cyc_cost_all + edges[t, ar_c, w_all]
                if use_hyst and pv is not None:
                    v_all = in_v[cur_all, bi_all]
                    cyc_cost_all = cyc_cost_all - (v_all == pv[:, t : t + 1]).float() * hyst_bonus
                cur_all = in_sp[cur_all, bi_all]

            closed_mask = cur_all == torch_mod.arange(S, device=dev, dtype=torch_mod.long)[None, :]
            cyc_cost_valid = torch_mod.where(
                closed_mask, cyc_cost_all, torch_mod.full_like(cyc_cost_all, float("inf"))
            )
            best_s_closed = cyc_cost_valid.argmin(dim=-1)
            row_has_closed = closed_mask.any(dim=-1)

            ar = torch_mod.arange(C, device=dev)
            cur = best_s_closed.clone()
            w_seq = torch_mod.empty((C, 16), device=dev, dtype=torch_mod.long)
            v_seq = torch_mod.empty((C, 16), device=dev, dtype=torch_mod.long)
            for t in range(15, -1, -1):
                bi = bp[t, ar, cur].long()
                w_seq[:, t] = in_w[cur, bi]
                v_seq[:, t] = in_v[cur, bi]
                cur = in_sp[cur, bi]

            bad_idx = torch_mod.where(~row_has_closed)[0]
            if bad_idx.numel() > 0:
                K_try = max(1, min(S, int(top_k_fallback)))
                nb = int(bad_idx.numel())
                top_s = torch_mod.topk(dp[bad_idx], K_try, dim=-1, largest=False).indices
                fb_sub = max(1, 2048 // K_try)
                for fb0 in range(0, nb, fb_sub):
                    fb1 = min(fb0 + fb_sub, nb)
                    b_sl = bad_idx[fb0:fb1]
                    ns = fb1 - fb0
                    M = ns * K_try
                    s0 = top_s[fb0:fb1].reshape(-1)
                    ar_m = torch_mod.arange(M, device=dev)
                    dp_a = torch_mod.full((M, S), float("inf"), device=dev, dtype=torch_mod.float32)
                    dp_a[ar_m, s0] = 0.0
                    bp_a = torch_mod.empty((16, M, S), device=dev, dtype=torch_mod.int16)
                    pv_sub = pv[b_sl] if (use_hyst and pv is not None) else None
                    for t in range(16):
                        e_m = edges[t, b_sl][:, None, :].expand(ns, K_try, -1).reshape(M, -1)
                        cand = dp_a[:, in_sp] + e_m[:, in_w]
                        if use_hyst and pv_sub is not None:
                            pv_m = pv_sub[:, t][:, None].expand(ns, K_try).reshape(M)
                            cand = cand - (in_v[None, :, :] == pv_m[:, None, None]).float() * hyst_bonus
                        dp_a, best_b = cand.min(dim=-1)
                        bp_a[t] = best_b.to(torch_mod.int16)
                    cyc_cost = dp_a[ar_m, s0].view(ns, K_try)
                    best_k = cyc_cost.argmin(dim=-1)
                    best_m = torch_mod.arange(ns, device=dev) * K_try + best_k
                    cur_b = s0[best_m].clone()
                    wb = torch_mod.empty((ns, 16), device=dev, dtype=torch_mod.long)
                    vb = torch_mod.empty((ns, 16), device=dev, dtype=torch_mod.long)
                    for t in range(15, -1, -1):
                        bi = bp_a[t, best_m, cur_b].long()
                        wb[:, t] = in_w[cur_b, bi]
                        vb[:, t] = in_v[cur_b, bi]
                        cur_b = in_sp[cur_b, bi]
                    w_seq[b_sl] = wb
                    v_seq[b_sl] = vb

            Q_out[i0:i1] = lut[w_seq].reshape(C, 32)
            if V_out is not None:
                V_out[i0:i1] = v_seq.to(torch_mod.uint8)

    q_np = np.ascontiguousarray(Q_out.cpu().numpy(), dtype=np.float32)
    v_np = np.ascontiguousarray(V_out.cpu().numpy(), dtype=np.uint8) if V_out is not None else None
    return q_np, v_np


def _quant_blk32_single_plane_np(
    target_blk32: np.ndarray,
    hd_norm: np.ndarray,
    rid: int,
    lut: np.ndarray,
    *,
    return_v_steps: bool,
    prev_v_steps: np.ndarray | None,
    hyst_tau: float,
    top_k_fallback: int,
    wava_revs: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    sp = sinter_rate_spec(rid)
    N = int(target_blk32.shape[0])
    S, B = sp.S, 1 << sp.k_step
    in_sp, in_w, in_v = _get_viterbi_tables_np(rid)
    lut0 = lut[:, 0]
    lut1 = lut[:, 1]
    lut0_sq = lut0 * lut0
    lut1_sq = lut1 * lut1

    h_per_row = hd_norm.ndim == 2
    h_pairs_shared = None if h_per_row else hd_norm.reshape(16, 2)
    h_mean = max(float(np.mean(hd_norm)), 1e-8)
    use_hyst = prev_v_steps is not None and hyst_tau > 0.0
    hyst_bonus = np.float32(float(hyst_tau) * h_mean)

    Q_out = np.empty((N, 32), dtype=np.float32)
    V_out = np.empty((N, 16), dtype=np.uint8) if return_v_steps else None
    chunk = 256 if (S * B) <= 4096 else 64
    n_revs = max(1, int(wava_revs))
    s_arange = np.arange(S, dtype=np.int64)

    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        C = i1 - i0
        xb = np.ascontiguousarray(target_blk32[i0:i1], dtype=np.float32).reshape(C, 16, 2)
        pv = (
            np.asarray(prev_v_steps[i0:i1], dtype=np.int64)
            if (use_hyst and prev_v_steps is not None)
            else None
        )
        h_chunk = hd_norm[i0:i1].reshape(C, 16, 2) if h_per_row else None

        edges = np.empty((16, C, 1 << sp.L), dtype=np.float32)
        for t in range(16):
            if h_per_row:
                assert h_chunk is not None
                h0 = h_chunk[:, t, 0:1]
                h1 = h_chunk[:, t, 1:2]
                x0 = xb[:, t, 0:1]
                x1 = xb[:, t, 1:2]
                edges[t] = (
                    h0 * lut0_sq[None, :]
                    + h1 * lut1_sq[None, :]
                    - np.float32(2.0) * ((h0 * x0) * lut0[None, :] + (h1 * x1) * lut1[None, :])
                )
            else:
                assert h_pairs_shared is not None
                h0, h1 = h_pairs_shared[t, 0], h_pairs_shared[t, 1]
                eb = h0 * lut0_sq + h1 * lut1_sq
                wt = np.stack((-np.float32(2.0) * h0 * lut0, -np.float32(2.0) * h1 * lut1), axis=0)
                edges[t] = eb[None, :] + xb[:, t, :] @ wt

        dp = np.zeros((C, S), dtype=np.float32)
        bp = np.empty((16, C, S), dtype=np.int16)
        for rev in range(n_revs):
            last_rev = rev == n_revs - 1
            for t in range(16):
                cand = dp[:, in_sp] + edges[t][:, in_w]
                if use_hyst and pv is not None:
                    cand = cand - (in_v[None, :, :] == pv[:, t][:, None, None]).astype(np.float32) * hyst_bonus
                if last_rev:
                    best_b = np.argmin(cand, axis=-1)
                    dp_new = np.take_along_axis(cand, best_b[..., None], axis=-1)[..., 0]
                    bp[t] = best_b.astype(np.int16)
                else:
                    dp_new = np.min(cand, axis=-1)
                dp = dp_new - np.min(dp_new, axis=-1, keepdims=True)

        # Parallel all-S closure verification across every candidate ending state
        ar_c = np.arange(C, dtype=np.int64)[:, None]
        cur_all = np.broadcast_to(s_arange[None, :], (C, S)).copy()
        cyc_cost_all = np.zeros((C, S), dtype=np.float32)
        for t in range(15, -1, -1):
            bi_all = bp[t, ar_c, cur_all].astype(np.int64)
            w_all = in_w[cur_all, bi_all]
            cyc_cost_all += edges[t, ar_c, w_all]
            if use_hyst and pv is not None:
                v_all = in_v[cur_all, bi_all]
                cyc_cost_all -= (v_all == pv[:, t : t + 1]).astype(np.float32) * hyst_bonus
            cur_all = in_sp[cur_all, bi_all]

        closed_mask = cur_all == s_arange[None, :]
        cyc_cost_valid = np.where(closed_mask, cyc_cost_all, np.float32(np.inf))
        best_s_closed = np.argmin(cyc_cost_valid, axis=-1)
        row_has_closed = np.any(closed_mask, axis=-1)

        ar = np.arange(C, dtype=np.int64)
        cur = best_s_closed.copy()
        w_seq = np.empty((C, 16), dtype=np.int64)
        v_seq = np.empty((C, 16), dtype=np.int64)
        for t in range(15, -1, -1):
            bi = bp[t, ar, cur].astype(np.int64)
            w_seq[:, t] = in_w[cur, bi]
            v_seq[:, t] = in_v[cur, bi]
            cur = in_sp[cur, bi]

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

            fb_sub = max(1, 256 // K_try)
            for fb0 in range(0, nb, fb_sub):
                fb1 = min(fb0 + fb_sub, nb)
                b_sl = bad_idx[fb0:fb1]
                ns = fb1 - fb0
                M = ns * K_try
                s0 = top_s[fb0:fb1].reshape(-1)
                ar_m = np.arange(M, dtype=np.int64)
                dp_a = np.full((M, S), np.float32(np.inf), dtype=np.float32)
                dp_a[ar_m, s0] = np.float32(0.0)
                bp_a = np.empty((16, M, S), dtype=np.int16)
                pv_sub = pv[b_sl] if (use_hyst and pv is not None) else None
                for t in range(16):
                    e_m = np.repeat(edges[t, b_sl], K_try, axis=0)
                    cand = dp_a[:, in_sp] + e_m[:, in_w]
                    if use_hyst and pv_sub is not None:
                        pv_m = np.repeat(pv_sub[:, t], K_try, axis=0)
                        cand = cand - (in_v[None, :, :] == pv_m[:, None, None]).astype(np.float32) * hyst_bonus
                    best_b = np.argmin(cand, axis=-1)
                    dp_a = np.take_along_axis(cand, best_b[..., None], axis=-1)[..., 0]
                    bp_a[t] = best_b.astype(np.int16)
                cyc_cost = dp_a[ar_m, s0].reshape(ns, K_try)
                best_k = np.argmin(cyc_cost, axis=-1)
                best_m = np.arange(ns, dtype=np.int64) * K_try + best_k
                cur_b = s0[best_m].copy()
                wb = np.empty((ns, 16), dtype=np.int64)
                vb = np.empty((ns, 16), dtype=np.int64)
                for t in range(15, -1, -1):
                    bi = bp_a[t, best_m, cur_b].astype(np.int64)
                    wb[:, t] = in_w[cur_b, bi]
                    vb[:, t] = in_v[cur_b, bi]
                    cur_b = in_sp[cur_b, bi]
                w_seq[b_sl] = wb
                v_seq[b_sl] = vb

        Q_out[i0:i1] = lut[w_seq].reshape(C, 32)
        if V_out is not None:
            V_out[i0:i1] = v_seq.astype(np.uint8)

    return Q_out, V_out


def quant_blk32_sinter_wava(
    target_blk32: np.ndarray,
    h_diag32: np.ndarray | None,
    rate_id: int | str,
    *,
    lut_u16: np.ndarray | None = None,
    lut_mode: int = SINTER_LUT_PAIR8K,
    lut_base: int = 0,
    return_v_steps: bool = False,
    prev_v_steps: np.ndarray | None = None,
    hyst_tau: float = 0.0,
    top_k_fallback: int = 8,
    wava_revs: int = 2,
    use_torch: bool = False,
    torch_device: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """``O(S)`` Circular Tail-Biting WAVA Encoder + Top-K Anchored Exact Cycle Fallback.

    Guarantees 100% circular closure (``s_end == s_start``, ``0.0`` round-trip error) across
    all single-plane (``R150..R400``) and dual-plane (``R500_D2..A1D32_600``) Sinter rates.
    """
    rid = resolve_rate_id(rate_id)
    sp = sinter_rate_spec(rid)
    tb = np.ascontiguousarray(target_blk32, dtype=np.float32)
    if tb.ndim != 2 or tb.shape[1] != 32:
        raise ValueError(f"Expected target_blk32[N, 32], got shape {tb.shape}")
    if not bool(np.isfinite(tb).all()):
        raise ValueError("target_blk32 must contain only finite values")
    N = int(tb.shape[0])

    if sp.is_dual2:
        if N == 0:
            q_empty = np.empty((0, 32), dtype=np.float32)
            v_empty = np.empty((0, 2, 16), dtype=np.uint8) if return_v_steps else None
            return q_empty, v_empty
        pv_hi = prev_v_steps[:, 0, :] if (prev_v_steps is not None and prev_v_steps.ndim == 3) else None
        pv_lo = prev_v_steps[:, 1, :] if (prev_v_steps is not None and prev_v_steps.ndim == 3) else None
        lo_base = 2048 if (rid == SINTER_A1D32_600 and int(lut_mode) == SINTER_LUT_DUAL4K) else 0
        q_hi, v_hi = quant_blk32_sinter_wava(
            tb,
            h_diag32,
            sp.hi_rate,
            lut_u16=lut_u16,
            lut_mode=lut_mode,
            lut_base=0,
            return_v_steps=return_v_steps,
            prev_v_steps=pv_hi,
            hyst_tau=hyst_tau,
            top_k_fallback=top_k_fallback,
            wava_revs=wava_revs,
            use_torch=use_torch,
            torch_device=torch_device,
        )
        scale_lo = np.float32(1 << sp.dual_shift)
        q_lo, v_lo = quant_blk32_sinter_wava(
            scale_lo * (tb - q_hi),
            h_diag32,
            sp.lo_rate,
            lut_u16=lut_u16,
            lut_mode=lut_mode,
            lut_base=lo_base,
            return_v_steps=return_v_steps,
            prev_v_steps=pv_lo,
            hyst_tau=hyst_tau,
            top_k_fallback=top_k_fallback,
            wava_revs=wava_revs,
            use_torch=use_torch,
            torch_device=torch_device,
        )
        q_tot = np.ascontiguousarray(q_hi + np.float32(1.0 / float(scale_lo)) * q_lo, dtype=np.float32)
        v_tot = (
            np.ascontiguousarray(np.stack([v_hi, v_lo], axis=1))
            if (return_v_steps and v_hi is not None and v_lo is not None)
            else None
        )
        return q_tot, v_tot

    if N == 0:
        q_empty = np.empty((0, 32), dtype=np.float32)
        v_empty = np.empty((0, 16), dtype=np.uint8) if return_v_steps else None
        return q_empty, v_empty

    hd_norm = _normalize_h_diag_np(h_diag32, N)
    lut = expand_window_lut_f32(
        PAIR8K_U16 if lut_u16 is None else lut_u16, sp.L, lut_mode=lut_mode, lut_base=lut_base
    )

    if use_torch:
        td = _try_get_torch_device(torch_device)
        if td is not None:
            torch_mod, dev = td
            return _quant_blk32_single_plane_torch(
                tb,
                hd_norm,
                rid,
                lut,
                return_v_steps=return_v_steps,
                prev_v_steps=prev_v_steps,
                hyst_tau=hyst_tau,
                top_k_fallback=top_k_fallback,
                wava_revs=wava_revs,
                torch_mod=torch_mod,
                dev=dev,
            )

    return _quant_blk32_single_plane_np(
        tb,
        hd_norm,
        rid,
        lut,
        return_v_steps=return_v_steps,
        prev_v_steps=prev_v_steps,
        hyst_tau=hyst_tau,
        top_k_fallback=top_k_fallback,
        wava_revs=wava_revs,
    )


# ---------------------------------------------------------------------------
# 3. Block-32 LDLQ Matrix Encoder & 1-Scalar Expert Gain Folding
# ---------------------------------------------------------------------------


def prepare_sinter_hpack_chol(
    H_in: np.ndarray | None,
    K: int,
    *,
    damp: float = 0.03,
    apply_h128: bool = True,
    qmma_col_order: bool = True,
) -> dict[str, np.ndarray]:
    """Precompute damped rotated Hessian, Cholesky factor, and batched 32x32 block inverses."""
    if K <= 0 or (K % 128) != 0:
        raise ValueError(f"Expected positive K % 128 == 0, got {K}")
    if H_in is not None:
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
    else:
        H_rot_64 = np.eye(K, dtype=np.float64)

    if qmma_col_order:
        perm_full = (
            np.arange(K // 128, dtype=np.int64)[:, None] * 128 + QMMA_LANE128_TO_H128[None, :]
        ).reshape(-1)
        H_enc_64 = np.ascontiguousarray(H_rot_64[np.ix_(perm_full, perm_full)], dtype=np.float64)
    else:
        H_enc_64 = np.ascontiguousarray(H_rot_64, dtype=np.float64)

    L_chol_64, H_enc_psd = _psd_cholesky_f64(H_enc_64)
    H_enc = np.ascontiguousarray(H_enc_psd, dtype=np.float32)
    L_chol = np.ascontiguousarray(L_chol_64, dtype=np.float32)

    L_diag = np.maximum(np.diag(L_chol), np.float32(1e-6))
    h_diag = (L_diag * L_diag).astype(np.float32)
    n_blk32 = K // 32
    L_blks = np.stack(
        [L_chol[32 * b : 32 * b + 32, 32 * b : 32 * b + 32] for b in range(n_blk32)], axis=0
    )
    L_blk_inv = np.linalg.inv(L_blks.astype(np.float64)).astype(np.float32)
    return {
        "H_enc": H_enc,
        "L_chol": np.ascontiguousarray(L_chol, dtype=np.float32),
        "h_diag": np.ascontiguousarray(h_diag, dtype=np.float32),
        "L_blk_inv": np.ascontiguousarray(L_blk_inv, dtype=np.float32),
    }


def fold_expert_gain_beta(
    row_scale_fp16: np.ndarray,
    beta: float | None = None,
    *,
    y_ref: np.ndarray | None = None,
    y_quant: np.ndarray | None = None,
    clip_range: tuple[float, float] = (0.5, 2.0),
) -> tuple[np.ndarray, float]:
    """Fold a single scalar expert gain ``beta_e`` losslessly into FP16 ``row_scale``.

    Either applies an explicit ``beta`` or computes closed-form least-squares
    ``beta = <y_ref, y_quant> / <y_quant, y_quant>`` clamped to ``clip_range``.
    """
    rs = np.ascontiguousarray(row_scale_fp16, dtype=np.float16)
    if not bool(np.isfinite(rs).all()):
        raise ValueError("row_scale_fp16 must contain only finite values")
    if beta is None:
        if y_ref is None or y_quant is None:
            raise ValueError("Provide either explicit beta or both y_ref and y_quant")
        yr = np.asarray(y_ref, dtype=np.float64).reshape(-1)
        yq = np.asarray(y_quant, dtype=np.float64).reshape(-1)
        if yr.shape != yq.shape:
            raise ValueError(f"y_ref shape {yr.shape} != y_quant shape {yq.shape}")
        if not bool(np.isfinite(yr).all()) or not bool(np.isfinite(yq).all()):
            raise ValueError("y_ref and y_quant must contain only finite values")
        den = float(np.dot(yq, yq))
        beta_val = 1.0 if den <= 1e-18 else float(np.dot(yr, yq) / den)
    else:
        beta_val = float(beta)
        if not math.isfinite(beta_val):
            raise ValueError(f"beta must be finite, got {beta}")
    lo, hi = float(clip_range[0]), float(clip_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0.0 or hi < lo:
        raise ValueError(f"clip_range must satisfy 0 < lo <= hi, got {clip_range}")
    beta_clamped = float(min(max(beta_val, lo), hi))
    rs_new = np.clip(
        rs.astype(np.float32) * np.float32(beta_clamped), _FP16_MIN, _FP16_MAX
    ).astype(np.float16)
    return np.ascontiguousarray(rs_new), beta_clamped


def encode_sinter_matrix(
    W: np.ndarray,
    rate_id: int | str,
    *,
    H_in: np.ndarray | None = None,
    hpack_chol: dict[str, np.ndarray] | None = None,
    lut_u16: np.ndarray | None = None,
    lut_mode: int = SINTER_LUT_PAIR8K,
    apply_h128: bool = True,
    fuse_w2_h512: bool = False,
    qmma_col_order: bool = True,
    scale_iters: int = 2,
    damp: float = 0.03,
    wava_revs: int = 2,
    top_k_fallback: int = 8,
    beta_gain: float | None = None,
    use_torch: bool = False,
    torch_device: str | None = None,
    include_bvt_sb: bool = True,
) -> dict[str, Any]:
    """Encode ``W[N, K]`` via Block-32 LDLQ + WAVA with Hessian-weighted FP16 ``row_scale`` refinement.

    Returns both Apple10 coalesced row tiles (``tiles_u8[N, K//32, tile_bytes]``) and optional
    Blackwell ``(N16, K128)`` super-blocks (``codes_sb``), FP16 ``row_scale_fp16``, reconstructed
    ``W_hat``, and distortion metrics (``nmse``, ``sqnr_db``).
    """
    if isinstance(scale_iters, bool) or int(scale_iters) <= 0:
        raise ValueError(f"scale_iters must be a positive integer, got {scale_iters}")
    rid = resolve_rate_id(rate_id)
    sp = sinter_rate_spec(rid)
    Wf = np.ascontiguousarray(W, dtype=np.float32)
    if Wf.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix W[N, K], got shape {Wf.shape}")
    if not bool(np.isfinite(Wf).all()):
        raise ValueError("Weight matrix W must contain only finite values")
    N, K = Wf.shape
    if N <= 0 or (N % 16) != 0 or K <= 0 or (K % 128) != 0:
        raise ValueError(f"Expected N%16==0 and K%128==0, got {(N, K)}")

    W_work = fuse_w2_h512_left_np(Wf) if fuse_w2_h512 else Wf
    W_rot = fwht128_np(W_work) if apply_h128 else W_work.copy()
    W_enc = permute_h128_to_lane128_np(W_rot) if qmma_col_order else W_rot

    if hpack_chol is None:
        hpack_chol = prepare_sinter_hpack_chol(
            H_in, K, damp=damp, apply_h128=apply_h128, qmma_col_order=qmma_col_order
        )
    H_enc = hpack_chol["H_enc"]
    L_chol = hpack_chol["L_chol"]
    h_diag = hpack_chol["h_diag"]
    L_blk_inv = hpack_chol["L_blk_inv"]
    n_blk32 = K // 32

    h_w = h_diag / np.float32(max(float(np.mean(h_diag)), 1e-12))
    rms = np.sqrt(np.maximum(np.mean((W_enc * W_enc) * h_w[None, :], axis=1), np.float32(1e-16)))
    row_scale = np.clip(rms * np.float32(sp.g_nom / 0.94), _FP16_MIN, _FP16_MAX).astype(
        np.float16
    ).astype(np.float32)

    Q_best = np.empty_like(W_enc)
    W_ldlq_enc = np.empty_like(W_enc)
    if sp.is_dual2:
        v_best = np.empty((N, n_blk32, 2, 16), dtype=np.uint8)
    else:
        v_best = np.empty((N, n_blk32, 16), dtype=np.uint8)

    n_iters = int(scale_iters)
    for it in range(n_iters):
        acc_res = np.zeros((N, K), dtype=np.float32)
        last_it = it == n_iters - 1
        for b in range(n_blk32 - 1, -1, -1):
            c0, c1 = 32 * b, 32 * b + 32
            w_t = W_enc[:, c0:c1] + acc_res[:, c0:c1] @ L_blk_inv[b]
            target = w_t / row_scale[:, None]
            q_b, v_b = quant_blk32_sinter_wava(
                target,
                h_diag[c0:c1],
                rid,
                lut_u16=lut_u16,
                lut_mode=lut_mode,
                return_v_steps=last_it,
                wava_revs=wava_revs,
                top_k_fallback=top_k_fallback,
                use_torch=use_torch,
                torch_device=torch_device,
            )
            if last_it and v_b is not None:
                v_best[:, b] = v_b
                W_ldlq_enc[:, c0:c1] = w_t
            Q_best[:, c0:c1] = q_b
            err_b = W_enc[:, c0:c1] - q_b * row_scale[:, None]
            if b > 0:
                acc_res[:, :c0] += err_b @ L_chol[c0:c1, :c0]

        QH = Q_best @ H_enc
        num = np.sum(W_enc * QH, axis=1)
        den = np.maximum(np.sum(Q_best * QH, axis=1), np.float32(1e-12))
        rs_opt = np.where(den < np.float32(1e-10), row_scale, np.clip(num / den, _FP16_MIN, _FP16_MAX))
        row_scale = np.clip(rs_opt, _FP16_MIN, _FP16_MAX).astype(np.float16).astype(np.float32)

    row_scale_fp16 = np.ascontiguousarray(np.clip(row_scale, _FP16_MIN, _FP16_MAX).astype(np.float16))
    beta_applied = 1.0
    if beta_gain is not None:
        row_scale_fp16, beta_applied = fold_expert_gain_beta(row_scale_fp16, beta=beta_gain)

    tiles_u8 = pack_v_steps_to_tile_bytes(v_best, rid)
    codes_sb = repack_sinter_tiles_to_bvt_sb(tiles_u8, rid) if include_bvt_sb else None

    W_hat_enc = Q_best * row_scale_fp16.astype(np.float32)[:, None]
    W_hat_rot = unpermute_lane128_to_h128_np(W_hat_enc) if qmma_col_order else W_hat_enc
    W_hat_work = fwht128_np(W_hat_rot) if apply_h128 else W_hat_rot
    W_hat = fuse_w2_h512_left_np(W_hat_work) if fuse_w2_h512 else W_hat_work
    W_k32_ref = unpermute_lane128_to_k32_np(W_hat_enc) if qmma_col_order else W_hat_enc

    sig_pow = float(np.mean(Wf.astype(np.float64) ** 2))
    err_pow = float(np.mean((Wf.astype(np.float64) - W_hat.astype(np.float64)) ** 2))
    nmse = err_pow / max(sig_pow, 1e-30)
    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-30) / max(err_pow, 1e-30))

    return {
        "rate_id": rid,
        "rate_name": sp.name,
        "lut_mode": int(lut_mode),
        "tile_bytes": sp.tile_bytes,
        "B": sp.B,
        "tiles_u8": tiles_u8,
        "codes_sb": codes_sb,
        "row_scale_fp16": row_scale_fp16,
        "beta_applied": beta_applied,
        "Q_e4m3": Q_best,
        "W_ldlq_enc": W_ldlq_enc,
        "W_hat": W_hat,
        "W_k32_ref": W_k32_ref,
        "nmse": nmse,
        "sqnr_db": sqnr_db,
        "apply_h128": bool(apply_h128),
        "qmma_col_order": bool(qmma_col_order),
        "fuse_w2_h512": bool(fuse_w2_h512),
    }


# ---------------------------------------------------------------------------
# 4. Lossless Safe256(max) Dead-Neuron Compactor
# ---------------------------------------------------------------------------


def compact_dead_neurons_safe256(
    W1: np.ndarray,
    W2: np.ndarray,
    *,
    threshold: float = 2.0**-15,
    gated: bool = True,
    align: int = 256,
) -> dict[str, Any]:
    """Lossless ``Safe256(max)`` dead-neuron compactor for MoE or dense MLP layers.

    Accepts either MoE tensors ``W1[E, FC1, H]``, ``W2[E, H, I]`` or single-expert
    ``W1[FC1, H]``, ``W2[H, I]`` (where ``FC1 = 2 * I`` when ``gated=True`` else ``I``).

    Every neuron with ``max(|W1_row|, |W2_col|) > threshold`` is preserved strictly
    (``live_dropped == 0``). The compacted intermediate width ``I_new`` is the smallest
    positive multiple of ``align`` (default 256) that is ``>= max_e(live_count[e])``.
    """
    if align <= 0 or (align % 128) != 0:
        raise ValueError(f"align must be a positive multiple of 128, got {align}")
    w1_arr = np.asarray(W1)
    w2_arr = np.asarray(W2)
    single_expert = w1_arr.ndim == 2 and w2_arr.ndim == 2
    if single_expert:
        w1_3d = w1_arr[None, :, :]
        w2_3d = w2_arr[None, :, :]
    elif w1_arr.ndim == 3 and w2_arr.ndim == 3:
        w1_3d = w1_arr
        w2_3d = w2_arr
    else:
        raise ValueError(f"Expected matching 2D or 3D W1/W2, got {w1_arr.shape} and {w2_arr.shape}")

    E, fc1, H = w1_3d.shape
    E2, H2, I = w2_3d.shape
    expected_fc1 = 2 * I if gated else I
    if E <= 0 or H <= 0 or I <= 0:
        raise ValueError(f"Dimensions E, H, I must be positive, got E={E}, H={H}, I={I}")
    if E != E2 or H != H2 or fc1 != expected_fc1:
        raise ValueError(
            f"Incompatible shapes W1={w1_arr.shape}, W2={w2_arr.shape} (gated={gated})"
        )
    if not bool(np.isfinite(w1_3d).all()) or not bool(np.isfinite(w2_3d).all()):
        raise ValueError("W1 and W2 must contain only finite values")

    if gated:
        w1_gate = w1_3d[:, :I, :]
        w1_up = w1_3d[:, I:, :]
        mag = np.maximum(
            np.maximum(np.max(np.abs(w1_gate), axis=2), np.max(np.abs(w1_up), axis=2)),
            np.max(np.abs(w2_3d), axis=1),
        )
    else:
        mag = np.maximum(np.max(np.abs(w1_3d), axis=2), np.max(np.abs(w2_3d), axis=1))

    live_mask = mag > threshold  # [E, I]
    live_counts = np.sum(live_mask, axis=1).astype(np.int64)
    max_live = int(np.max(live_counts)) if E > 0 else 0
    if max_live == 0:
        new_inter = min(I, align)
    else:
        new_inter = min(I, ((max_live + align - 1) // align) * align)

    keep_indices = np.empty((E, new_inter), dtype=np.int64)
    new_fc1 = 2 * new_inter if gated else new_inter
    w1_out = np.empty((E, new_fc1, H), dtype=w1_3d.dtype)
    w2_out = np.empty((E, H, new_inter), dtype=w2_3d.dtype)

    live_dropped = 0
    for e in range(E):
        live_idx = np.flatnonzero(live_mask[e])
        dead_idx = np.flatnonzero(~live_mask[e])
        n_live = int(live_idx.size)
        n_pad = new_inter - n_live
        if n_pad < 0:  # pragma: no cover - invariant guard
            raise RuntimeError(f"Safe256 invariant violated: n_live={n_live} > new_inter={new_inter}")
        idx = np.concatenate([live_idx, dead_idx[:n_pad]], axis=0)
        keep_indices[e] = idx
        dropped_mask = np.ones((I,), dtype=bool)
        dropped_mask[idx] = False
        live_dropped += int(np.sum(live_mask[e] & dropped_mask))
        if gated:
            w1_out[e, :new_inter, :] = w1_3d[e, idx, :]
            w1_out[e, new_inter:, :] = w1_3d[e, I + idx, :]
        else:
            w1_out[e] = w1_3d[e, idx, :]
        w2_out[e] = w2_3d[e, :, idx].T

    w1_res = np.ascontiguousarray(w1_out[0] if single_expert else w1_out)
    w2_res = np.ascontiguousarray(w2_out[0] if single_expert else w2_out)
    return {
        "W1": w1_res,
        "W2": w2_res,
        "orig_inter": int(I),
        "new_inter": int(new_inter),
        "live_counts": live_counts,
        "max_live": int(max_live),
        "live_dropped": int(live_dropped),
        "keep_indices": keep_indices[0] if single_expert else keep_indices,
        "saved_ratio": float(I - new_inter) / float(max(I, 1)),
    }


# ---------------------------------------------------------------------------
# 5. Convex-Hull Rate Allocator & Exact Sinter Byte Ledger
# ---------------------------------------------------------------------------


def compute_sinter_byte_ledger(
    E: int,
    H: int,
    I: int,
    w1_rates: Sequence[int],
    w2_rates: Sequence[int],
    *,
    gated_w1: bool = True,
    layout: str = "sinter_tiles",
) -> dict[str, Any]:
    """Exact resident byte ledger for a Sinter MoE layer (codes + FP16 row scales + metadata)."""
    FC1 = 2 * I if gated_w1 else I
    if len(w1_rates) != E or len(w2_rates) != E:
        raise ValueError(f"Expected rate arrays of length E={E}, got {len(w1_rates)} and {len(w2_rates)}")
    if (FC1 % 16) != 0 or (H % 128) != 0 or (I % 128) != 0:
        raise ValueError(f"Expected FC1%16==0, H%128==0, I%128==0, got {(FC1, H, I)}")

    if layout == "sinter_tiles":
        w1_units = FC1 * (H // 32)
        w2_units = H * (I // 32)
        unit_fn = sinter_tile_bytes
    elif layout == "bvt_sb":
        w1_units = (FC1 // 16) * (H // 128)
        w2_units = (H // 16) * (I // 128)
        unit_fn = sinter_sb_bytes
    else:
        raise ValueError(f"Unsupported layout={layout!r}")

    w1_payload = sum(w1_units * unit_fn(int(r)) for r in w1_rates)
    w2_payload = sum(w2_units * unit_fn(int(r)) for r in w2_rates)
    payload_bytes = w1_payload + w2_payload
    row_scale_bytes = E * (FC1 + H) * 2
    offsets_bytes = E * 8 * 2
    rates_bytes = E * 1 * 2
    total_bytes = payload_bytes + row_scale_bytes + offsets_bytes + rates_bytes
    total_weights = E * (FC1 * H + H * I)
    return {
        "format": "sinter_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "layout": layout,
        "num_experts": int(E),
        "hidden": int(H),
        "inter": int(I),
        "gated_w1": bool(gated_w1),
        "total_weights": int(total_weights),
        "payload_bytes": int(payload_bytes),
        "align_pad_bytes": 0,
        "row_scale_bytes": int(row_scale_bytes),
        "offsets_bytes": int(offsets_bytes),
        "rates_bytes": int(rates_bytes),
        "total_resident_bytes": int(total_bytes),
        "code_bpw": round(8.0 * payload_bytes / total_weights, 6),
        "effective_bpw": round(8.0 * total_bytes / total_weights, 6),
    }


def solve_sinter_rate_allocation(
    importance: np.ndarray,
    target_bpw: float,
    *,
    w1_weights_per_exp: int = 2 * 1024 * 2048,
    w2_weights_per_exp: int = 2048 * 1024,
    row_scale_bytes_per_exp: int = (2 * 1024 + 2048) * 2,
    meta_bytes_per_exp: int = 18,
    allowed_rates: Sequence[int] = SINTER_LOW_RATE_MENU,
    w2_importance_mult: float = 0.70,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Exact convex-hull marginal-distortion-per-byte water-filling DP allocator.

    Defaults to ``SINTER_LOW_RATE_MENU`` (``R150..R400``, ``1.50..4.00 bpw``) and supports
    any subset of :data:`SINTER_RATE_SPECS`.
    """
    imp = np.asarray(importance, dtype=np.float64).reshape(-1)
    n_exp = int(imp.size)
    if n_exp <= 0:
        raise ValueError("importance must be non-empty")
    if not bool(np.isfinite(imp).all()) or bool((imp <= 0.0).any()):
        raise ValueError("importance must contain only finite strictly positive values")
    if not math.isfinite(float(target_bpw)) or float(target_bpw) <= 0.0:
        raise ValueError(f"target_bpw must be finite and positive, got {target_bpw}")
    w1_w_exp = int(w1_weights_per_exp)
    w2_w_exp = int(w2_weights_per_exp)
    if w1_w_exp < 0 or w2_w_exp < 0 or (w1_w_exp + w2_w_exp) <= 0:
        raise ValueError(
            f"Expected non-negative weights with w1_weights_per_exp + w2_weights_per_exp > 0, "
            f"got ({w1_w_exp}, {w2_w_exp})"
        )
    imp = np.maximum(imp, float(np.mean(imp)) * 0.05 + 1e-12)

    best_by_bpw: dict[float, tuple[float, int]] = {}
    for r in allowed_rates:
        rid = resolve_rate_id(r)
        sp = SINTER_RATE_SPECS[rid]
        prev = best_by_bpw.get(sp.bpw)
        if prev is None or sp.n01_mse < prev[0] or (sp.n01_mse == prev[0] and rid < prev[1]):
            best_by_bpw[sp.bpw] = (sp.n01_mse, rid)
    pts = sorted((bpw, mse, rid) for bpw, (mse, rid) in best_by_bpw.items())
    if not pts:
        raise ValueError("allowed_rates must be non-empty")

    hull: list[tuple[float, float, int]] = []
    for p in pts:
        if hull and p[1] >= hull[-1][1]:
            continue
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            x3, y3, _ = p
            if (y2 - y1) * (x3 - x2) >= (y3 - y2) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)

    hr = [p[2] for p in hull]
    hb = [p[0] for p in hull]
    hm = [p[1] for p in hull]

    total_w = n_exp * (w1_w_exp + w2_w_exp)
    budget_bytes = int(math.floor(total_w * float(target_bpw) / 8.0))
    overhead_bytes = n_exp * (int(row_scale_bytes_per_exp) + int(meta_bytes_per_exp))
    code_budget = budget_bytes - overhead_bytes

    w1_idx = np.zeros(n_exp, dtype=np.int32)
    w2_idx = np.zeros(n_exp, dtype=np.int32)
    cur_code_bytes = int(round(total_w * hb[0] / 8.0))
    heap: list[tuple[float, int, int, int, int]] = []

    def _push(proj: int, e: int, idx: int) -> None:
        if idx + 1 >= len(hr):
            return
        w_cnt = w1_w_exp if proj == 0 else w2_w_exp
        if w_cnt <= 0:
            return
        mult = 1.0 if proj == 0 else float(w2_importance_mult)
        db = int(round(w_cnt * (hb[idx + 1] - hb[idx]) / 8.0))
        dg = float(imp[e]) * mult * (hm[idx] - hm[idx + 1])
        if dg <= 0.0:
            return
        heapq.heappush(heap, (-dg / max(db, 1), proj, e, idx + 1, db))

    for e in range(n_exp):
        _push(0, e, 0)
        _push(1, e, 0)

    while heap:
        score, proj, e, nxt, db = heapq.heappop(heap)
        if score >= 0.0:
            break
        if cur_code_bytes + db > code_budget:
            continue
        cur_code_bytes += db
        if proj == 0:
            w1_idx[e] = nxt
        else:
            w2_idx[e] = nxt
        _push(proj, e, nxt)

    w1_rates = np.array([hr[i] for i in w1_idx], dtype=np.uint8)
    w2_rates = np.array([hr[i] for i in w2_idx], dtype=np.uint8)
    total_res = cur_code_bytes + overhead_bytes
    stats = {
        "target_bpw": float(target_bpw),
        "code_bpw": round(8.0 * cur_code_bytes / total_w, 6),
        "effective_bpw": round(8.0 * total_res / total_w, 6),
        "code_bytes": int(cur_code_bytes),
        "overhead_bytes": int(overhead_bytes),
        "total_bytes": int(total_res),
        "budget_bytes": int(budget_bytes),
        "within_budget": bool(total_res <= budget_bytes),
        "hull_rates": hr,
        "w1_hist": {
            SINTER_RATE_SPECS[int(k)].name: int(v)
            for k, v in zip(*np.unique(w1_rates, return_counts=True))
        },
        "w2_hist": {
            SINTER_RATE_SPECS[int(k)].name: int(v)
            for k, v in zip(*np.unique(w2_rates, return_counts=True))
        },
    }
    return w1_rates, w2_rates, stats


__all__ = [
    "compact_dead_neurons_safe256",
    "compute_sinter_byte_ledger",
    "encode_sinter_matrix",
    "fold_expert_gain_beta",
    "prepare_sinter_hpack_chol",
    "quant_blk32_sinter_wava",
    "solve_sinter_rate_allocation",
]
