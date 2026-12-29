# Sinter — Trellis Quantization & Interchange Toolkit

Pure-NumPy + stdlib quantization, repacking, re-sharding, and fail-closed checkpoint verification toolkit for **Sinter** (zero mandatory `torch`, `scipy`, `safetensors`, or `mlx` dependencies; optional lazy PyTorch MPS/CUDA acceleration for BVT v3.3 WAVA).

Supports both:

- **BVT v4 (`bvt_v4_n32k64` / `hyb_n32k64`, primary & CLI default):** Frozen `HYB-E4M3` `D=64` `(4x32)` circular rings, resonance-free `MUL_0xCB622CEC` canonical LUTs, coupled per-block `UE8M0` Vernier RVQ (`4.5–6.0+ bpw`), and Apple10 `half2` / unsigned `[0..127]` `int8` LUT expanders.
- **BVT v3.3 (`bvt_pair_e4m3_v1` / `PAIR8K`, legacy interchange):** Bit-exact wire interop with Apple10 row-tiles and NVIDIA Blackwell `(N=16, K=128)` super-blocks across all 10 wire rates and 3 LUT modes.

---

## Installation

```bash
pip install -e .

# With development / test tools:
pip install -e ".[dev]"

# Optional extras:
pip install -e ".[safetensors]"
pip install -e ".[torch]"
```

Requires Python `>=3.10` and `numpy>=1.26`.

---

## Quickstart (CLI)

Every command below is verified against the `sinter` CLI (`sinter ...` or `python -m sinter ...`):

```bash
# 1. Plan unified-memory budgets across Apple Silicon hardware tiers
sinter plan-budget --all
sinter plan-budget --preset muse-glimmer-400bpw --json

# 2. Encode a weight matrix (.npy or .safetensors) to frozen BVT v4 (default --abi v4)
sinter encode-matrix --input W.npy --output ./ckpt_v4_r400 --rate R400

# 3. Encode a coupled per-block UE8M0 Vernier BVT v4 checkpoint (5.0 bpw: R250 + R250, delta=2)
sinter encode-matrix --input W.npy --output ./ckpt_v4_vernier5 \
    --rate R250 --vernier-rate2 R250 --vernier-delta 2

# 4. Encode a legacy BVT v3.3 PAIR8K checkpoint (--abi v3)
sinter encode-matrix --abi v3 --input W.npy --output ./ckpt_v3_r300 --rate R300

# 5. Verify & inspect either BVT v4 or BVT v3.3 standalone checkpoints (auto-dispatched)
sinter verify ./ckpt_v4_r400
sinter inspect ./ckpt_v4_r400 --json

# 6. Unshard TP2 MoE layer shards into TP1 (v4 default, or --abi v3 for legacy)
sinter unshard --abi v4 --rank0 layer_00_r0.safetensors --rank1 layer_00_r1.safetensors \
    --output layer_00_tp1.safetensors --hidden 2048 --inter-local 512

# 7. Legacy BVT v3.3 Blackwell (N16, K128) super-block <-> Apple10 row-tile repack
sinter repack --input sb.npy --output tiles.npy --direction sb-to-tiles \
    --rate R300 --rows 256 --cols 512
```

---

## Quickstart (Python API)

```python
import numpy as np
from sinter import (
    encode_sinter_v4_matrix,
    encode_sinter_v4_vernier_matrix,
    save_sinter_v4_checkpoint,
    unpack_v4_superblocks_to_f32,
    verify_sinter_checkpoint,
    fwht128_np,
)

rng = np.random.default_rng(42)
W = rng.standard_normal((64, 256)).astype(np.float32)

# Single-plane BVT v4 (R400, 4.0 bpw, P1_8K_D2)
res = encode_sinter_v4_matrix(W, "R400", scale_iters=2)
print(f"R400 SQNR = {res['sqnr_db']:.2f} dB")

# Bit-exact superblock decode parity (0.0 max diff vs res['W_hat'])
q_dec = unpack_v4_superblocks_to_f32(
    res["superblocks_u32"], "R400", rows=W.shape[0], cols=W.shape[1]
)
W_hat = fwht128_np(q_dec * res["row_scale_fp16"].astype(np.float32)[:, None])
assert float(np.max(np.abs(W_hat - res["W_hat"]))) == 0.0

# Save & fail-closed verify a standalone BVT v4 checkpoint
save_sinter_v4_checkpoint(
    "./ckpt_v4_r400",
    tensors={
        "superblocks_u32": res["superblocks_u32"],
        "row_scale_fp16": res["row_scale_fp16"],
    },
    manifest_extra={"matrix": {"rows": 64, "cols": 256, "rate_id": res["rate_id"]}},
)
report = verify_sinter_checkpoint("./ckpt_v4_r400")
assert report["ok"] is True
```

---

## Supported Wire Formats

### BVT v4 (`bvt_v4_n32k64`, Primary)

- **Superblock geometry (`tile_layout = "hyb_n32k64"`):** `[N_pad/32, K_pad/32, 8, 2*k_step] uint32`, pairing two adjacent `(4x32)` `D=64` circular rings (`k32_a`, `k32_b`) with `128 B` alignment (`384 B..1,024 B`) across all 6 rates `R150..R400` (`rate_ids = (0, 1, 3, 5, 6, 7)`; reserved `2` and `4` rejected fail-closed).
- **Tail & stride interop:** Supports `N % 32 != 0` row padding (with zeroed WAVA weights on padded rows) and `K % 64 == 32` (`guard_k32_b`) tail padding, plus `pad_k64=False` compact `K // 32` stride and `strip_v4_k64_padding` / `pad_v4_k64_superblocks` conversion helpers.
- **Header-driven state schedule:** Fast default `s_bits = (11, 11, 10, 10, 9, 8)`, Flagship default `s_bits = (11, 11, 11, 10, 9, 8)`, with `uint64`-safe window extraction through `L <= 18` (`s_bits + k_step <= 18`).
- **Canonical Resonance-Free `MUL_0xCB622CEC` E4M3 LUTs (fail-closed SHA-256 verification; rejects legacy `"pair_msb"` and resonant `0x9E3779B1`):**
  - `P1_8K_D2` (`hash_msb_d2`, `4,096 x u16`, `sigma=16.0`): `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`
  - `P1_4K_D4` (`pair_msb_swap`, `2,048 x u16`, `sigma=16.0`): `89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62`
  - `P2_4K_D4` (`pair_msb_swap`, `2,048 x u16`, `sigma=17.120454`): `2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4`
- **Apple10 LUT pre-expanders:** Lossless `expand_v4_lut_to_half2` (`0.0` diff vs FP32) and unsigned `[0..127]` `quantize_v4_lut_to_int8` (`~46.8 dB` SQNR on `P1_8K_D2`/`P1_4K_D4`, zero `-128` overflow on runtime sign negation).
- **Vectorized `D=64` Circular WAVA + Block-32 LDLQ & Coupled Per-Block `UE8M0` Vernier:**
  - Single-plane `encode_sinter_v4_matrix`: normalized `FWHT128` + `V4_K32_PERM` `[t4, ni, 8]` ring mapping + exact block-32 LDLQ feedback.
  - Coupled Vernier `encode_sinter_v4_vernier_matrix`: jointly quantizes `P1_4K_D4 + 2^(-delta) * P2_4K_D4` inside every `blk_K = 32` LDLQ step before propagating residuals (zero extra scale bytes, Blackwell `sfb = 127 | ((127 - delta) << 8)`).
- **`0.0`-diff `TP2 <-> TP1` `hyb_n32k64` MoE re-sharding:** `shard_v4_tp1_moe_to_tp2` & `unshard_v4_tp2_moe_to_tp1` (preserves `w1_expert_s_bits` / `w2_expert_s_bits`, enforces `I_local % 128 == 0` when `apply_h128=True` and `I_local % 64 == 0` when `apply_h128=False`).
- **Fail-closed standalone checkpoints (`bvt_v4_n32k64_standalone_v1`):** Written by `save_sinter_v4_checkpoint` and verified by `verify_sinter_v4_checkpoint` (auto-dispatched by `verify_sinter_checkpoint`), enforcing path-traversal/symlink containment, `SHA256SUMS.txt` coverage, exact tensor SHA-256/dtype/shape verification, and hardened pure-Python safetensors parsing.

### BVT v3.3 (`bvt_pair_e4m3_v1` / `PAIR8K`, Legacy Interchange)

- **All 10 wire rates & 3 LUT modes** (`R150..R400`, `R500_D2..A1D32_600`; `PAIR8K`, `HYB4K`, `DUAL4K`).
- **Canonical PAIR8K LUT** (`4,096 x uint16`, SHA-256 `4577dd925de45084fc0885bfc42762ebdeeb4ca0e9489630bc1db2ea4ee1cede`) + `half2` & `int8` LUT builders.
- **`0.0`-diff layout & sharding interchange:** Blackwell `(N=16, K=128)` super-block <-> Apple10 row-tile repacker and `TP2 <-> TP1` MoE re-sharder (`I_local % 128 == 0`).
- **Block-32 LDLQ + `O(S)` WAVA encoder**, lossless `Safe256(max)` dead-neuron compaction, 1-scalar `beta_e` gain folding, and convex-hull DP rate allocation.

---

## Running Tests

```bash
pytest -v
```

Or run individual test modules directly without `pytest`:

```bash
python3 tests/test_sinter_v4.py
python3 tests/test_sinter_toolkit.py
python3 tests/test_sinter_adversarial.py
```

---

## License & Attribution

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details and attribution to `eidonix-ai/bvt` (Apache-2.0) and the BVT v3.3 / BVT v4 wire specifications.
