# Plan 9 AI Engine: Multi-Threaded Architecture & Barrier Invariants

## 1. Overview & Parallel Execution Model

The engine is engineered for high-throughput CPU inference on multi-core x86-64 hardware (e.g. AMD Threadripper with 32+ cores). Inference execution is parallelized using a lightweight barrier-synchronized thread pool (`ParallelPool`) communicating through shared memory and fine-grained sense-reversing barriers.

This document covers the CPU execution path. The GPU offload spine (OpenCL; `gpu_ocl.c`, `gpu_kernels.h`, `gputransformer.c`), which drives the qwen4 GDN/MoE/PLE phases, uses its own event-based synchronization and is out of scope here. The on-disk model format is specified in format.md; measured CPU performance history lives in PERF.md.

```
       +-------------------------------------------------------------+
       |               Layer Input Activations (xb)                  |
       +-------------------------------------------------------------+
                                      |
            +-------------------------+-------------------------+
            | (Threads 0..15)         | (Threads 17,19..31)     | (Threads 16,18..30)
            v                         v                         v
     +--------------+          +--------------+          +--------------+
     | Wq GEMV      |          | Wk GEMV      |          | Wv GEMV      |
     +--------------+          +--------------+          +--------------+
            | (Same cache lines)      | (Same cache lines)      |
            v                         v                         v
     +--------------+          +--------------+          | Inline Bias  |
     | Q RMSNorm    |          | K RMSNorm    |          | (if present) |
     +--------------+          +--------------+          +--------------+
            |                         |                         |
            v                         v                         |
     +--------------+          +--------------+                 |
     | Q RoPE       |          | K RoPE       |                 |
     +--------------+          +--------------+                 |
            |                         |                         |
            +-------------------------+-------------------------+
                                      |
                     [BARRIER 1: syncropenorm]
                                      |
                                      v
     +------------------------------------------------------------------+
     |                       attncore (Cross-Head)                      |
     |          attndot(Q_h, K_all) -> softmax -> attnacc(V_all)        |
     +------------------------------------------------------------------+
                                      |
                     [BARRIER 2: syncattncore]
                                      |
                                      v
     +------------------------------------------------------------------+
     |                      attnout (Wo GEMV + Res)                     |
     +------------------------------------------------------------------+
```

---

## 2. Attention Decomposition & The "Zero-Barrier" Proj-to-RoPE Proof

In standard transformer implementations, each matrix multiplication stage is followed by a full thread barrier. In this engine, the barrier between `attnproj` and `attnnormrope` was deliberately removed.

### 2.1 Domain Decomposition (32-Thread Baseline)

The 32 threads are partitioned in a 2:1:1 ratio:
- **`qthreads` = 16 (Threads 0..15):** Responsible for Query projection.
- **`kthreads` = 8 (Odd threads in 16..31):** Responsible for Key projection.
- **`vthreads` = 8 (Even threads in 16..31):** Responsible for Value projection.

### 2.2 Mathematical Correspondence of Projections to RoPE

In `boundsinit()`, the head indices and row slices are derived identically:
- Head dimension $d_{head}$ is aligned to SIMD boundaries (32 floats = 128 bytes).
- For a given thread $t$ in Query space ($0 \le t < qthreads$):
  $$\text{qr0} = \left\lfloor \frac{qdim \cdot t}{qthreads} \right\rfloor = h_0 \cdot d_{head}$$
  $$\text{qr1} = \left\lfloor \frac{qdim \cdot (t+1)}{qthreads} \right\rfloor = h_1 \cdot d_{head}$$
- In `attnproj()`:
  - Thread $t$ writes exclusively to $q[\text{qr0} \dots \text{qr1})$.
- In `attnnormrope()`:
  - Thread $t$ iterates $h \in [h_0, h_1)$, processing $q[h \cdot d_{head} \dots (h+1) \cdot d_{head})$.
  - Thread $t$ has $kvh_0 = kvh_1 = 0$, so it **never reads or writes K or V**.

Similarly, for Key space ($kvtid = t - qthreads$, $kvtid$ is odd):
- In `attnproj()`:
  - Writes exclusively to $kcache[\text{kvr0} \dots \text{kvr1})$.
- In `attnnormrope()`:
  - Iterates $h \in [kvh_0, kvh_1)$, processing $kcache[h \cdot d_{head} \dots (h+1) \cdot d_{head})$.
  - Has $h_0 = h_1 = 0$, so it **never reads or writes Q or V**.

For Value space ($kvtid$ is even):
- In `attnproj()`:
  - Writes exclusively to $vcache[\text{vr0} \dots \text{vr1})$ and adds bias inline.
- In `attnnormrope()`:
  - Has $h_0 = h_1 = kvh_0 = kvh_1 = 0$; performs no operations.

### 2.3 Proof of Safety (Absence of Data Hazards)

1. **RAW (Read-After-Write):** In `attnnormrope`, thread $i$ reads only elements generated by thread $i$ in `attnproj`. No thread reads elements computed by any thread $j \ne i$.
2. **WAR (Write-After-Read):** `attnnormrope` only overwrites its own thread-local output buffer in-place.
3. **WAW (Write-After-Write):** The index intervals $[\text{qr0}_i, \text{qr1}_i)$ and $[\text{kvr0}_j, \text{kvr1}_j)$ are strictly disjoint pairwise across all threads.

**Conclusion:** Because the projection output and the normalization/RoPE inputs map to identical thread-local memory regions with zero cross-thread dependencies, an intermediate barrier is provably redundant. Removing it saves $N_{layers} \times N_{tokens}$ barriers per generation cycle and keeps activations resident in L1/L2 caches.

---

## 3. Strict Barrier Invariants

The minimal necessary and sufficient set of barrier synchronization points per transformer layer:

| Barrier Name | Location | Purpose | Dependent Operations |
|---|---|---|---|
| `syncnorm` | End of RMSNorm | Guarantees normalized vector `xb` is fully reduced and broadcast. | All threads reading `st->xb` in `attnproj`. |
| `syncropenorm` | End of `attnnormrope` | Ensures all Q, K, and V projections, per-head RMSNorm, and RoPE rotations are complete. | `attncore` (where any Q head can attend to any K/V head across the full sequence). |
| `syncattncore` | End of `attncore` | Ensures all attention output heads are accumulated into `st->xb`. | `attnout` (where `wo` GEMV reads the full concatenated vector `st->xb`). |
| `syncrouter` | MoE router (ffn.c, MoE layers only) | Guarantees every thread's gate logits are complete before top-k selection, and the token-to-expert grouping is complete before dispatch. | `moeroutertopk` / `moegroupexperts`, then the expert hook. |
| `syncswiglu` | Middle of FFN | Guarantees fused SwiGLU activation $W_1(x) \odot \text{silu}(W_3(x))$ is finished in `st->hb`. | `w2` Down-projection GEMV. |
| `syncffn` | End of FFN | Guarantees down-projection and residual addition to `st->x` are complete. | Next layer's initial RMSNorm. |

---

## 4. Scalability & Low-Core Fallbacks (`nactive < 4`)

When `nactive < 4` (e.g. single-threaded mode `nactive == 1` or 2 cores):
- Integer division $nactive / 4 = 0$ must not zero out K and V allocations.
- In single-threaded execution ($nactive = 1$), thread 0 takes full ownership:
  $$qr = [0, qdim), \quad kvr = [0, kvdim), \quad vr = [0, kvdim)$$
  $$h = [0, nheads), \quad kvh = [0, nkvheads)$$
- For $nactive < 4$, all active threads compute uniform slices across Q, K, and V simultaneously. Because each thread processes its own disjoint slices of Q, K, and V, the zero-barrier invariant between `attnproj` and `attnnormrope` continues to hold unconditionally.

---

## 5. AVX2 Vectorization & SSE Transition Discipline

In `attnsmvec_avx2` (softmax) and the other hand-written kernels (`avx.s`, `avx512.s`):
- **AVX/SSE Mixed Execution State:** Executing a legacy 128-bit SSE instruction (e.g. non-VEX `ADDSS`, `MOVSS`) when the CPU is in AVX state causes the hardware to zero out bits 128..255 of the destination register (`YMM`).
- **Reduction Ordering:** In 2-pass/3-pass kernels (like `softmax`), any 256-bit accumulator register (e.g. `Y7`) MUST undergo full horizontal reduction (`VEXTRACTF128` + `VHADDPS`) down to scalar (`X7`) **prior** to entering the scalar remainder tail loop.
- **Tail Accumulation:** Once reduced to scalar `X7`, scalar remainder operations (`ADDSS X5, X7`) safely accumulate directly into the scalar float accumulator without corrupting or relying on upper vector lanes.
