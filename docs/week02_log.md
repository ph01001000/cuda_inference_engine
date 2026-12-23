# Week 2 Performance Log — Shared-Memory Tiling, Bank Conflicts & 1D Register Blocktiling

**GPU:** NVIDIA GeForce RTX 2050 Mobile (`sm_86`, 16 SMs, 1536 threads/SM, 65536 regs/SM, 128 KB Unified SRAM, 100 KB max smem/SM, 6451.20 GFLOP/s FP32 peak)  
**Toolchain:** CUDA 13.5 (`nvcc -arch=sm_86 -O3 -lineinfo --ptxas-options=-v -lcublas`), Nsight Compute 2026.4

---

## 1. Compiler Resource Usage (`ptxas`)

| Kernel | Block Size | Registers / Thread | Static Smem / Block | Stack / Spill Bytes |
| :--- | :--- | :--- | :--- | :--- |
| `sgemm_k1` | `1024` (`32x32`) | `40` | `0 B` | `0 B` stack, `0 B` spills |
| `sgemm_k2` | `1024` (`32x32`) | `38` | `8192 B` (`8 KB`) | `0 B` stack, `0 B` spills |
| `sgemm_k2_conflict` (`[32][32]`) | `1024` (`32x32`) | `40` | `8192 B` (`8 KB`) | `0 B` stack, `0 B` spills |
| `sgemm_k2_conflict` (`[32][33]`) | `1024` (`32x32`) | `37` | `8320 B` (`+128 B`) | `0 B` stack, `0 B` spills |
| `sgemm_k3` (`64x64x8, TM=8`) | `512` (`1D`) | `56` | `4096 B` (`4 KB`) | `0 B` stack, `0 B` spills |

---

## 2. End-to-End Benchmark Results (`cudaEvent`, 5 warmup + 20 timed)

### `N = 2048`

| Kernel | Avg Time (ms) | GFLOP/s | % FP32 Peak | % cuBLAS | Max Abs Err |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `cuBLAS` | `4.33` | `3967.51` | `61.50%` | `100.00%` | ref |
| `sgemm_k0` | `321.71` | `53.40` | `0.83%` | `1.35%` | `3.53e-05` PASS |
| `sgemm_k1` | `40.17` | `427.72` | `6.63%` | `10.78%` | `3.53e-05` PASS |
| `sgemm_k2` | `34.20` | `502.33` | `7.79%` | `12.66%` | `3.53e-05` PASS |
| `sgemm_k2_conflict` (`[32][32]`) | `100.01` | `171.78` | `2.66%` | `4.33%` | `3.53e-05` PASS |
| `sgemm_k2_conflict` (`[32][33]`) | `34.27` | `501.35` | `7.77%` | `12.64%` | `3.53e-05` PASS |
| `sgemm_k3` | `10.64` | `1615.31` | `25.04%` | `40.71%` | `3.53e-05` PASS |

### `N = 4096`

| Kernel | Avg Time (ms) | GFLOP/s | % FP32 Peak | % cuBLAS | Max Abs Err |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `cuBLAS` | `35.29` | `3894.53` | `60.37%` | `100.00%` | ref |
| `sgemm_k0` | `2576.34` | `53.35` | `0.83%` | `1.37%` | - |
| `sgemm_k1` | `324.47` | `423.57` | `6.57%` | `10.88%` | `8.96e-05` PASS |
| `sgemm_k2` | `272.99` | `503.46` | `7.80%` | `12.93%` | `8.96e-05` PASS |
| `sgemm_k3` | `85.10` | `1615.10` | `25.04%` | `41.47%` | `8.96e-05` PASS |

---

## 3. Nsight Compute (`ncu`) Hardware Breakdown (`N = 2048`)

| Metric | `sgemm_k1` | `sgemm_k2` | `k2_conflict` (`[32][32]`) | `k2_conflict` (`[32][33]`) | `sgemm_k3` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ncu` Duration (ms) | - | `36.89` | `110.43` | `37.74` | `11.68` |
| Theoretical / Achieved Occupancy | - / `66.63%` | `66.67%` / `66.61%` | - | - | `66.67%` / `66.15%` |
| Occupancy Limiter (`Block Limit`) | Warps (`1`) | Regs (`1`), Warps (`1`) | - | - | `Registers = 2` (Warps/Smem = `3`) |
| `SM Busy` | - | `27.64%` | - | - | `39.71%` |
| `L1/TEX Cache Throughput` | `97.56%` | `79.51%` | - | - | `79.97%` |
| `Stall LG Throttle` (cyc/inst) | `18.55` (`64.8%`) | `0.00` | `0.00` | `0.00` | `0.03` |
| `Stall MIO Throttle` (cyc/inst) | ~`0` | `20.96` (`56.2%`) | `105.37` | `20.72` | `7.20` |
| `Stall Short Scoreboard` (cyc/inst) | - | `0.14` (padded ref) | `6.73` | `0.14` | `0.59` |
| `Stall Barrier` (cyc/inst) | `0.00` | `3.36` | - | - | `1.97` |
| `L1 Wavefronts Shared Excessive` | N/A | `0` | `2,139,095,040` (`84%`) | `0` | `0` |
| `Local Memory Spilling Requests` | `0` | `0` | `0` | `0` | `0` |

---

## 4. Causal Takeaways (Hypothesis vs. Reality)

1. **Why `k2` only beat `k1` by `1.17x` (and why shared memory is NOT 32x faster on `sm_86`):**  
   - k1 already had 94.96% L1 hit rate (same physical 128 KB SRAM as `__shared__`), and k2 also paid Stall Barrier = 3.36 cyc/inst, which is why it only beat k1 by 1.17x.
   - k2 was made to reduce use shared memory to do the calculation so the loads from the global memory drops and the threads accessing A and B can share a memory space and access the elements and store them in C faster, but that only gave 1.17x boost because of 2 LDS per FMA, this causes the bottleneck to shift to Stall MIO Throttle, and Stall LG Throttle dropped to 0.

2. **Bank-Conflict Sabotage (`[32][32]` vs. `[32][33]`) & `L1 Wavefronts Shared Excessive`:**  
   - L1 Wavefronts Shared Excessive went from 2,139,095,040 (84%) -> 0, Stall MIO Throttle 105.37 -> 20.72, Stall Short Scoreboard 6.73 -> 0.14, and speed jumped back from 171.78 -> 501.35 GFLOP/s (2.92x).
   - When using Bs[32][32], bank conflict was caused and here each consecutive thread for Bs was accessing the same bank and trying to read from the same exact bank which causes more wavefronts as only one thread gets the access and the other still want the same bank, the bank is read from again and again, this caused Stall MIO to spike up and this slows the sgemm down and causes bottlenecks, therefore padding was added to it (Bs[32][33]), this causes each thread to shift by one causing it to have different banks to read data from, this reduces the wavefronts.

3. **How `k3` hit `1615 GFLOP/s` (`40.7%` cuBLAS) despite `56` regs capping occupancy at `66.15%`:**  
   - In k3, the block tile is 64 x 64 (512 threads = 8 x 64 grid of threads), and each thread computes 8 vertical floats in ONE column (TM = 8, float acc[8]).
   - In k3 we partitioned the cache tile further more, the block dimension here is 64*64. This was done by having the accumulater as an array instead of one single float value, the array stores 8 floats in cache tile and then stores all 8 together in block of C.
   - Occupancy still stayed at 66% because of registers, there are 56 registers per thread, that is higher than 40, this reaches max register per SM by block 2 and thus the SM cannot run 3 thread blocks at a time, so k3 still keeps the occupancy at 66% because of registers/thread, that is why the predicted occupancy couldn't be reached.
   - k3 still executed better because LDS dropped from 2 to 1.125 per FMA, as there are 9 total loads for caculating an 8 float slice. 1 from Bs and 8 from As, this dropped Stall MIO Throttle from 20.96 to 7.20 cyc/inst.

4. **Simon Boehm Cross-Check (Kernels 3 & 4 ONLY):**  
   - Boehm advances A += BK and B += BK * N pointers and assumes M, N, K are divisible by tile sizes; my k2/k3 use explicit k0 indexing and full bounds guards (< N, 0.0f padding).
   - Simon Boehm and my k3 both use BM=64, BN=64, BK=8, TM=8 (512 threads). Boehm's RTX A6000 (sm_86, 84 SMs) gets ~8,471 GFLOP/s (36.5% of A6000 cuBLAS), while this RTX 2050 (sm_86, 16 SMs) gets 1,615 GFLOP/s (40.7% of my cuBLAS).
   - My ncu profile proved why k3 stops around ~40% of cuBLAS on sm_86 (56 regs caps occupancy at 2 blocks/SM = 66.15%, and L1/TEX is still 79.97% busy because As isn't reused across N).
