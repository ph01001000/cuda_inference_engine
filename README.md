# cuda-infererence-engine
Writing a single-batch LLM inference runtime from scratch in C/CUDA without external math libraries. `cuBLAS` is only used to check numerical correctness and as a performance target.

**Current status:** `sgemm_k0` through `sgemm_k3`, `40.71%` of cuBLAS at `N=2048`. Next: 2D register blocktiling and `float4` vectorization.

## Logs

* Week 1 (CPU cache blocking, `k0`, `k1`): [log](https://www.google.com/search?q=docs/week01_log.md) | [hypothesis](https://www.google.com/search?q=docs/week01_hypothesis.md)
* Week 2 (`k2`, bank-conflict drill, `k3`): [log](https://www.google.com/search?q=docs/week02_log.md) | [hypothesis](https://www.google.com/search?q=docs/week02_hypothesis.md)

## Setup

* GPU: RTX 2050 Mobile (`sm_86`, 16 SMs, 1536 threads/SM, 65536 regs/SM, 128 KB unified L1/shared per SM, 1 MB L2, 64-bit bus)
* Ceilings: 112.02 GB/s DRAM (7001 MHz), 6451.20 GFLOP/s FP32 (1575 MHz), 57.59 FLOP/byte ridge point
* CPU: Intel i5-11400H (48 KiB L1d, 1.25 MiB L2 per core)
* Tools: Arch Linux, `g++ -O3 -march=native`, CUDA 13.5, Nsight Compute 2026.4, Nsight Systems 2026.5, `perf`

## GPU SGEMM (`sm_86`)

5 warmup + 20 timed runs via `cudaEvent`, `srand(42)` inputs in `[-0.5, +0.5]`, checked against row-major `cuBLAS` (`max_abs_err` was `3.53e-05` at `N=2048` and `8.96e-05` for `k1` through `k3` at `N=4096`).

| Kernel | Notes | N=2048 (ms) | N=2048 GFLOP/s | % cuBLAS | N=4096 GFLOP/s | ptxas (regs / smem / spills) | Bottleneck (`ncu`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `sgemm_k0` | Naive, uncoalesced global loads | 321.71 | 53.40 | 1.35% | 53.35 | - | Uncoalesced global loads |
| `sgemm_k1` | Coalesced global loads (`32x32` block) | 40.17 | 427.72 | 10.78% | 423.57 | `40` / `0 B` / `0 B` | `Stall LG Throttle` (`18.55`, L1/TEX `97.56%`) |
| `sgemm_k2` | Shared-memory tile (`32x32`) | 34.20 | 502.33 | 12.66% | 503.46 | `38` / `8192 B` / `0 B` | `Stall MIO Throttle` (`20.96`, `2.0 LDS/FMA`) |
| `sgemm_k2_conflict` | Transposed `Bs[32][32]` (forced conflicts) | 100.01 | 171.78 | 4.33% | - | `40` / `8192 B` / `0 B` | 32-way bank conflicts (`2.14B` excessive shared wavefronts) |
| `sgemm_k2_conflict` | Padded `Bs[32][33]` | 34.27 | 501.35 | 12.64% | - | `37` / `8320 B` / `0 B` | `0` excessive wavefronts; back to `Stall MIO` (`20.72`) |
| `sgemm_k3` | 1D register tiling (`64x64x8`, `TM=8`) | 10.64 | 1615.31 | 40.71% | 1615.10 | `56` / `4096 B` / `0 B` | L1/TEX pipe (`79.97%`), `Stall MIO` (`7.20`), `1.125 LDS/FMA` |
| `cuBLAS` | Reference | 4.33 | 3967.51 | 100.00% | 3894.53 | - | `61.50%` peak (`N=2048`), `60.37%` peak (`N=4096`) |

Notes from profiling:
* Unprofiled `cudaEvent` runs are ~10% faster than clock-locked `ncu` runs (`10.64 ms` vs `11.68 ms` on `k3`) because the GPU boosts past 1575 MHz outside `ncu`.
* Nsight Compute 2026.4's summary banner still reported ~3M shared store bank conflicts even on clean `k2` and padded `Bs[32][33]`. `L1 Wavefronts Shared Excessive` (`0` vs `2,139,095,040`) tracked the actual conflicts cleanly.
* `sgemm_k2_conflict` is currently left in its padded `Bs[32][33]` state in `cuda/kernels.cuh`.

## CPU Matmul (`i5-11400H`, `N = 1024`)

Single-threaded FP32 baseline compiled with `g++ -O3 -march=native` and checked with `perf stat`.

| Variant | Time (ms) | GFLOP/s | Speedup | Instructions | IPC | L1d Misses | LLC-loads |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive (i-j-k)` | 2247.72 | 0.96 | 1.0x | 4.62 B | 0.49 | 1.077 B (79.5%) | 1.06 B |
| `reordered (i-k-j)` | 122.57 | 17.52 | 18.3x | 0.85 B | 1.60 | 67.2 M (23.9%) | 4.72 M |
| `blocked (B=32, no __restrict__)` | 178.94 | 12.00 | 12.6x | 1.62 B | 1.99 | 133.5 M (23.0%) | 171 K |
| `blocked (B=64, no __restrict__)` | 135.61 | 15.84 | 16.6x | 1.22 B | 2.00 | 98.0 M (23.1%) | 214 K |
| `blocked (B=64, __restrict__)` | 94.46 | 22.73 | 23.8x | 0.74 B | 1.69 | 94.7 M (35.1%) | 202 K |
| `blocked (B=128, __restrict__)` | 74.36 | 28.88 | 30.2x | 0.62 B | 1.82 | 77.2 M (32.3%) | 496 K |

Without `__restrict__`, both `B=32` and `B=64` lost to plain 3-loop `i-k-j` because `g++` emitted pointer-aliasing checks (`1.62 B` and `1.22 B` instructions vs `0.85 B`). `B=128` beat `B=64` despite overflowing 48 KiB L1d because three tiles (`192 KiB`) still fit in L2 and cut outer-loop overhead.

## Usage

```bash
make build
./cuda/sgemm_bench k3 2048

ncu --set full --kernel-name regex:sgemm_k3 -o ncu_k3 ./cuda/sgemm_bench k3 2048
ncu --import ncu_k3.ncu-repz --page details --print-details all | grep -iE "stall|excessive|occupancy|l1/tex|sm busy"

g++ -O3 -march=native cpu/bench_matmul.cpp -o cpu/bench_matmul && ./cpu/bench_matmul

```
