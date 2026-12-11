# Week 1 Hardware & Performance Hypothesis

## 1. Hardware Baseline

### Device info
```text
Device:                 NVIDIA GeForce RTX 2050
Compute Capability:     8.6
SM Count:               16
Warp Size:              32
Max Threads / Block:    1024
Max Threads / SM:       1536
Shared Mem / Block:     48 KB
Shared Mem / SM:        100 KB
Registers / SM:         65536
L2 Cache Size:          1024 KB
Total VRAM:             3790.31 MiB
Memory Bus Width:       64-bit
SM Boost Clock:         1575.00 MHz
Memory Clock:           7001.00 MHz

Peak DRAM Bandwidth:    112.02 GB/s
Peak FP32 Compute:      6451.20 GFLOP/s
FP32 Ridge Point:       57.59 FLOP/byte
```

### CPU info
```text
Model name:                              11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz
NAME ONE-SIZE ALL-SIZE WAYS TYPE        LEVEL  SETS PHY-LINE COHERENCY-SIZE
L1d       48K     288K   12 Data            1    64        1             64
L1i       32K     192K    8 Instruction     1    64        1             64
L2       1.3M     7.5M   20 Unified         2  1024        1             64
L3        12M      12M    8 Unified         3 24576        1             64
```
----------------------------------------------------

## 2. Problem Sizing & Roofline Bounds
  - Formulas:
    - Total FLOPs = 2 * N^3
    - 3-Matrix Footprint = 3 * N^2 * 4 bytes
    - AI_best = (2 * N^3) / (3 * N^2 * 4) = N / 6
    - AI_naive = 2 FLOPs / 8 bytes

    N = 1024: 2.147 GFLOPs | 3 matrices = 12 MiB (1 matrix = 4 MiB)
    N = 2048: 17.180 GFLOPs | 3 matrices = 48 MiB (1 matrix = 16 MiB > 1 MB L2)
    N = 4096: 137.439 GFLOPs | 3 matrices = 192 MiB (< 3790.31 MiB VRAM)

    - L2 cache is 1024 KB that is 1 MiB and we have at least 12 MiB which cannot fit in the L2 cache, so we have to use VRAM = 3790.31 MiB
    - AI best : 341.33 FLOP/byte (N = 2048), 682.67 FLOP/byte (N = 4096)
    - AI naive : 0.25 FLOP/byte
    
    - As AI best is 341.33 FLOP at N = 2048, it means the AI best can do 341.33 floating point operations per byte whereas the AI naive can only do 0.25 and it is memory bound as it reads the elements again and again from the VRAM, whereas the AI best reads the elements once, stores them in caches/on chip memory and then reads them again and again for all operations.

    - Ridge Point: 341.33 > 57.59 for compute-bound (full utilization) & 0.25 < 57.59 for memory-bound (bottleneck)

## 3. CPU Cache-Blocking Predictions (N = 1024)

  - Inner-loop strides: [naive i-j-k stride on A/B vs. reordered i-k-j stride on A/B/C]
      - naive i-j-k makes the inner loop variable change k : A[i * N + k] stride = 4 bytes and B[k * N + j] stride = 4096 bytes, jumps full row each time and C[i * N + j] stays constant.
      - reordered i-k-j makes the inner loop change j: A[i * N + k] stays constant and B[k * N + j] and C[i * N + j] have 4 byte stride in sequential order.

  - Tile inequality: 3 * B_tile^2 * 4 <= 48 KiB (49,152 bytes)
    B_tile = 32 (12 KiB ≤ 48 KiB, safe headroom)
    B_tile = 64 (48 KiB, 100% full, evictions)
    - here if we take B tile as 64 we cannot have any room for stack/headroom in the L1d cache of our CPU and thus it causes issues, where 32 fits.
    
  - Predicted trends across naive -> reordered -> blocked:
    - Runtime : High (naive), Low (reordered), Lowest(blocked)
    - GFLOP/s: Low (naive), High (reordered), Highest(blocked)
    - L1-dcache-load-misses: High (naive), Low (reordered), Lowest(blocked)
    - tma_backend_bound: High (naive), Low (reordered), Lowest(blocked)

## 4. GPU Kernel 0 vs. Kernel 1 Predictions (N = 2048, 4096)
  - Warp sector math (32-byte sectors = 8 float32):
    - Kernel 0 (row = threadIdx.x): A = 32 sectors, B = 1 sectors, Total = 33
    - Kernel 1 (col = threadIdx.x): A = 1 sectors, B = 4 sectors, Total = 5

    - Kernel 1 is better and efficient than kernel 0 as it doesn't waste the memory. As explained earlier elements are accessed like row * N + col, Kernel 1 maps to cols, this makes it better because in each warp there are 32 threads and they request 4 sectors these 4 sectors(32bytes) each having 8 floats(4bytes), each time I access the next element via a row, only the first element will be accessed, from all the 8 floats being read by the each sector, I'll only be using 1st one and 7 goes to waste, but when I use cols, the next element will be right next to the last one and thus all the floats in a sector can be used and the bandwidth increases.

    - Kernel 1 causes 6.6 times traffic reduction compared to Kernel 0.
    
  - Uncached naive ceiling = AI_naive * Peak DRAM BW = 28.005 GFLOP/s (0.43% of peak FP32)
    - L1/L2 hits lift Kernel 1 slightly above this, still far below cuBLAS and Stall Long Scoreboard (warps stalled waiting on DRAM/L2 loads).

## 5. Verification & Timing Protocol
  - Correctness gate:
    - max_abs_err < 1e-3 
  - Timing protocol:
    - 5 warmup + 20 timed runs