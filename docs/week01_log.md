## 1. CPU Cache-Blocking Results (N = 1024, Intel i5-11400H)

| Variant | Time (ms) | GFLOP/s | Speedup | Instructions | IPC | L1d Misses (Rate) | LLC-loads | `tma_backend_bound` | `tma_retiring` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` (`i-j-k`) | 2247.72 | 0.96 | 1.0× | 4.62 B | 0.49 | 1.077 B (79.5%) | 1.06 B | 59.9% | 6.9% |
| `reordered` (`i-k-j`) | 122.57 | 17.52 | 18.3× | 0.85 B | 1.60 | 67.2 M (23.9%) | 4.72 M | 55.7% | 28.5% |
| `blocked` (`B=32`, no `__restrict__`) | 178.94 | 12.00 | 12.6× | 1.62 B | 1.99 | 133.5 M (23.0%) | 171 K | 50.0% | 33.1% |
| `blocked` (`B=64`, no `__restrict__`) | 135.61 | 15.84 | 16.6× | 1.22 B | 2.00 | 98.0 M (23.1%) | 214 K | 49.9% | 34.8% |
| `blocked` (`B=64`, `__restrict__`) | 94.46 | 22.73 | 23.8× | 0.74 B | 1.69 | 94.7 M (35.1%) | 202 K | 52.2% | 32.6% |
| `blocked` (`B=128`, `__restrict__`) | 74.36 | 28.88 | 30.2× | 0.62 B | 1.82 | 77.2 M (32.3%) | 496 K | 49.4% | 33.8% |



- Reordered ran 18.3x faster than naive because of good spatial locality and thus the cache drops less bytes of data unused and that causes it to be faster. As stride-1 unlocked AVX2 SIMD auto-vectorization, cutting instructions 5.4×.
- Blocked function needed `__restrict__` and this reduced the instructions significantly because the compiler checks if the matrices A, B and C are overlapping each time it fetchs info, and this increases instructions, by `__restrict__` we tell the compiler that the matrices are not overlapping and compiler uses less instructions.
- `B-tile = 128` is faster than `B_tile = 64` beacuse it stores more floats in the cache and the L2 cache has the capacity to hold those floats, this causes more cache hits and less cycles and thus reducing runtime.



<details>
<summary>Raw perf stat outputs (N = 1024, i5-11400H)</summary>

```text
verify N=256  max_err=2.288818e-05  PASS
naive      N=1024  time=2247.72 ms  GFLOP/s=0.96  checksum=263093510.8721

 Performance counter stats for './cpu/bench_matmul naive 1024':

     9,398,640,519      cycles                                                                  (53.31%)
     4,620,479,094      instructions                                                            (60.01%)
     1,355,214,813      L1-dcache-loads                                                         (60.05%)
     1,076,909,094      L1-dcache-load-misses                                                   (46.74%)
     1,059,037,182      LLC-loads                                                               (46.73%)
        12,783,556      LLC-load-misses                                                         (40.07%)
    44,763,742,415      TOPDOWN.SLOTS                                                           (46.73%)
     3,463,336,520      topdown-retiring                                                        (46.73%)
       406,968,489      topdown-fe-bound                                                        (46.73%)
    29,866,342,659      topdown-be-bound                                                        (46.73%)
    16,150,056,086      topdown-bad-spec                                                        (46.73%)
         1,245,462      INT_MISC.CLEARS_COUNT            #     59.9 %  tma_backend_bound
                                                         #     32.4 %  tma_bad_speculation      (53.39%)
         5,776,540      IDQ.MS_UOPS                      #      6.9 %  tma_retiring             (39.95%)
        15,281,334      INT_MISC.UOP_DROPPING            #      0.8 %  tma_frontend_bound       (46.60%)
     4,880,324,336      UOPS_RETIRED.SLOTS                                                      (53.27%)
         4,073,570      UOPS_DECODED.DEC0                                                       (53.26%)
         2,060,763      cpu/UOPS_DECODED.DEC0,cmask=1/                                          (53.27%)
     4,956,184,954      UOPS_ISSUED.ANY                                                         (59.92%)
        21,544,914      IDQ.MITE_UOPS                                                           (59.93%)

       2.253150769 seconds time elapsed
       2.228289000 seconds user
       0.001972000 seconds sys

---

reordered  N=1024  time=122.57 ms  GFLOP/s=17.52  checksum=263093507.4059

 Performance counter stats for './cpu/bench_matmul reordered 1024':

       534,365,925      cycles                                                                  (50.61%)
       854,250,823      instructions                                                            (57.67%)
       280,654,979      L1-dcache-loads                                                         (58.42%)
        67,208,388      L1-dcache-load-misses                                                   (46.66%)
         4,720,412      LLC-loads                                                               (47.44%)
           185,424      LLC-load-misses                                                         (41.95%)
     2,570,442,277      TOPDOWN.SLOTS                                                           (49.00%)
       735,852,102      topdown-retiring                                                        (49.00%)
       121,349,641      topdown-fe-bound                                                        (49.00%)
     1,431,383,541      topdown-be-bound                                                        (49.00%)
       292,324,806      topdown-bad-spec                                                        (49.00%)
         1,096,868      INT_MISC.CLEARS_COUNT            #     55.7 %  tma_backend_bound
                                                         #     11.2 %  tma_bad_speculation      (56.06%)
         1,241,767      IDQ.MS_UOPS                      #     28.5 %  tma_retiring             (41.58%)
         1,508,426      INT_MISC.UOP_DROPPING            #      4.6 %  tma_frontend_bound       (47.85%)
       844,211,279      UOPS_RETIRED.SLOTS                                                      (54.11%)
           283,597      UOPS_DECODED.DEC0                                                       (53.34%)
           146,795      cpu/UOPS_DECODED.DEC0,cmask=1/                                          (52.56%)
       886,437,363      UOPS_ISSUED.ANY                                                         (58.83%)
         1,642,598      IDQ.MITE_UOPS                                                           (58.05%)

       0.127832887 seconds time elapsed
       0.122235000 seconds user
       0.003946000 seconds sys

---

verify N=256  max_err=0.000000e+00  PASS
blocked    N=1024  time=178.94 ms  GFLOP/s=12.00  checksum=263093507.4059  (B=32, no __restrict__)

 Performance counter stats for './cpu/bench_matmul blocked 1024 32':

       815,130,216      cycles                                                                  (52.84%)
     1,624,284,464      instructions                                                            (59.95%)
       580,895,038      L1-dcache-loads                                                         (60.50%)
       133,476,347      L1-dcache-load-misses                                                   (47.50%)
           170,747      LLC-loads                                                               (47.51%)
            26,332      LLC-load-misses                                                         (40.95%)
     4,053,804,567      TOPDOWN.SLOTS                                                           (47.51%)
     1,357,779,631      topdown-retiring                                                        (47.51%)
       205,052,008      topdown-fe-bound                                                        (47.51%)
     2,044,832,879      topdown-be-bound                                                        (47.51%)
       492,815,455      topdown-bad-spec                                                        (47.51%)
         1,142,404      INT_MISC.CLEARS_COUNT            #     50.0 %  tma_backend_bound
                                                         #     11.9 %  tma_bad_speculation      (54.07%)
           484,964      IDQ.MS_UOPS                      #     33.1 %  tma_retiring             (39.50%)
         1,193,930      INT_MISC.UOP_DROPPING            #      5.0 %  tma_frontend_bound       (46.07%)
     1,535,290,773      UOPS_RETIRED.SLOTS                                                      (52.63%)
           264,634      UOPS_DECODED.DEC0                                                       (52.50%)
           137,665      cpu/UOPS_DECODED.DEC0,cmask=1/                                          (52.49%)
     1,659,491,416      UOPS_ISSUED.ANY                                                         (59.05%)
         3,253,410      IDQ.MITE_UOPS                                                           (59.05%)

       0.183133707 seconds time elapsed
       0.179015000 seconds user
       0.002954000 seconds sys

---

blocked    N=1024  time=135.61 ms  GFLOP/s=15.84  checksum=263093507.4059  (B=64, no __restrict__)

 Performance counter stats for './cpu/bench_matmul blocked 1024 64':

       609,445,513      cycles                                                                  (51.93%)
     1,217,906,382      instructions                                                            (59.07%)
       424,909,653      L1-dcache-loads                                                         (59.78%)
        97,969,749      L1-dcache-load-misses                                                   (47.64%)
           214,362      LLC-loads                                                               (48.36%)
            92,512      LLC-load-misses                                                         (42.15%)
     2,976,031,475      TOPDOWN.SLOTS                                                           (48.57%)
     1,059,441,176      topdown-retiring                                                        (48.57%)
       128,444,950      topdown-fe-bound                                                        (48.57%)
     1,518,879,857      topdown-be-bound                                                        (48.57%)
       338,450,638      topdown-bad-spec                                                        (48.57%)
           346,193      INT_MISC.CLEARS_COUNT            #     49.9 %  tma_backend_bound
                                                         #     11.1 %  tma_bad_speculation      (55.00%)
           469,314      IDQ.MS_UOPS                      #     34.8 %  tma_retiring             (40.22%)
           373,985      INT_MISC.UOP_DROPPING            #      4.2 %  tma_frontend_bound       (46.64%)
     1,176,915,550      UOPS_RETIRED.SLOTS                                                      (53.07%)
           312,105      UOPS_DECODED.DEC0                                                       (52.36%)
           165,474      cpu/UOPS_DECODED.DEC0,cmask=1/                                          (51.64%)
     1,220,151,172      UOPS_ISSUED.ANY                                                         (58.07%)
         2,433,713      IDQ.MITE_UOPS                                                           (57.85%)

       0.140175613 seconds time elapsed
       0.136072000 seconds user
       0.002925000 seconds sys

---

blocked    N=1024  time=94.46 ms  GFLOP/s=22.73  checksum=263093507.4059  (B=64, __restrict__)

 Performance counter stats for './cpu/bench_matmul blocked 1024 64':

       436,053,578      cycles                                                                  (50.29%)
       737,496,829      instructions                                                            (57.39%)
       269,696,813      L1-dcache-loads                                                         (57.58%)
        94,686,160      L1-dcache-load-misses                                                   (46.42%)
           202,488      LLC-loads                                                               (47.43%)
            35,811      LLC-load-misses                                                         (42.37%)
     2,170,085,829      TOPDOWN.SLOTS                                                           (49.48%)
       709,630,371      topdown-retiring                                                        (49.48%)
       136,937,160      topdown-fe-bound                                                        (49.48%)
     1,132,975,597      topdown-be-bound                                                        (49.48%)
       195,733,229      topdown-bad-spec                                                        (49.48%)
           342,330      INT_MISC.CLEARS_COUNT            #     52.2 %  tma_backend_bound
                                                         #      8.9 %  tma_bad_speculation      (56.58%)
           353,478      IDQ.MS_UOPS                      #     32.6 %  tma_retiring             (42.42%)
           294,312      INT_MISC.UOP_DROPPING            #      6.3 %  tma_frontend_bound       (48.51%)
       796,495,910      UOPS_RETIRED.SLOTS                                                      (54.60%)
           200,391      UOPS_DECODED.DEC0                                                       (53.58%)
           104,647      cpu/UOPS_DECODED.DEC0,cmask=1/                                          (52.57%)
       824,636,213      UOPS_ISSUED.ANY                                                         (58.65%)
         1,298,863      IDQ.MITE_UOPS                                                           (57.63%)

       0.098842907 seconds time elapsed
       0.096977000 seconds user
       0.001002000 seconds sys

---

blocked    N=1024  time=74.36 ms  GFLOP/s=28.88  checksum=263093507.4059  (B=128, __restrict__)

 Performance counter stats for './cpu/bench_matmul blocked 1024 128':

       342,808,124      cycles                                                                  (50.86%)
       623,744,790      instructions                                                            (58.48%)
       238,980,409      L1-dcache-loads                                                         (59.75%)
        77,191,163      L1-dcache-load-misses                                                   (48.34%)
           496,252      LLC-loads                                                               (49.28%)
           128,100      LLC-load-misses                                                         (42.94%)
     1,706,000,748      TOPDOWN.SLOTS                                                           (49.27%)
       581,995,822      topdown-retiring                                                        (49.27%)
       130,235,955      topdown-fe-bound                                                        (49.27%)
       849,567,285      topdown-be-bound                                                        (49.27%)
       160,564,775      topdown-bad-spec                                                        (49.27%)
           144,533      INT_MISC.CLEARS_COUNT            #     49.4 %  tma_backend_bound
                                                         #      9.3 %  tma_bad_speculation      (55.61%)
         2,300,672      IDQ.MS_UOPS                      #     33.8 %  tma_retiring             (40.25%)
            83,664      INT_MISC.UOP_DROPPING            #      7.6 %  tma_frontend_bound       (46.60%)
       676,609,680      UOPS_RETIRED.SLOTS                                                      (52.94%)
           198,883      UOPS_DECODED.DEC0                                                       (51.66%)
            64,422      cpu/UOPS_DECODED.DEC0,cmask=1/                                          (50.72%)
       704,679,186      UOPS_ISSUED.ANY                                                         (57.06%)
           819,145      IDQ.MITE_UOPS                                                           (57.06%)

       0.079031542 seconds time elapsed
       0.077468000 seconds user
       0.000999000 seconds sys
```
</details>