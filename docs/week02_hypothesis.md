cuBLAS : 3967.51 GFLOP/s at N =2048;
k1= 427.72 GFLOP/s 
66.63% occupancy and 64.8% Stall LG Throttle

Total SM = 16
MaxThreadsPerSM = 1536
MaxRegistersPerSM = 65536
L1/Shared SRAM = 128 KB
MaxSmemPerSM = 100 KB

## Prediction for sgemm_k2 

- 32x32 Shared Memory tiling, 1024 threads/block:
- The total number of Thread Blocks per Sm will be 1 as Max threads per sm is 1536 and we are running 1024 threads per thread block.
- Shared Memory Per block would be 8KB, as there are total 16 SM each with one thread block in execution. So in total there will be 16 blocks in execution.
- Threads per block = 1024. Therefore occupancy = 1024/1536 = 66.66%
- As we will have less Global loads and L2 loads, we get lower LDG instructions.
    acc += A[thread.y][k] * B[k][thread.x]
    - This causes us to only have 2 LDS and that is 1 FMA.
- In k1 we had achieve 94.96% hit rate in the L1 cache and hit a wall, as the MIO was taking a lot of time to load in the values and a lot of instructions where being sent, here we bypass L1 by Shared memory tiling.
- A[thread.y][k] & B[k][thread.x] will result in 0 bank conflicts.
- In A[thread.x][k], the 32 warp lanes request addresses from the same bank which causes bank conflicts. 
- When A accesses Smem in 32-column strides, 32 way conflict happens as all of the threads want to access the same bank.
- [32][33] padding fixes the modulo 32 bank mapping by mapping all the threads to different banks: (tx * 33 + k) % 32 = (tx + k) % 32, this will give each lane a different bank.
- Ceiling k2 = 806.4 GFLOP/s
- 500 GLFOP/s predicted, % cuBLAS = 500 / 3967.51 = 12.6%

## Theory for sgemm_k3

- BM = 64 rows, BK = 8 cols for As, and BN = 64 cols, BK = 8 rows for Bs. 
- Matrix Multiplication of these 2 (As and Bs) will create a tile in C which will be BM * BN.
- 512 threads per block, that means there can be exactly 3 blocks per SM. as 512 * 3 will be exactly 1536.
- Occupany = 100% as maxthreads are in being executed per SM.
- As[BM][BK] = 64 * 8 *4 = 2048 bytes = 2 KB, Bs[BK][BN] = 8 * 64 * 4 = 2048 bytes = 2 KB.
- Total Smem = 4096 bytes = 4 KB per Block, that is 12 KB each SM as there 3 Blocks in a SM.
- 42 registers can be given per thread, but we keep it 32 per thread to keep it safe and in multiple of 8.
- If we keep 48 registers per thread, we cannot run 3 blocks as max registers limit will be exceeded with the third block, therefore keep it less than equals to 42.
- Here LDS/FMA will drop from 2.0 to 1.125 and that will cause `Stall LG Throttle` drop near 0, this shifts the bottleneck to Stall MIO Throttle.
- Ceiling k3 = 1433.6 GFLOP/s
- 1000 GFLOP/s predicted with 1000 / 3967.51 = 25.2% cuBLAS.

- L1 Wavefronts Shared Excessive (>> 0 for As[tx][k], 0 for [32][33]) + Stall Short Scoreboard / Stall MIO Throttle.


