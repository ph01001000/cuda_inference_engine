#pragma once
#include<cuda_runtime.h>


__global__ void sgemm_k0(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C, int N){

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < N){
        float sum = 0.0f;
        for(int k=0;k<N;k++){
            sum+=A[row * N + k] * B[k * N + col];
        }
        C[row * N + col]=sum;
    }

}

__global__ void sgemm_k1(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C, int N){
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < N){
        float sum = 0.0f;
        for(int k=0;k<N;k++){
            sum+=A[row * N + k] * B[k * N + col];
        }
        C[row * N + col]=sum;
    }
}

__global__ void sgemm_k2(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int N){
    __shared__ float As[32][32];
    __shared__ float Bs[32][32];

    int tileX = blockDim.x*blockIdx.x;
    int tileY = blockDim.y*blockIdx.y;
    
    int col = tileX + threadIdx.x;
    int row = tileY + threadIdx.y;
    
    float acc=0.0f;
    for(int k0=0;k0<N;k0+=32){
        int a_col = k0 + threadIdx.x;
        int b_row = k0 + threadIdx.y;
        if(row < N && a_col < N){
            As[threadIdx.y][threadIdx.x] = A[row * N + a_col];
        }else{
            As[threadIdx.y][threadIdx.x]=0.0f;
        }
        if (b_row < N && col < N){
            Bs[threadIdx.y][threadIdx.x] = B[b_row * N + col];
        }else{
            Bs[threadIdx.y][threadIdx.x]=0.0f;
        }
        __syncthreads();
        for(int k=0;k<32;k++){
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < N && col < N){
        C[row * N + col] = acc;
    }
}
// This is padded k2 even tho name is k2_conflict, that was just for benchmarking.
// __global__ void sgemm_k2_conflict(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int N){
//     __shared__ float As[32][32];
//     __shared__ float Bs[32][33];

//     int tileX = blockDim.x*blockIdx.x;
//     int tileY = blockDim.y*blockIdx.y;
    
//     int col = tileX + threadIdx.x;
//     int row = tileY + threadIdx.y;
    
//     float acc=0.0f;
//     for(int k0=0;k0<N;k0+=32){
//         int a_col = k0 + threadIdx.x;
//         int b_row = k0 + threadIdx.y;
//         if(row < N && a_col < N){
//             As[threadIdx.y][threadIdx.x] = A[row * N + a_col];
        // }else{
//             As[threadIdx.y][threadIdx.x]=0.0f;
//         }
//         if (b_row < N && col < N){
//             Bs[threadIdx.x][threadIdx.y] = B[b_row * N + col];
//         }else{
//             Bs[threadIdx.x][threadIdx.y]=0.0f;
//         }
//         __syncthreads();
//         for(int k=0;k<32;k++){
//             acc += As[threadIdx.y][k] * Bs[threadIdx.x][k];
//         }
//         __syncthreads();
//     }

//     if (row < N && col < N){
//         C[row * N + col] = acc;
//     }
// }

#define BM 64
#define BN 64
#define BK 8
#define TM 8

__global__ void sgemm_k3 (const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int N){
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x;

    int innerRowA = tid / BK;
    int innerColA = tid % BK;

    int innerRowB = tid / BN;
    int innerColB = tid % BN;

    int threadRow = tid / BN;
    int threadCol = tid % BN;

    int blockCol = blockIdx.x * BN;
    int blockRow = blockIdx.y * BM;

    float acc[TM];
    
    #pragma unroll
    for(int i=0;i<TM;i++){
        acc[i]=0.0f;
    }

    for(int k0=0;k0<N;k0+=BK){
        if ((blockRow + innerRowA) < N && (k0 + innerColA) < N){
            As[innerRowA][innerColA] =  A[(blockRow + innerRowA) * N + (k0 + innerColA)];
        }else{
            As[innerRowA][innerColA] =  0.0f;
        }
        if ((k0 + innerRowB) < N && (blockCol + innerColB) < N){
            Bs[innerRowB][innerColB] = B[(k0 + innerRowB) * N + (blockCol + innerColB)];
        }else{
            Bs[innerRowB][innerColB] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++){
            float b_val = Bs[k][threadCol];
            #pragma unroll
            for(int tm = 0; tm < TM; tm++){
                acc[tm] += As[threadRow * TM + tm][k] * b_val;
            }
        }
        __syncthreads();

    }
    #pragma unroll 
    for (int tm = 0; tm < TM; tm++){
        int c_row = blockRow + threadRow * TM + tm;
        int c_col = blockCol + threadCol;

        if (c_row < N && c_col < N){
            C[c_row * N + c_col] = acc[tm];
        }
    }
}