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
