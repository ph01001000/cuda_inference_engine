#include<cuda_runtime.h>
#include<cublas_v2.h>
#include<cstdio>
#include<cstdlib>
#include<cmath>
#include<vector>
#include<string>
#include "kernels.cuh"
#include <cuda/cmath>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)


#define CUBLAS_CHECK(call) do { \
    cublasStatus_t s = (call); \
    if (s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error at %s:%d: status %d\n", __FILE__, __LINE__, (int)s); exit(EXIT_FAILURE); \
    } \
} while (0)

void cpu_matmul_ref(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N){
    for(int i=0;i<N;i++){
        for(int k=0;k<N;k++){
            float a=A[i * N + k];
            for(int j=0;j<N;j++){
                C[i * N + j] +=  a * B[k * N + j]; 
            }
        }
    }
}
int main(int argc, char** argv){
    std::string mode = (argc > 1) ? argv[1] : "cublas";
    int N = (argc > 2) ? std::atoi(argv[2]) : 2048;

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;
    std::vector<float> h_A(N * N), h_B(N * N), h_C(N * N, 0.0f);
    size_t bytes = (size_t)N * N * sizeof(float);
    std::srand(42);
    for (int idx = 0; idx < N * N; ++idx) {
        h_A[idx] = ((float)std::rand() / (float)RAND_MAX) - 0.5f;
        h_B[idx] = ((float)std::rand() / (float)RAND_MAX) - 0.5f;
}

    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));


    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    float alpha = 1.0f, beta = 0.0f;


    if (mode == "verify"){
        std::vector<float> h_C_ref(N * N, 0.0f);
        cpu_matmul_ref(h_A.data(), h_B.data(), h_C_ref.data(), N);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N);
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        float max_err=0.0f;
        for (int idx = 0; idx < N * N; ++idx){
            float err = std::fabs(h_C_ref[idx] - h_C[idx]);
            if (err > max_err){
                max_err=err;
            }
        }

        printf("verify N=%d  max_err=%.6e  %s\n", N, max_err, (max_err < 1e-3f) ? "PASS" : "FAIL");



    }else if (mode == "cublas"){
        for (int w = 0; w < 5; ++w){
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N);
        }
        float total_ms=0.0f;
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        cudaEventRecord(start);
        for (int r = 0; r < 20; ++r){
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N);
        }
        cudaEventRecord(stop);
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        double avg_ms = total_ms / 20.0;
        double gflops = (2.0 * N * N * N) / ((avg_ms / 1000.0) * 1e9);
        double pct_peak = (gflops / 6451.20) * 100.0;
        double checksum=0.0;
        for (int idx = 0; idx < N * N; ++idx){
            checksum+=h_C[idx];
        }
        printf("%-10s N=%d  avg_ms=%.2f ms  GFLOP/s=%.2f  checksum=%.4f pct_peak=%.2f%%\n", mode.c_str(), N, avg_ms, gflops, checksum,pct_peak);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);


    }else if (mode == "k0"){
        dim3 block(32, 32);
        dim3 grid(cuda::ceil_div(N, block.x), cuda::ceil_div(N,block.y));
        sgemm_k0<<<grid, block>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        std::vector<float> h_C_ref(N * N, 0.0f);
        float* d_C_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_C_ref, bytes));
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C_ref, N));
        CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_C_ref));
        float max_err=0.0f;
        for (int idx = 0; idx < N * N; ++idx){
            float err = std::fabs(h_C[idx] - h_C_ref[idx]);
            if (err > max_err){
                max_err=err;
            }
        }
        
        printf("verify N=%d  max_err=%.6e  %s\n", N, max_err, (max_err < 1e-3f) ? "PASS" : "FAIL");
        if (max_err>=1e-3f){
            exit(EXIT_FAILURE);
        }

        for(int i=0;i<5;i++){
            sgemm_k0<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        float total_ms=0.0f;
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < 20; ++r){
           sgemm_k0<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        double avg_ms = total_ms / 20.0;
        double gflops = (2.0 * N * N * N) / ((avg_ms / 1000.0) * 1e9);
        double pct_peak = (gflops / 6451.20) * 100.0;
        double checksum=0.0;
        for (int idx = 0; idx < N * N; ++idx){
            checksum+=h_C[idx];
        }

        printf("%-10s N=%d  avg_ms=%.2f ms  GFLOP/s=%.2f  checksum=%.4f pct_peak=%.2f%%\n", mode.c_str(), N, avg_ms, gflops, checksum,pct_peak);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

    }else if (mode == "k1"){
        dim3 block(32, 32);
        dim3 grid(cuda::ceil_div(N, block.x), cuda::ceil_div(N,block.y));
        sgemm_k1<<<grid, block>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        std::vector<float> h_C_ref(N * N, 0.0f);
        float* d_C_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_C_ref, bytes));
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C_ref, N));
        CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_C_ref));
        float max_err=0.0f;
        for (int idx = 0; idx < N * N; ++idx){
            float err = std::fabs(h_C[idx] - h_C_ref[idx]);
            if (err > max_err){
                max_err=err;
            }
        }
        
        printf("verify N=%d  max_err=%.6e  %s\n", N, max_err, (max_err < 1e-3f) ? "PASS" : "FAIL");
         if (max_err>= 1e-3f){
            exit(EXIT_FAILURE);
        }


        for(int i=0;i<5;i++){
            sgemm_k1<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        float total_ms=0.0f;
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < 20; ++r){
           sgemm_k1<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        double avg_ms = total_ms / 20.0;
        double gflops = (2.0 * N * N * N) / ((avg_ms / 1000.0) * 1e9);
        double pct_peak = (gflops / 6451.20) * 100.0;
        double checksum=0.0;
        for (int idx = 0; idx < N * N; ++idx){
            checksum+=h_C[idx];
        }

        printf("%-10s N=%d  avg_ms=%.2f ms  GFLOP/s=%.2f  checksum=%.4f pct_peak=%.2f%%\n", mode.c_str(), N, avg_ms, gflops, checksum,pct_peak);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

    }else if (mode=="k2"){
        dim3 block(32, 32);
        dim3 grid(cuda::ceil_div(N, block.x), cuda::ceil_div(N,block.y));

        sgemm_k2<<<grid, block>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        std::vector<float> h_C_ref(N * N, 0.0f);
        float* d_C_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_C_ref, bytes));
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C_ref, N));
        CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_C_ref));
        float max_err=0.0f;
        for (int idx = 0; idx < N * N; ++idx){
            float err = std::fabs(h_C[idx] - h_C_ref[idx]);
            if (err > max_err){
                max_err=err;
            }
        }
        
        printf("verify N=%d  max_err=%.6e  %s\n", N, max_err, (max_err < 1e-3f) ? "PASS" : "FAIL");
         if (max_err>= 1e-3f){
            exit(EXIT_FAILURE);
        }


        for(int i=0;i<5;i++){
            sgemm_k2<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        float total_ms=0.0f;
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < 20; ++r){
           sgemm_k2<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        double avg_ms = total_ms / 20.0;
        double gflops = (2.0 * N * N * N) / ((avg_ms / 1000.0) * 1e9);
        double pct_peak = (gflops / 6451.20) * 100.0;
        double checksum=0.0;
        for (int idx = 0; idx < N * N; ++idx){
            checksum+=h_C[idx];
        }

        printf("%-10s N=%d  avg_ms=%.2f ms  GFLOP/s=%.2f  checksum=%.4f pct_peak=%.2f%%\n", mode.c_str(), N, avg_ms, gflops, checksum,pct_peak);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }else if(mode=="k2_conflict"){
        dim3 block(32, 32);
        dim3 grid(cuda::ceil_div(N, block.x), cuda::ceil_div(N,block.y));

        sgemm_k2_conflict<<<grid, block>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        std::vector<float> h_C_ref(N * N, 0.0f);
        float* d_C_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_C_ref, bytes));
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C_ref, N));
        CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_C_ref));
        float max_err=0.0f;
        for (int idx = 0; idx < N * N; ++idx){
            float err = std::fabs(h_C[idx] - h_C_ref[idx]);
            if (err > max_err){
                max_err=err;
            }
        }
        
        printf("verify N=%d  max_err=%.6e  %s\n", N, max_err, (max_err < 1e-3f) ? "PASS" : "FAIL");
         if (max_err>= 1e-3f){
            exit(EXIT_FAILURE);
        }


        for(int i=0;i<5;i++){
            sgemm_k2_conflict<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        float total_ms=0.0f;
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < 20; ++r){
           sgemm_k2_conflict<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        double avg_ms = total_ms / 20.0;
        double gflops = (2.0 * N * N * N) / ((avg_ms / 1000.0) * 1e9);
        double pct_peak = (gflops / 6451.20) * 100.0;
        double checksum=0.0;
        for (int idx = 0; idx < N * N; ++idx){
            checksum+=h_C[idx];
        }

        printf("%-10s N=%d  avg_ms=%.2f ms  GFLOP/s=%.2f  checksum=%.4f pct_peak=%.2f%%\n", mode.c_str(), N, avg_ms, gflops, checksum,pct_peak);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }else if(mode=="k3"){
        dim3 block(512);
        dim3 grid(cuda::ceil_div(N, BN), cuda::ceil_div(N, BM));

        sgemm_k3<<<grid, block>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        std::vector<float> h_C_ref(N * N, 0.0f);
        float* d_C_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_C_ref, bytes));
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C_ref, N));
        CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_C_ref));
        float max_err=0.0f;
        for (int idx = 0; idx < N * N; ++idx){
            float err = std::fabs(h_C[idx] - h_C_ref[idx]);
            if (err > max_err){
                max_err=err;
            }
        }
        
        printf("verify N=%d  max_err=%.6e  %s\n", N, max_err, (max_err < 1e-3f) ? "PASS" : "FAIL");
         if (max_err>= 1e-3f){
            exit(EXIT_FAILURE);
        }


        for(int i=0;i<5;i++){
            sgemm_k3<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        float total_ms=0.0f;
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < 20; ++r){
           sgemm_k3<<<grid, block>>>(d_A, d_B, d_C, N);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        double avg_ms = total_ms / 20.0;
        double gflops = (2.0 * N * N * N) / ((avg_ms / 1000.0) * 1e9);
        double pct_peak = (gflops / 6451.20) * 100.0;
        double checksum=0.0;
        for (int idx = 0; idx < N * N; ++idx){
            checksum+=h_C[idx];
        }

        printf("%-10s N=%d  avg_ms=%.2f ms  GFLOP/s=%.2f  checksum=%.4f pct_peak=%.2f%%\n", mode.c_str(), N, avg_ms, gflops, checksum,pct_peak);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    cublasDestroy(handle);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}
