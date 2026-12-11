#include <vector>
#include<chrono>
#include<cmath>
#include<cstdio>
#include<string>
#include <cstdlib>


void naive(const float* A, const float* B, float* C, int N){
    for(int i=0;i<N;i++){
        for(int j=0;j<N;j++){
            float sum = 0.0f;
            for(int k=0;k<N;k++){
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i* N +j]=sum;
        }
    }
}

void reordered(const float* A, const float* B, float* C, int N){

    for(int i=0;i<N;i++){
        for(int k=0;k<N;k++){
            float a=A[i * N + k];
            for(int j=0;j<N;j++){
                C[i * N + j] +=  a * B[k * N + j]; 
            }
        }
    }
}

void blocked(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N, int B_tile){
    int ii=0;
    int kk=0;
    int jj=0;
    for(ii=0;ii<N;ii+=B_tile){
        int i_end = (ii + B_tile < N) ? (ii + B_tile) : N;
        for(kk=0;kk<N;kk+=B_tile){
            int k_end = (kk + B_tile < N) ? (kk + B_tile) : N;
            for(jj=0;jj<N;jj+=B_tile){
                int j_end = (jj + B_tile < N) ? (jj + B_tile) : N;
                for(int i=ii;i<i_end;i++){
                    for(int k=kk;k<k_end;k++){
                        float a=A[i * N + k];
                        for(int j=jj;j<j_end;j++){
                            C[i * N + j] +=  a * B[k * N + j]; 
                        }
                    }
                }
            }
        }
    }
}

auto check_naive(const float* A, const float* B, float* C, int N){
    auto t0 = std::chrono::steady_clock::now();
    naive(A,B,C,N);
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    return sec;
}

auto check_reordered(const float* A, const float* B, float* C, int N){
    auto t0 = std::chrono::steady_clock::now();
    reordered(A,B,C,N);
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    return sec;
}

auto check_blocked(const float *A, const float *B, float *C,int N,int B_tile){
    auto t0 = std::chrono::steady_clock::now();
    blocked(A,B,C,N,B_tile);
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    return sec;
}


int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "naive";
    int N = (argc > 2) ? std::atoi(argv[2]) : 1024;
    int B_tile = (argc > 3) ? std::atoi(argv[3]) : 32;
    std::vector<float> A(N * N);
    std::vector<float> B(N * N);
    std::vector<float> C(N * N, 0.0f);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = ((i * 131 + j * 17) % 100) * 0.01f;
            B[i * N + j] = ((i * 29 + j * 73) % 100) * 0.01f;
        }
    }
    if (mode == "naive"){
        double sec = check_naive(A.data(), B.data(), C.data(), N);
        double gflops = (2.0 * N * N * N) / (sec * 1e9);
        double checksum=0.0;
        for (int idx = 0; idx < N * N; ++idx){
            checksum+=C[idx];
        }
        printf("%-10s N=%d  time=%.2f ms  GFLOP/s=%.2f  checksum=%.4f\n", mode.c_str(), N, sec * 1000.0, gflops, checksum);
    }else if (mode == "reordered"){
        double sec = check_reordered(A.data(), B.data(), C.data(), N);
        double gflops = (2.0 * N * N * N) / (sec * 1e9);
        double checksum=0.0;
        for (int idx = 0; idx < N * N; ++idx){
            checksum+=C[idx];
        }
        printf("%-10s N=%d  time=%.2f ms  GFLOP/s=%.2f  checksum=%.4f\n", mode.c_str(), N, sec * 1000.0, gflops, checksum);
    }else if(mode=="blocked"){
        double sec = check_blocked(A.data(), B.data(), C.data(), N, B_tile);
        double gflops = (2.0 * N * N * N) / (sec * 1e9);
        double checksum=0.0;
        for (int idx = 0; idx < N * N; ++idx){
            checksum+=C[idx];
        }
        printf("%-10s N=%d  time=%.2f ms  GFLOP/s=%.2f  checksum=%.4f\n", mode.c_str(), N, sec * 1000.0, gflops, checksum);
    }else if (mode == "verify"){
        // std::vector<float> C_naive(N * N, 0.0f);
        std::vector<float> C_blocked(N * N, 0.0f);

        std::vector<float> C_reordered(N * N, 0.0f);
        blocked(A.data(), B.data(), C_blocked.data(), N,B_tile);
        reordered(A.data(), B.data(), C_reordered.data(), N);
        float max_err = 0.0f;
        for (int idx = 0; idx < N * N; ++idx){
            float err = std::fabs(C_blocked[idx] - C_reordered[idx]);
            if (err > max_err){
                max_err=err;
            }
        }

        printf("verify N=%d  max_err=%.6e  %s\n", N, max_err, (max_err < 1e-3f) ? "PASS" : "FAIL");
        
    }


}
