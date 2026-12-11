#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int smClockKHz = 0;
    int memClockKHz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&smClockKHz, cudaDevAttrClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev));

    // Peak DRAM bandwidth (GB/s): 2x for DDR * (busWidth / 8) bytes per cycle
    double peakBwGBs = 2.0 * static_cast<double>(memClockKHz) * 1e3 *
                       (prop.memoryBusWidth / 8.0) / 1e9;

    // Ampere sm_86 has 128 FP32 CUDA cores per SM, 2 FLOPs/clock (FMA)
    double peakFp32Gflops = static_cast<double>(prop.multiProcessorCount) * 128.0 *
                            2.0 * (static_cast<double>(smClockKHz) * 1e3) / 1e9;

    double ridgePoint = peakFp32Gflops / peakBwGBs;

    printf("Device:                 %s\n", prop.name);
    printf("Compute Capability:     %d.%d\n", prop.major, prop.minor);
    printf("SM Count:               %d\n", prop.multiProcessorCount);
    printf("Warp Size:              %d\n", prop.warpSize);
    printf("Max Threads / Block:    %d\n", prop.maxThreadsPerBlock);
    printf("Max Threads / SM:       %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Shared Mem / Block:     %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Shared Mem / SM:        %zu KB\n", prop.sharedMemPerMultiprocessor / 1024);
    printf("Registers / SM:         %d\n", prop.regsPerMultiprocessor);
    printf("L2 Cache Size:          %d KB\n", prop.l2CacheSize / 1024);
    printf("Total VRAM:             %.2f MiB\n", prop.totalGlobalMem / (1024.0 * 1024.0));
    printf("Memory Bus Width:       %d-bit\n", prop.memoryBusWidth);
    printf("SM Boost Clock:         %.2f MHz\n", smClockKHz / 1000.0);
    printf("Memory Clock:           %.2f MHz\n", memClockKHz / 1000.0);
    printf("----------------------------------------\n");
    printf("Peak DRAM Bandwidth:    %.2f GB/s\n", peakBwGBs);
    printf("Peak FP32 Compute:      %.2f GFLOP/s\n", peakFp32Gflops);
    printf("FP32 Ridge Point:       %.2f FLOP/byte\n", ridgePoint);

    return 0;
}