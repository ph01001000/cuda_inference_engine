NVCC = nvcc
FLAGS = -arch=sm_86 -O3 -lineinfo --ptxas-options=-v -lcublas

build:
	$(NVCC) $(FLAGS) cuda/sgemm_bench.cu -o cuda/sgemm_bench
