// Приклад 0. Характеристики відеокарти та нумерація потоків у ядрі.
// ex0_info.exe           - вивести інформацію
// ex0_info.exe --check   - код 0, якщо відеокарту можна використати, інакше 2
#include "../common/bench.h"

// Кожен потік записує 100 * (номер блоку) + (номер потоку в блоці).
__global__ void indexKernel(int* out) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;  // наскрізний номер потоку
    out[id] = blockIdx.x * 100 + threadIdx.x;
}

static void printIndexDemo() {
    const int blocks = 3, threads = 4, n = blocks * threads;
    int host[n];
    int* dev = nullptr;
    CHECK(cudaMalloc(&dev, n * sizeof(int)));
    indexKernel<<<blocks, threads>>>(dev);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(host, dev, n * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(dev));

    std::printf("\nKernel launch <<<%d blocks, %d threads>>>, value = 100*blockIdx + threadIdx:\n", blocks, threads);
    for (int i = 0; i < n; ++i) std::printf("%4d", host[i]);
    std::printf("\n");
}

int main(int argc, char** argv) {
    bool checkOnly = argc > 1 && std::strcmp(argv[1], "--check") == 0;

    std::printf("=== Example 0: device information ===\n");
    bool gpu = detectGpu();
    if (checkOnly) return gpu ? 0 : 2;

    std::printf("CPU threads (OpenMP): %d\n", omp_get_max_threads());
    std::printf("Built with CUDA runtime: %d.%d\n", CUDART_VERSION / 1000, CUDART_VERSION % 1000 / 10);

    int driver = 0;
    if (cudaDriverGetVersion(&driver) == cudaSuccess && driver > 0)
        std::printf("Driver supports CUDA:    %d.%d\n", driver / 1000, driver % 1000 / 10);

    if (gpu) {
        cudaDeviceProp p;
        CHECK(cudaGetDeviceProperties(&p, 0));
        // Частину характеристик CUDA 13 віддає лише через cudaDeviceGetAttribute.
        auto attribute = [](cudaDeviceAttr attr) {
            int value = 0;
            CHECK(cudaDeviceGetAttribute(&value, attr, 0));
            return value;
        };

        std::printf("\n%-34s %s\n", "Device name", p.name);
        std::printf("%-34s %d.%d\n", "Compute capability", p.major, p.minor);
        std::printf("%-34s %d\n", "Streaming multiprocessors (SM)", p.multiProcessorCount);
        std::printf("%-34s %d\n", "Warp size, threads", p.warpSize);
        std::printf("%-34s %d\n", "Max threads per block", p.maxThreadsPerBlock);
        std::printf("%-34s %zu MB\n", "Global memory", p.totalGlobalMem >> 20);
        std::printf("%-34s %d bit\n", "Memory bus width", p.memoryBusWidth);
        std::printf("%-34s %zu KB\n", "Shared memory per block", p.sharedMemPerBlock >> 10);
        std::printf("%-34s %d\n", "32-bit registers per block", p.regsPerBlock);
        std::printf("%-34s %d KB\n", "Constant memory", attribute(cudaDevAttrTotalConstantMemory) >> 10);
        std::printf("%-34s %d KB\n", "L2 cache", p.l2CacheSize >> 10);
        std::printf("%-34s %d MHz\n", "Max clock rate", attribute(cudaDevAttrClockRate) / 1000);
        std::printf("%-34s %s\n", "Kernel run time limit (TDR)", attribute(cudaDevAttrKernelExecTimeout) ? "yes" : "no");

        printIndexDemo();
    }

    if (argc < 2) {
        std::printf("\nPress Enter to exit...");
        std::getchar();
    }
    return 0;
}
