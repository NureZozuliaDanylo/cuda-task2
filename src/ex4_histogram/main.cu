// Приклад 4. Гістограма байтів: багато потоків змінюють спільні лічильники.
// GPU: атомарні операції над глобальною пам'яттю та локальні гістограми у спільній пам'яті блоку.
#include "../common/bench.h"

constexpr int BINS = 256;
constexpr int BLOCK = 256;        // потоків у блоці
constexpr int PER_THREAD = 256;   // елементів на один потік

// Усі потоки атомарно збільшують лічильники в глобальній пам'яті: простий, але конфліктний варіант.
__global__ void histAtomic(const unsigned char* data, int n, unsigned int* hist) {
    int start = blockIdx.x * BLOCK * PER_THREAD + threadIdx.x;
    for (int i = 0, pos = start; i < PER_THREAD && pos < n; ++i, pos += BLOCK)
        atomicAdd(&hist[data[pos]], 1u);
}

// Кожен блок накопичує власну гістограму в shared-пам'яті, а в глобальну додає один раз.
__global__ void histShared(const unsigned char* data, int n, unsigned int* hist) {
    __shared__ unsigned int local[BINS];
    for (int b = threadIdx.x; b < BINS; b += BLOCK) local[b] = 0;
    __syncthreads();  // лічильники обнулені всіма потоками

    int start = blockIdx.x * BLOCK * PER_THREAD + threadIdx.x;
    for (int i = 0, pos = start; i < PER_THREAD && pos < n; ++i, pos += BLOCK)
        atomicAdd(&local[data[pos]], 1u);
    __syncthreads();  // блок дорахував свою частину даних

    for (int b = threadIdx.x; b < BINS; b += BLOCK) atomicAdd(&hist[b], local[b]);
}

static void histCpu(const unsigned char* data, int n, unsigned int* hist) {
    std::fill(hist, hist + BINS, 0u);
    for (int i = 0; i < n; ++i) ++hist[data[i]];
}

static void histOmp(const unsigned char* data, int n, unsigned int* hist) {
    std::fill(hist, hist + BINS, 0u);
#pragma omp parallel
    {
        unsigned int local[BINS] = {};  // у кожного потоку власна гістограма: без гонок
#pragma omp for nowait
        for (int i = 0; i < n; ++i) ++local[data[i]];
#pragma omp critical
        for (int b = 0; b < BINS; ++b) hist[b] += local[b];
    }
}

static void run(Report& report, int n) {
    const std::string size = std::to_string(n);
    std::vector<unsigned char> data(n);
    unsigned int seed = 2463534242u;  // генератор xorshift32: однакові дані при кожному запуску
    for (unsigned char& value : data) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        value = static_cast<unsigned char>(seed >> 24);
    }
    std::vector<unsigned int> ref(BINS), out(BINS);

    report.row(size, "cpu", measure([&] { histCpu(data.data(), n, ref.data()); }));
    double ms = measure([&] { histOmp(data.data(), n, out.data()); });
    report.row(size, "openmp", ms, out == ref);
    if (!report.gpu()) return;

    unsigned char* dData = nullptr;
    unsigned int* dHist = nullptr;
    CHECK(cudaMalloc(&dData, n));
    CHECK(cudaMalloc(&dHist, BINS * sizeof(unsigned int)));
    const int blocks = (n + BLOCK * PER_THREAD - 1) / (BLOCK * PER_THREAD);

    for (bool shared : {false, true}) {
        auto kernel = [&] {
            CHECK(cudaMemset(dHist, 0, BINS * sizeof(unsigned int)));
            if (shared) histShared<<<blocks, BLOCK>>>(dData, n, dHist);
            else        histAtomic<<<blocks, BLOCK>>>(dData, n, dHist);
            CHECK(cudaGetLastError());
            CHECK(cudaDeviceSynchronize());
        };
        auto full = [&] {
            CHECK(cudaMemcpy(dData, data.data(), n, cudaMemcpyHostToDevice));
            kernel();
            CHECK(cudaMemcpy(out.data(), dHist, BINS * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        };
        std::fill(out.begin(), out.end(), 0u);
        ms = measure(full);
        report.row(size, shared ? "gpu_shared" : "gpu_atomic", ms, out == ref);

        ms = measure(kernel);
        std::fill(out.begin(), out.end(), 0u);
        CHECK(cudaMemcpy(out.data(), dHist, BINS * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        report.row(size, shared ? "kernel_shared" : "kernel_atomic", ms, out == ref);
    }

    CHECK(cudaFree(dData));
    CHECK(cudaFree(dHist));
}

int main(int argc, char** argv) {
    Report report("ex4", "Example 4: histogram of bytes, 256 bins", argc, argv);
    for (int n : {1 << 16, 1 << 20, 1 << 24, 1 << 26}) run(report, n);
    return report.finish();
}
