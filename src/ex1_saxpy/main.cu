// Приклад 1. SAXPY: r[i] = a * x[i] + y[i].
// Варіанти: один потік CPU, OpenMP, GPU зі звичайною та з закріпленою (pinned) пам'яттю хоста,
// а також лише ядро без копіювання.
#include "../common/bench.h"

constexpr float A = 3.0f;
constexpr int BLOCK = 256;  // потоків у блоці

// Один потік GPU обчислює один елемент.
__global__ void saxpyKernel(int n, float a, const float* x, const float* y, float* r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = a * x[i] + y[i];  // потоків запущено не менше n, зайві нічого не роблять
}

static void saxpyCpu(int n, const float* x, const float* y, float* r) {
    for (int i = 0; i < n; ++i) r[i] = A * x[i] + y[i];
}

static void saxpyOmp(int n, const float* x, const float* y, float* r) {
#pragma omp parallel for
    for (int i = 0; i < n; ++i) r[i] = A * x[i] + y[i];
}

static void run(Report& report, int n) {
    const std::string size = std::to_string(n);
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> x(n), y(n), ref(n), out(n);
    for (int i = 0; i < n; ++i) {
        x[i] = static_cast<float>(i % 100);
        y[i] = static_cast<float>(i % 7);
    }

    report.row(size, "cpu", measure([&] { saxpyCpu(n, x.data(), y.data(), ref.data()); }));
    double ms = measure([&] { saxpyOmp(n, x.data(), y.data(), out.data()); });
    report.row(size, "openmp", ms, out == ref);
    if (!report.gpu()) return;

    float *dx, *dy, *dr;  // глобальна пам'ять GPU
    CHECK(cudaMalloc(&dx, bytes));
    CHECK(cudaMalloc(&dy, bytes));
    CHECK(cudaMalloc(&dr, bytes));

    auto kernel = [&] {
        saxpyKernel<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(n, A, dx, dy, dr);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());  // запуск ядра асинхронний: чекаємо завершення
    };
    // Повний цикл роботи з GPU: копіювання даних, обчислення, копіювання результату.
    auto full = [&](const float* hx, const float* hy, float* hr) {
        CHECK(cudaMemcpy(dx, hx, bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dy, hy, bytes, cudaMemcpyHostToDevice));
        kernel();
        CHECK(cudaMemcpy(hr, dr, bytes, cudaMemcpyDeviceToHost));
    };

    std::fill(out.begin(), out.end(), 0.0f);
    ms = measure([&] { full(x.data(), y.data(), out.data()); });
    report.row(size, "gpu_total", ms, out == ref);

    // Закріплена (page-locked) пам'ять хоста: копіюється напряму, без проміжного буфера драйвера.
    float *px, *py, *pr;
    CHECK(cudaMallocHost(&px, bytes));
    CHECK(cudaMallocHost(&py, bytes));
    CHECK(cudaMallocHost(&pr, bytes));
    std::memcpy(px, x.data(), bytes);
    std::memcpy(py, y.data(), bytes);
    ms = measure([&] { full(px, py, pr); });
    report.row(size, "gpu_pinned", ms, std::equal(ref.begin(), ref.end(), pr));

    ms = measure(kernel);  // дані вже в пам'яті GPU
    std::fill(out.begin(), out.end(), 0.0f);
    CHECK(cudaMemcpy(out.data(), dr, bytes, cudaMemcpyDeviceToHost));
    report.row(size, "gpu_kernel", ms, out == ref);

    CHECK(cudaFreeHost(px));
    CHECK(cudaFreeHost(py));
    CHECK(cudaFreeHost(pr));
    CHECK(cudaFree(dx));
    CHECK(cudaFree(dy));
    CHECK(cudaFree(dr));
}

int main(int argc, char** argv) {
    Report report("ex1", "Example 1: SAXPY, r = a*x + y (float)", argc, argv);
    for (int n : {1000, 10000, 100000, 1000000, 10000000, 50000000}) run(report, n);
    return report.finish();
}
