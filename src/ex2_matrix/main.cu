// Приклад 2. Множення квадратних матриць C = A * B (float).
// GPU: простий варіант (дані лише з глобальної пам'яті) та блоковий зі спільною (shared) пам'яттю.
#include "../common/bench.h"

#include <cmath>

constexpr int TILE = 16;  // блок потоків TILE x TILE і така ж плитка матриці

// Кожен потік обчислює один елемент C, читаючи рядок A та стовпець B з глобальної пам'яті.
__global__ void mulNaive(int n, const float* a, const float* b, float* c) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;
    float sum = 0.0f;  // sum зберігається в регістрі потоку
    for (int k = 0; k < n; ++k) sum += a[row * n + k] * b[k * n + col];
    c[row * n + col] = sum;
}

// Плитки A та B завантажуються в спільну пам'ять блоку: кожен елемент читається з глобальної
// пам'яті один раз, а використовується TILE потоками. n має бути кратним TILE.
__global__ void mulShared(int n, const float* a, const float* b, float* c) {
    __shared__ float sa[TILE][TILE];
    __shared__ float sb[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;
    float sum = 0.0f;
    for (int t = 0; t < n / TILE; ++t) {
        sa[ty][tx] = a[row * n + t * TILE + tx];
        sb[ty][tx] = b[(t * TILE + ty) * n + col];
        __syncthreads();  // чекаємо, доки обидві плитки заповнені всіма потоками
        for (int k = 0; k < TILE; ++k) sum += sa[ty][k] * sb[k][tx];
        __syncthreads();  // не перезаписувати плитки, доки інші потоки їх читають
    }
    c[row * n + col] = sum;
}

// Порядок циклів i-k-j: обидві матриці читаються послідовно, що добре використовує кеш CPU.
static void mulCpu(int n, const float* a, const float* b, float* c, bool parallel) {
#pragma omp parallel for if (parallel)
    for (int i = 0; i < n; ++i) {
        float* row = c + static_cast<size_t>(i) * n;
        for (int j = 0; j < n; ++j) row[j] = 0.0f;
        for (int k = 0; k < n; ++k) {
            float v = a[static_cast<size_t>(i) * n + k];
            const float* bk = b + static_cast<size_t>(k) * n;
            for (int j = 0; j < n; ++j) row[j] += v * bk[j];
        }
    }
}

static bool same(const std::vector<float>& ref, const std::vector<float>& out) {
    for (size_t i = 0; i < ref.size(); ++i)
        if (std::fabs(ref[i] - out[i]) > 1e-3f * std::max(1.0f, std::fabs(ref[i]))) return false;
    return true;
}

static void run(Report& report, int n) {
    const std::string size = std::to_string(n);
    const size_t count = static_cast<size_t>(n) * n, bytes = count * sizeof(float);
    std::vector<float> a(count), b(count), ref(count), out(count);
    for (size_t i = 0; i < count; ++i) {
        a[i] = (i % 7) * 0.5f;
        b[i] = (i % 5) * 0.25f;
    }

    report.row(size, "cpu", measure([&] { mulCpu(n, a.data(), b.data(), ref.data(), false); }));
    double ms = measure([&] { mulCpu(n, a.data(), b.data(), out.data(), true); });
    report.row(size, "openmp", ms, same(ref, out));
    if (!report.gpu()) return;

    float *da, *db, *dc;
    CHECK(cudaMalloc(&da, bytes));
    CHECK(cudaMalloc(&db, bytes));
    CHECK(cudaMalloc(&dc, bytes));
    const dim3 block(TILE, TILE), grid(n / TILE, n / TILE);  // двовимірна сітка блоків

    for (bool shared : {false, true}) {
        auto kernel = [&] {
            if (shared) mulShared<<<grid, block>>>(n, da, db, dc);
            else        mulNaive<<<grid, block>>>(n, da, db, dc);
            CHECK(cudaGetLastError());
            CHECK(cudaDeviceSynchronize());
        };
        auto full = [&] {
            CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
            kernel();
            CHECK(cudaMemcpy(out.data(), dc, bytes, cudaMemcpyDeviceToHost));
        };
        std::fill(out.begin(), out.end(), 0.0f);
        ms = measure(full);
        report.row(size, shared ? "gpu_shared" : "gpu_naive", ms, same(ref, out));

        ms = measure(kernel);
        std::fill(out.begin(), out.end(), 0.0f);
        CHECK(cudaMemcpy(out.data(), dc, bytes, cudaMemcpyDeviceToHost));
        report.row(size, shared ? "kernel_shared" : "kernel_naive", ms, same(ref, out));
    }

    CHECK(cudaFree(da));
    CHECK(cudaFree(db));
    CHECK(cudaFree(dc));
}

int main(int argc, char** argv) {
    Report report("ex2", "Example 2: matrix multiplication (float)", argc, argv);
    for (int n : {256, 512, 1024, 2048}) run(report, n);
    return report.finish();
}
