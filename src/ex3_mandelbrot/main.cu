// Приклад 3. Множина Мандельброта: незалежні пікселі з різною кількістю обчислень.
// Параметри області передаються ядру через константну пам'ять.
#include "../common/bench.h"

#include <cmath>

constexpr int MAX_ITER = 1000;

struct View {
    float x0, y0, dx, dy;
};
__constant__ View gView;  // константна пам'ять GPU: лише читання з ядра

// Та сама функція компілюється для CPU і для GPU.
__host__ __device__ inline int mandel(int px, int py, const View& v) {
    float cr = v.x0 + px * v.dx, ci = v.y0 + py * v.dy;
    float x = 0.0f, y = 0.0f;
    int i = 0;
    while (i < MAX_ITER && x * x + y * y <= 4.0f) {
        float t = x * x - y * y + cr;
        y = 2.0f * x * y + ci;
        x = t;
        ++i;
    }
    return i;
}

__global__ void mandelKernel(int w, int h, int* out) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px < w && py < h) out[py * w + px] = mandel(px, py, gView);
}

// Зберігає кількості ітерацій як кольорове зображення BMP (24 біти).
static void saveBmp(const std::string& name, int w, int h, const std::vector<int>& it) {
    FILE* f = std::fopen(name.c_str(), "wb");
    if (!f) return;
    int rowBytes = (w * 3 + 3) / 4 * 4;
    unsigned char head[54] = {'B', 'M'};
    auto put = [&](int off, int v) {
        for (int i = 0; i < 4; ++i) head[off + i] = static_cast<unsigned char>(v >> (8 * i));
    };
    put(2, 54 + rowBytes * h);
    put(10, 54);
    put(14, 40);
    put(18, w);
    put(22, h);
    head[26] = 1;
    head[28] = 24;
    std::fwrite(head, 1, sizeof(head), f);

    std::vector<unsigned char> line(rowBytes, 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int v = it[static_cast<size_t>(y) * w + x];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            if (v < MAX_ITER) {
                float t = std::log(static_cast<float>(v)) / std::log(static_cast<float>(MAX_ITER));
                r = 9.0f * (1 - t) * t * t * t;
                g = 15.0f * (1 - t) * (1 - t) * t * t;
                b = 8.5f * (1 - t) * (1 - t) * (1 - t) * t;
            }
            line[x * 3] = static_cast<unsigned char>(255 * std::min(b, 1.0f));
            line[x * 3 + 1] = static_cast<unsigned char>(255 * std::min(g, 1.0f));
            line[x * 3 + 2] = static_cast<unsigned char>(255 * std::min(r, 1.0f));
        }
        std::fwrite(line.data(), 1, rowBytes, f);
    }
    std::fclose(f);
}

static void run(Report& report, int w, int h) {
    const std::string size = std::to_string(w) + "x" + std::to_string(h);
    const View v{-2.2f, -1.2f, 3.0f / w, 2.4f / h};
    std::vector<int> ref(static_cast<size_t>(w) * h), out(ref.size());

    report.row(size, "cpu", measure([&] {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) ref[static_cast<size_t>(y) * w + x] = mandel(x, y, v);
    }));

    // Статичний розподіл: кожен потік отримує суцільну смугу рядків, смуги мають різну складність.
    double ms = measure([&] {
#pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) out[static_cast<size_t>(y) * w + x] = mandel(x, y, v);
    });
    report.row(size, "openmp_static", ms, out == ref);

    // Динамічний розподіл: вільний потік бере наступний рядок.
    ms = measure([&] {
#pragma omp parallel for schedule(dynamic)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) out[static_cast<size_t>(y) * w + x] = mandel(x, y, v);
    });
    report.row(size, "openmp_dynamic", ms, out == ref);

    if (w == 1600) saveBmp(report.dir() + "/mandelbrot.bmp", w, h, ref);
    if (!report.gpu()) return;

    int* dev = nullptr;
    const size_t bytes = ref.size() * sizeof(int);
    CHECK(cudaMalloc(&dev, bytes));
    CHECK(cudaMemcpyToSymbol(gView, &v, sizeof(View)));
    const dim3 block(16, 16), grid((w + 15) / 16, (h + 15) / 16);

    auto kernel = [&] {
        mandelKernel<<<grid, block>>>(w, h, dev);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
    };
    // GPU об'єднує множення і додавання в одну команду FMA (одне округлення замість двох),
    // тому біля межі множини кількість ітерацій окремих пікселів відрізняється від CPU.
    auto check = [&](double milliseconds, const char* impl) {
        size_t diff = 0;
        for (size_t i = 0; i < ref.size(); ++i) diff += ref[i] != out[i];
        double percent = 100.0 * diff / ref.size();
        char note[32];
        std::snprintf(note, sizeof(note), "differs %.2f%%", percent);
        report.row(size, impl, milliseconds, percent < 2.0, note);
    };

    ms = measure([&] {
        kernel();
        CHECK(cudaMemcpy(out.data(), dev, bytes, cudaMemcpyDeviceToHost));
    });
    check(ms, "gpu_total");

    ms = measure(kernel);
    std::fill(out.begin(), out.end(), 0);
    CHECK(cudaMemcpy(out.data(), dev, bytes, cudaMemcpyDeviceToHost));
    check(ms, "gpu_kernel");

    CHECK(cudaFree(dev));
}

int main(int argc, char** argv) {
    Report report("ex3", "Example 3: Mandelbrot set, up to 1000 iterations (float)", argc, argv);
    run(report, 800, 600);
    run(report, 1600, 1200);
    run(report, 3200, 2400);
    return report.finish();
}
