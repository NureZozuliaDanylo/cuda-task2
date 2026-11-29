// Спільні засоби всіх прикладів: перевірка помилок CUDA, перевірка відеокарти,
// вимірювання часу та виведення результатів (консоль і CSV).
#pragma once

#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Кожен виклик CUDA повертає код помилки; без перевірки помилки залишаються непомітними.
#define CHECK(call)                                                          \
    do {                                                                     \
        cudaError_t err_ = (call);                                           \
        if (err_ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,      \
                         __LINE__, cudaGetErrorString(err_));                \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// CUDA 13 не генерує код для GPU, старіших за Turing (compute capability 7.5).
constexpr int MIN_CC = CUDART_VERSION >= 13000 ? 75 : 61;

// Чи може ця програма використати відеокарту 0. Причину відмови виводить у консоль.
inline bool detectGpu() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        const char* text = cudaGetErrorString(err);  // зі старим драйвером рядок може бути відсутнім
        std::printf("GPU: not available (CUDA error %d: %s)\n", static_cast<int>(err), text ? text : "no description");
        std::printf("An NVIDIA GPU with driver %s or newer is required for this build.\n",
                    CUDART_VERSION >= 13000 ? "580" : "528");
        return false;
    }
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    if (p.major * 10 + p.minor < MIN_CC) {
        std::printf("GPU: %s, compute capability %d.%d is not supported by this build (needs %d.%d+)\n",
                    p.name, p.major, p.minor, MIN_CC / 10, MIN_CC % 10);
        return false;
    }
    std::printf("GPU: %s (compute capability %d.%d)\n", p.name, p.major, p.minor);
    return true;
}

// Медіана часу одного виконання f() у мілісекундах. Перший (прогрівальний) запуск не враховується.
// Один замір коротких функцій складається з кількох викликів (разом близько 1 мс), бо роздільна
// здатність таймера - 0,1 мкс. Заміри повторюються, доки не набереться 0,5 с (щонайменше 3).
template <class F>
double measure(F f) {
    auto timeOf = [&](int calls) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < calls; ++i) f();
        auto stop = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(stop - start).count();
    };
    f();
    const double once = timeOf(1);
    const int batch = once < 1.0 ? static_cast<int>(1.0 / std::max(once, 1e-4)) + 1 : 1;

    std::vector<double> times;
    double total = 0.0;
    while (times.size() < 3 || (total < 500.0 && times.size() < 101)) {
        double ms = timeOf(batch);
        times.push_back(ms / batch);
        total += ms;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

// Таблиця результатів одного прикладу: друкується в консоль і пишеться в <каталог>\<id>.csv.
// Прискорення кожного рядка рахується відносно рядка "cpu" того самого розміру.
class Report {
public:
    Report(const char* id, const char* title, int argc, char** argv)
        : interactive_(argc < 2), dir_(argc < 2 ? "." : argv[1]) {
        std::printf("=== %s ===\n", title);
        gpu_ = detectGpu();
        if (!gpu_) std::printf("Only the CPU and OpenMP variants will run.\n");
        std::printf("CPU threads (OpenMP): %d\n", omp_get_max_threads());

        std::string path = dir_ + "/" + id + ".csv";
        csv_ = std::fopen(path.c_str(), "w");
        if (!csv_) {
            std::fprintf(stderr, "Cannot create %s\n", path.c_str());
            std::exit(1);
        }
        std::fprintf(csv_, "size,implementation,ms,speedup,check\n");
    }

    bool gpu() const { return gpu_; }
    const std::string& dir() const { return dir_; }

    void row(const std::string& size, const char* impl, double ms, bool ok = true,
             const std::string& note = "") {
        if (size != size_) {
            size_ = size;
            cpuMs_ = 0.0;
            std::printf("\n%-12s %-16s %12s %9s  %s\n", "Size", "Implementation", "Time, ms", "Speedup", "Check");
        }
        if (std::strcmp(impl, "cpu") == 0) cpuMs_ = ms;
        double speedup = ms > 0.0 ? cpuMs_ / ms : 0.0;
        std::string check = ok ? "OK" : "MISMATCH";
        if (!note.empty()) check += " (" + note + ")";
        failed_ = failed_ || !ok;

        std::printf("%-12s %-16s %12.*f %8.2fx  %s\n", size.c_str(), impl, ms < 1.0 ? 5 : 3, ms,
                    speedup, check.c_str());
        std::fprintf(csv_, "%s,%s,%.6f,%.4f,%s\n", size.c_str(), impl, ms, speedup, ok ? "OK" : "MISMATCH");
        std::fflush(stdout);
    }

    // Код завершення програми: 0 - усі перевірки пройдено.
    int finish() {
        std::fclose(csv_);
        std::printf("\n%s\n", failed_ ? "SOME RESULTS DO NOT MATCH THE CPU VERSION"
                                      : "All results match the CPU version.");
        if (interactive_) {  // запуск подвійним клацанням: не закривати вікно одразу
            std::printf("Press Enter to exit...");
            std::getchar();
        }
        return failed_ ? 1 : 0;
    }

private:
    bool interactive_;
    bool gpu_ = false;
    bool failed_ = false;
    std::string dir_;
    std::string size_;
    double cpuMs_ = 0.0;
    FILE* csv_ = nullptr;
};
