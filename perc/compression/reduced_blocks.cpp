// C ABI, independent reduced-multiplet Gram blocks. Row-major real float64.
// No magnetic indices, global state, or Python/PyTorch ABI dependency.
#include <cstddef>
extern "C" int perc_gram_add(const double* a, double* g, std::size_t rows, std::size_t cols) {
    if (!a || !g || !rows || !cols) return 1;
    for (std::size_t r=0;r<rows;++r) {
        const double* x=a+r*cols;
        for (std::size_t i=0;i<cols;++i) {
            const double v=x[i]; double* y=g+i*cols;
            for (std::size_t j=0;j<cols;++j) y[j]+=v*x[j];
        }
    }
    return 0;
}
