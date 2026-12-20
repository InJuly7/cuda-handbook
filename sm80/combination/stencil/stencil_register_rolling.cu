/* demo-meta
{
  "id": "sm80.combination.stencil.stencil_register_rolling",
  "title": "Rolling stencil register tile",
  "stage": "sm80",
  "kind": "combination",
  "topic": "stencil",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "One thread sweeps z; previous, current and next input values are rolled through registers across iterations."
  ],
  "prerequisites": [
    "sm80.combination.stencil.stencil_shared_plane",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    201,
    205
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void stencil_register_rolling_kernel(const int* in, int* out) {
    __shared__ int plane[30];
    int t = threadIdx.x, x = t % 6, y = t / 6;
    int previous = 0, current = (t < 30) ? in[t] : 0, next = (t < 30) ? in[t + 30] : 0;
    for (int z = 0; z < 5; ++z) {
        if (t < 30) plane[t] = current;
        __syncthreads();
        if (t < 30) {
            int value = current;
            if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
                value = 2 * current + plane[t - 1] + plane[t + 1] + plane[t - 6] + plane[t + 6] + previous + next;
            out[z * 30 + t] = value;
        }
        __syncthreads();
        // 在寄存器中滚动更新三个 z 平面的值, 每次只加载下一个平面的新值.
        previous = current;
        current = next;
        next = (t < 30 && z + 2 < 5) ? in[(z + 2) * 30 + t] : 0;
    }
}
int main() {
    int source[150]{}, result[150]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 150; ++i) source[i] = (i * 7) % 19;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    stencil_register_rolling_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) {
        int x = i % 6, y = (i / 6) % 5, z = i / 30;
        int ref = source[i];
        if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
            ref = 2 * source[i] + source[i - 1] + source[i + 1] + source[i - 6] + source[i + 6] + source[i - 30] + source[i + 30];
        return ref;
    });
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
