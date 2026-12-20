/* demo-meta
{
  "id": "sm80.combination.stencil.stencil_shared_plane",
  "title": "Shared-memory stencil plane",
  "stage": "sm80",
  "kind": "combination",
  "topic": "stencil",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each block stages one complete xy plane and reads adjacent z planes; all lanes synchronize before using shared neighbors."
  ],
  "prerequisites": [
    "sm80.combination.stencil.stencil_3d",
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    197,
    200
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

__global__ void stencil_shared_plane_kernel(const int* in, int* out) {
    // 当前 xy 平面通过 shared memory 复用, 相邻 z 平面直接读取.
    __shared__ int plane[30];
    int t = threadIdx.x, z = blockIdx.x;
    if (t < 30) plane[t] = in[z * 30 + t];
    __syncthreads();
    if (t >= 30) return;
    int x = t % 6, y = t / 6, i = z * 30 + t, value = plane[t];
    if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
        value = 2 * value + plane[t - 1] + plane[t + 1] + plane[t - 6] + plane[t + 6] + in[i - 30] + in[i + 30];
    out[i] = value;
}
int main() {
    int source[150]{}, result[150]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 150; ++i) source[i] = (i * 7) % 19;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    stencil_shared_plane_kernel<<<5, 32>>>(input, output);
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
