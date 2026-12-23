/* demo-meta
{
  "id": "sm80.combination.matrix.attention_tile_schedule",
  "title": "Persistent tiled attention task assignment",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A prefix of query tile counts maps flattened tile ids to variable-length sequences and local tile offsets."
  ],
  "prerequisites": [
    "sm80.combination.matrix.grouped_tile_map"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void attention_tile_schedule_kernel(const int* p, int* out) {
    int i = threadIdx.x;
    if (i < 6) {
        int seq = 0;
        // 通过 tile 数量的前缀和找到所属 sequence, 相同偏移会自动跳过空 sequence.
        while (i >= p[seq + 1]) ++seq;
        out[2 * i] = seq;
        out[2 * i + 1] = i - p[seq];
    }
}
int main() {
    int host[12]{}, *device = nullptr;
    int host_p[5] = {0, 2, 2, 5, 6};
    int* device_p = nullptr;
    CUDA_CHECK(cudaMalloc(&device_p, sizeof(host_p)));
    CUDA_CHECK(cudaMemcpy(device_p, host_p, sizeof(host_p), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    attention_tile_schedule_kernel<<<1, 32>>>(device_p, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {0, 0, 0, 1, 2, 0, 2, 1, 2, 2, 3, 0};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_p));
}
