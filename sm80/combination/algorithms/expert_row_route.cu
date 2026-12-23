/* demo-meta
{
  "id": "sm80.combination.algorithms.expert_row_route",
  "title": "Atomic expert-local routing",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each token receives a unique position in a contiguous expert range while reverse indices enable a later gather."
  ],
  "prerequisites": [
    "sm80.combination.scan.expert_prefix_offsets",
    "sm80.cuda.memory.atomic_add"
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

__global__ void expert_row_route_kernel(const int* in, int* out) {
    __shared__ int cursor[4];
    int i = threadIdx.x;
    if (i < 4) cursor[i] = i * 8;
    __syncwarp();
    int expert = in[i];
    // 每个 expert 的 cursor 从该组起始位置开始, 申请一行并保留原 token 索引.
    int position = atomicAdd(&cursor[expert], 1);
    out[position] = i;
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i % 4;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    expert_row_route_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] >= 0 && host[i] < 32 && host[i] % 4 == i / 8; });
    int seen[32]{};
    for (int x : host) ++seen[x];
    verify::all_equal(seen, 1);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
