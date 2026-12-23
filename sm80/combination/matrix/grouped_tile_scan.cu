/* demo-meta
{
  "id": "sm80.combination.matrix.grouped_tile_scan",
  "title": "Warp prefix task lookup",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A warp scans group tile counts and uses ballot plus first-set-bit to locate the owner of a flattened tile id."
  ],
  "prerequisites": [
    "sm80.combination.matrix.grouped_tile_map",
    "sm80.cuda.numeric.ffs"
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

__global__ void grouped_tile_scan_kernel(const int* in, int* out) {
    int lane = threadIdx.x;
    int n = in[lane];
    int incl = n;
    for (int d = 1; d < 32; d *= 2) {
        int p = __shfl_up_sync(0xffffffff, incl, d);
        if (lane >= d) incl += p;
    }
    for (int tile = 0; tile < 6; ++tile) {
        // 第一个 inclusive tile 数量大于 tile 的 group 就是所属 group.
        int owner = __ffs(__ballot_sync(0xffffffff, incl > tile)) - 1;
        // 广播所属 group 的 exclusive 前缀和, 计算 tile 在组内的偏移.
        int base = __shfl_sync(0xffffffff, incl - n, owner);
        if (lane == 0) {
            out[2 * tile] = owner;
            out[2 * tile + 1] = tile - base;
        }
    }
}
int main() {
    int host[12]{}, *device = nullptr;
    int host_in[32] = {2, 0, 3, 1};
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    grouped_tile_scan_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {0, 0, 0, 1, 2, 0, 2, 1, 2, 2, 3, 0};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
