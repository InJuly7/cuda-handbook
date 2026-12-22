/* demo-meta
{
  "id": "sm90.combination.numeric.fp8_scale_tail",
  "title": "Scaled FP8 vector body plus scalar tail",
  "stage": "sm90",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_90",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Four-element vector conversion and scalar cleanup cover a non-aligned logical length without writing its sentinel."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8x4_conversion",
    "sm80.combination.execution.predicated_tail"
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
#include <cuda_fp8.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp8_scale_tail_kernel(float* out) {
    int i = threadIdx.x;
    __shared__ __align__(4) __nv_fp8_e4m3 q[20];
    if (i < 20) q[i] = __nv_fp8_e4m3(-1.f);
    __syncwarp();
    // 19 个有效元素分为 16 个向量主体和 3 个 scalar tail, 4 个 lane 每次写 4 个 FP8.
    // __nv_fp8x4_e4m3 占 4 字节, shared q 使用 4 字节对齐以支持 packed store.
    if (i < 4) {
        float x = 4 * i + 1;
        __nv_fp8x4_e4m3 v(make_float4(x * .5f, (x + 1) * .5f, (x + 2) * .5f, (x + 3) * .5f));
        reinterpret_cast<__nv_fp8x4_e4m3*>(q)[i] = v;
    }
    // tail 只写 q[16..18], 保留 q[19] 的 -1 哨兵值以验证没有覆盖边界.
    if (i < 3) q[16 + i] = __nv_fp8_e4m3((17 + i) * .5f);
    __syncwarp();
    if (i < 20) out[i] = float(q[i]);
}
int main() {
    float host[20]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp8_scale_tail_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(19, [&](int i) { return std::abs(host[i] - (i + 1) * .5f) <= 0.5f; });
    verify::require(host[19] == -1);

    CUDA_CHECK(cudaFree(device));
}
