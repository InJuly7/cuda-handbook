/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8x4_conversion",
  "title": "Packed FP8 x4 conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "__nv_fp8x4_e4m3"
  ],
  "variants": [],
  "knowledge_points": [
    "A packed E4M3 vector round trips four exactly representable float and BF16 inputs."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8x2_conversion"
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
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void fp8x4_conversion_kernel(float* out) {
    float x = float(threadIdx.x % 4);
    // __nv_fp8x4_e4m3 是四个 E4M3 分量打包的 32 位类型; 可从 float4 或两组 __nv_bfloat162 构造.
    // 这里奇数 lane 走 FP32 路径, 偶数 lane 走 BF16 pair 路径.
    __nv_fp8x4_e4m3 p = threadIdx.x % 2 ? __nv_fp8x4_e4m3(make_float4(x, x + 1, -x, x + 2))
                                        : __nv_fp8x4_e4m3(__floats2bfloat162_rn(x, x + 1), __floats2bfloat162_rn(-x, x + 2));
    // 转换运算符将四个 FP8 分量按原顺序解包和扩展回 float4(x,y,z,w).
    float4 y = static_cast<float4>(p);
    out[4 * threadIdx.x] = y.x;
    out[4 * threadIdx.x + 1] = y.y;
    out[4 * threadIdx.x + 2] = y.z;
    out[4 * threadIdx.x + 3] = y.w;
}
int main() {
    float host[128]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp8x4_conversion_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float x = float(i / 4 % 4);
        switch (i % 4) {
            case 0:
                return x;
            case 1:
                return x + 1;
            case 2:
                return -x;
            default:
                return x + 2;
        }
    });

    CUDA_CHECK(cudaFree(device));
}
