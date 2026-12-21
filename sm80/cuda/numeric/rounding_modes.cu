/* demo-meta
{
  "id": "sm80.cuda.numeric.rounding_modes",
  "title": "Explicit addition rounding",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__fadd_rn",
    "__fadd_ru",
    "__fadd_rd",
    "__fadd_rz"
  ],
  "variants": [],
  "knowledge_points": [
    "At half an ULP, round-nearest ties to even; round-up reaches the next representable float."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
  ],
  "pmpp_pdf_pages": [
    531,
    532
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

__global__ void rounding_modes_kernel(int* out) {
    // FP32 在 [1,2) 的相邻数值间隔为 2^-23, a=1.0f, b=0x1p-24f=2^-24.
    float a = 1.0f, b = 0x1p-24f;
    // 精确和 1+2^-24 位于两个可表示值 1.0f (0x3f800000) 和 1+2^-23 (0x3f800001) 的正中间.
    // __fadd_rn(a,b): 最近偶数舍入, 中点取最低尾数位为 0 的 1.0f.
    // __fadd_ru(a,b): 向正无穷舍入, 得到 1+2^-23, 十六进制浮点字面量为 0x1.000002p0f.
    // __fadd_rd(a,b): 向负无穷舍入, 得到 1.0f. __fadd_rz(a,b): 向零舍入, 也得到 1.0f.
    // 四个比较条件均成立, 每个 lane 将 true 转为 int 1 写入 out.
    out[threadIdx.x] = __fadd_rn(a, b) == 1.0f && __fadd_ru(a, b) == 0x1.000002p0f && __fadd_rd(a, b) == 1.0f && __fadd_rz(a, b) == 1.0f;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    rounding_modes_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
