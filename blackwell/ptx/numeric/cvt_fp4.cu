/* demo-meta
{
  "id": "blackwell.ptx.numeric.cvt_fp4",
  "title": "Packed FP4 conversion",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_120a",
  "learned": false,
  "primitives": [
    "cvt.rn.satfinite.e2m1x2.f32"
  ],
  "variants": [],
  "knowledge_points": [
    "Two exactly representable FP32 inputs convert to packed E2M1 values; 1.0 encodes as 2, 2.0 as 4."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8_raw_conversion",
    "sm80.ptx.numeric.mov_b32"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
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

#define CVT_E2M1X2_F32(packed, b, a)                           \
    asm volatile(                                              \
        "{ .reg .b8 x; cvt.rn.satfinite.e2m1x2.f32 x, %1, %2;" \
        " mov.b32 %0, {x, 0, 0, 0}; }"                         \
        : "=r"(packed)                                         \
        : "f"(b), "f"(a))

__global__ void cvt_fp4_kernel(unsigned* out) {
    unsigned packed;
    float a = 1.0f, b = 2.0f;
    CVT_E2M1X2_F32(packed, b, a);
    out[threadIdx.x] = packed;
}

int main() {
    unsigned* device = nullptr;
    unsigned host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    cvt_fp4_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x42u);
    CUDA_CHECK(cudaFree(device));
}
