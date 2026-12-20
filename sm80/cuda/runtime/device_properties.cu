/* demo-meta
{
  "id": "sm80.cuda.runtime.device_properties",
  "title": "Device properties",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaGetDeviceProperties",
    "cudaDeviceGetAttribute"
  ],
  "variants": [],
  "knowledge_points": [
    "Runtime properties report compute capability and warp size; attributes agree with properties."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.get_device",
    "sm80.cuda.execution.warp_size"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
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

int main() {
    int device = 0, major = 0, minor = 0;
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDevice(&device));
    // 查询 device 属性结构体, 包括 compute capability 和 warp size.
    CUDA_CHECK(cudaGetDeviceProperties(&p, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    verify::require(p.major == major && p.minor == minor);
    verify::require(p.warpSize == 32);
}
