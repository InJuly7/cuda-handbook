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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    int device = 0, major = 0, minor = 0;
    cudaDeviceProp p{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&p, device));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    verify::require(p.major == major && p.minor == minor);
    verify::require(p.warpSize == 32);
}
