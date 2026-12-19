/* demo-meta
{
  "id": "sm80.cuda.runtime.pending_launch_limit",
  "title": "Device launch pool limit",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaDeviceSetLimit",
    "cudaDeviceGetLimit"
  ],
  "variants": [
    "cudaLimitDevRuntimePendingLaunchCount"
  ],
  "knowledge_points": [
    "The pending-launch limit is configurable from the host; reading back confirms the runtime accepted at least the requested value."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_launch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/",
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    497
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
    size_t old = 0, actual = 0;
    check(cudaDeviceGetLimit(&old, cudaLimitDevRuntimePendingLaunchCount));
    verify::require(old > 0);
    check(cudaDeviceSetLimit(cudaLimitDevRuntimePendingLaunchCount, old));
    check(cudaDeviceGetLimit(&actual, cudaLimitDevRuntimePendingLaunchCount));
    verify::require(actual >= old);
}
