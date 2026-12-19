/* demo-meta
{
  "id": "sm80.cuda.runtime.stream_priority",
  "title": "Stream priorities",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaDeviceGetStreamPriorityRange",
    "cudaStreamCreateWithPriority",
    "cudaStreamGetPriority"
  ],
  "variants": [],
  "knowledge_points": [
    "The runtime reports supported priority bounds and the priority assigned to a new stream."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.stream_flags"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    512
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
    int least = 0, greatest = 0, priority = 0;
    check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    verify::require(greatest <= least);
    cudaStream_t stream{};
    check(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest));
    check(cudaStreamGetPriority(stream, &priority));
    verify::require(priority == greatest);
    check(cudaStreamDestroy(stream));
}
