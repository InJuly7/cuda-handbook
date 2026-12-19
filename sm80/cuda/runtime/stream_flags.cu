/* demo-meta
{
  "id": "sm80.cuda.runtime.stream_flags",
  "title": "Non-blocking stream",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaStreamCreateWithFlags",
    "cudaStreamGetFlags"
  ],
  "variants": [
    "cudaStreamNonBlocking"
  ],
  "knowledge_points": [
    "cudaStreamCreateWithFlags constructs a stream with explicitly selected default-stream interaction; query flags confirm it."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.stream"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    469,
    475,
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
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned flags = 0;
    check(cudaStreamGetFlags(stream, &flags));
    verify::require(flags == cudaStreamNonBlocking);
    check(cudaStreamDestroy(stream));
}
