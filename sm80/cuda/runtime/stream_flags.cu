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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

int main() {
    cudaStream_t stream{};
    // cudaStreamNonBlocking 避免与 legacy default stream 发生隐式同步.
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned flags = 0;
    CUDA_CHECK(cudaStreamGetFlags(stream, &flags));
    verify::require(flags == cudaStreamNonBlocking);
    CUDA_CHECK(cudaStreamDestroy(stream));
}
