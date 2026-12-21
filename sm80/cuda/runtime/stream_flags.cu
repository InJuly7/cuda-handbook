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
    // cudaStreamCreateWithFlags(pStream, flags): pStream 接收新的 stream 句柄, flags 指定同步行为.
    // cudaStreamNonBlocking 使新 stream 与 legacy default stream (stream 0) 无隐式等待关系.
    // 同一 stream 内的任务仍按提交顺序执行, 不同 stream 的任务可以并发执行.
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned flags = 0;
    // cudaStreamGetFlags(stream, flags): 将 stream 的创建标志写入 flags, 应返回 cudaStreamNonBlocking.
    CUDA_CHECK(cudaStreamGetFlags(stream, &flags));
    verify::require(flags == cudaStreamNonBlocking);
    CUDA_CHECK(cudaStreamDestroy(stream));
}
