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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

int main() {
    int least = 0, greatest = 0, priority = 0;
    // cudaDeviceGetStreamPriorityRange(leastPriority, greatestPriority): 查询当前 GPU 支持的优先级范围.
    // 数值越小优先级越高, greatest 是最高优先级, least 是最低优先级.
    // 若设备不支持 stream 优先级, 两者均为 0.
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    verify::require(greatest <= least);
    cudaStream_t stream{};
    // cudaStreamCreateWithPriority(pStream, flags, priority): 第三个参数指定 stream 优先级.
    // 选择刚查询出的最高优先级 greatest. 调度器倾向优先执行该 stream 中排队的 block.
    // 优先级是调度提示, 不保证抢占已经执行的低优先级 block 或固定执行顺序.
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest));
    // cudaStreamGetPriority(stream, priority): 返回该 stream 的优先级, 应与 greatest 相等.
    CUDA_CHECK(cudaStreamGetPriority(stream, &priority));
    verify::require(priority == greatest);
    CUDA_CHECK(cudaStreamDestroy(stream));
}
