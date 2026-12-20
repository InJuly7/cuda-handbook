/* demo-meta
{
  "id": "sm80.ptx.async.cp_async",
  "title": "cp.async",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cp.async",
    "cp.async.commit_group",
    "cp.async.wait_group"
  ],
  "variants": [
    "cp.async.ca.shared.global",
    "cp.async.commit_group",
    "cp.async.wait_group",
    "cp.async.ca.shared.global.L2::128B"
  ],
  "knowledge_points": [
    "Each lane submits a 4-byte global-to-shared copy; committing and waiting exposes its result."
  ],
  "prerequisites": [
    "sm80.cuda.memory.cvta_generic_to_shared",
    "sm80.cuda.synchronization.syncwarp",
    "sm80.cuda.runtime.memcpy"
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

#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2;" ::"r"(dst), "l"(src), "n"(bytes) : "memory")
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;" ::: "memory")
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;" ::"n"(n) : "memory")

__global__ void cp_async_kernel(const int* input, int* output) {
    __shared__ __align__(16) int tile[32];
    unsigned offset = threadIdx.x * 1;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(tile + offset));
    // 发起 4 字节从 global 到 shared 的异步拷贝, 无需中间数据寄存器.
    CP_ASYNC_CA(address, input + offset, 4);
    // 将本线程待完成的拷贝提交为一个 group, wait_group(0) 等待所有已提交 group.
    CP_ASYNC_COMMIT_GROUP();
    CP_ASYNC_WAIT_GROUP(0);
    __syncwarp();
    for (int j = 0; j < 1; ++j) output[offset + j] = tile[offset + j];
}
int main() {
    int host[32], result[32]{};
    for (int i = 0; i < 32; ++i) host[i] = 2 * i + 1;
    int *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));
    cp_async_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, host);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
