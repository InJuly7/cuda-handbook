/* demo-meta
{
  "id": "sm80.cuda.memory.generic_pointer",
  "title": "Generic device address space",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__isShared",
    "__isGlobal"
  ],
  "variants": [],
  "knowledge_points": [
    "The same device function consumes either global or shared pointers; address-space predicates identify the originating memory."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory",
    "sm80.cuda.execution.device_recursion"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    515,
    516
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

// CUDA 的 generic pointer (通用指针) 可以保存不同 GPU 地址空间中的地址.
// 同一个 const int* p 参数可以接收 shared memory 或 global memory 地址, *p 读取该地址对应的数据.
__device__ __noinline__ int read_value(const int* p) { return *p; }
__global__ void generic_pointer_kernel(const int* in, int* out) {
    __shared__ int tile[32];
    int t = threadIdx.x;
    tile[t] = in[t];
    // 例如 T3: tile[3]=4 (shared), in[35]=5 (global), 两次调用同一 read_value 分别返回 4,5.
    // 每个 lane 仅访问自己的元素, 因此这里不需要等待其他 lane 写入.
    int a = read_value(tile + t), b = read_value(in + 32 + t);
    // __isShared(tile+t) 和 __isGlobal(in+32+t) 判断指针所属地址空间, 匹配时返回非零.
    // 最后把地址空间判断和读数检查合并成布尔结果, out[t]=1 表示全部通过.
    out[t] = __isShared(tile + t) && __isGlobal(in + 32 + t) && a == in[t] && b == in[32 + t];
}
int main() {
    int host[32]{}, *p = nullptr;
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? i + 1 : i - 32 + 2;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    generic_pointer_kernel<<<1, 32>>>(device_in, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
