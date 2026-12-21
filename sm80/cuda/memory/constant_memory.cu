/* demo-meta
{
  "id": "sm80.cuda.memory.constant_memory",
  "title": "Constant memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__constant__",
    "cudaGetSymbolSize"
  ],
  "variants": [
    "cudaMemcpyToSymbol"
  ],
  "knowledge_points": [
    "A host symbol copy initializes a read-only device constant array; lanes may read the same or different positions."
  ],
  "prerequisites": [
    "sm80.cuda.memory.device_symbol"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    124,
    125,
    178,
    180,
    415,
    416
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

// __constant__ 声明位于设备 constant memory 的全局变量, kernel 只能读取, host 可以通过 symbol API 写入.
// weights 包含 4 个 int, 共 16 字节, 数据存放在设备内存中, 读取时经过 constant cache.
__constant__ int weights[4];
__global__ void constant_memory_kernel(int* out) {
    // weights[0~3] 已由 host 初始化为 {3, 7, 11, 19}.
    // 第一次读取: T0~T31 均读取 weights[0]=3, 同一地址的数据可以一次读取后广播给整个 warp.
    // 第二次读取: threadIdx.x % 4 将 32 个线程划分为四组, 每组 8 个线程.
    // T0,T4,...,T28 读 weights[0]=3, T1,T5,...,T29 读 weights[1]=7.
    // T2,T6,...,T30 读 weights[2]=11, T3,T7,...,T31 读 weights[3]=19.
    // 同一条常量加载指令访问四种不同地址时, 请求按地址拆分为 4 个请求, 同组线程可以共享广播结果.
    // 所以 T0~T3 分别写入 3+3=6, 3+7=10, 3+11=14, 3+19=22, 后续每 4 个线程重复该模式.
    out[threadIdx.x] = weights[0] + weights[threadIdx.x % 4];
}
int main() {
    int values[4] = {3, 7, 11, 19}, host[32]{}, *p = nullptr;
    // cudaMemcpyToSymbol(symbol, src, count, offset = 0, kind = cudaMemcpyHostToDevice).
    // symbol 为目标设备变量 weights, src 为 values 的首地址, count=4*sizeof(int)=16 字节.
    // offset 为 0, 从 weights[0] 开始写入 {3, 7, 11, 19}.
    CUDA_CHECK(cudaMemcpyToSymbol(weights, values, sizeof(values)));
    size_t bytes = 0;
    // cudaGetSymbolSize(size, symbol): 将设备变量 symbol 占用的字节数写入 *size.
    // weights 有 4 个 int, 查询后 bytes=16, 与 host 数组 values 的大小相同.
    CUDA_CHECK(cudaGetSymbolSize(&bytes, weights));
    verify::require(bytes == sizeof(values));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    constant_memory_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return values[0] + values[i % 4]; });
    CUDA_CHECK(cudaFree(p));
}
