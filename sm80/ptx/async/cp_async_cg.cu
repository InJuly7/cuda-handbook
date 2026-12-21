/* demo-meta
{
  "id": "sm80.ptx.async.cp_async_cg",
  "title": "cp.async.cg",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cp.async.wait_all"
  ],
  "variants": [
    "cp.async.cg.shared.global.L2::128B",
    "cp.async.wait_all"
  ],
  "knowledge_points": [
    "A .cg 16-byte copy with L2 prefetch hint becomes readable after wait_all."
  ],
  "prerequisites": [
    "sm80.ptx.async.cp_async"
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

// cp.async.cg.shared.global.L2::128B [dst], [src], 16: 异步从 GMem 拷贝到 SMem.
// dst 为 32 位 shared 字节地址, src 为 64 位 global 字节地址.
// PTX 的第三个操作数为拷贝字节数, .cg 只允许 16, 宏中直接写入 16, 调用时只传 dst 和 src.
// .cg 要求源地址和目标地址均按 16 字节对齐.
// hint (performance hint, 性能提示): 向硬件提供性能优化建议, 硬件可以根据实际情况决定是否采纳.
// 即使硬件忽略 hint, 拷贝的字节数, 结果及同步语义也必须保持一致.
// .cg (cache at global level) 是缓存策略 hint, 表示使用 L2 缓存, 绕过 L1.
// .L2::128B 是 L2 预取大小 hint, 可选 64B, 128B, 256B.
// 每条 .cg 指令实际拷贝到 shared memory 的大小固定为 16 字节.
#define CP_ASYNC_CG(dst, src) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory")

// cp.async.wait_all 无参数, 等价于 commit_group() 后 wait_group(0), 等待本线程先前的拷贝完成.
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;" ::: "memory")

__global__ void cp_async_cg_kernel(const int* input, int* output) {
    // int 默认按 4 字节对齐, __align__(16) 强制 tile 数组的起始地址按 16 字节对齐.
    __shared__ __align__(16) int tile[128];
    // input 由 cudaMalloc 分配, 起始地址满足 16 字节对齐.
    // 每个 lane 的元素偏移为 threadIdx.x * 4, 字节偏移为 threadIdx.x * 16, 保证 src 和 dst 均按 16 字节对齐.
    unsigned offset = threadIdx.x * 4;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(tile + offset));
    // 每个 lane 拷贝 4 个 int (16 字节), 无需中间数据寄存器, 发起后可继续执行其他指令.
    // lane 0 复制 input[0]~input[3], lane 1 复制 input[4]~input[7].
    // 32 个 lane 各拷贝 4 个 int, 合计 128 个 int.
    CP_ASYNC_CG(address, input + offset);
    // 等待当前线程发起的所有 cp.async 完成, 此时本线程可读取其拷贝的数据.
    CP_ASYNC_WAIT_ALL();
    // 各 lane 等待自己的拷贝完成后同步 warp, 使整个 tile 可供 warp 内线程使用.
    __syncwarp();
    // 每个 lane 将自己拷贝到 shared memory 的 4 个 int 写回 global memory.
    for (int j = 0; j < 4; ++j) output[offset + j] = tile[offset + j];
}
int main() {
    int host[128], result[128]{};
    for (int i = 0; i < 128; ++i) host[i] = 2 * i + 1;
    int *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));
    cp_async_cg_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, host);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
