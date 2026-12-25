/* demo-meta
{
  "id": "sm90.ptx.async.bulk_store",
  "title": "Bulk shared to global copy",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "cp.async.bulk.global.shared::cta",
    "cp.async.bulk.commit_group",
    "cp.async.bulk.wait_group"
  ],
  "variants": [
    "cp.async.bulk.global.shared::cta.bulk_group"
  ],
  "knowledge_points": [
    "Generic shared writes are published to the async proxy by fence; commit and wait complete the bulk store."
  ],
  "prerequisites": [
    "sm90.ptx.async.bulk_load"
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

// CUDA_CHECK(call): 检查 CUDA Runtime API 的返回值.
// 执行 call 一次, 若调用失败, 则打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// fence.proxy.async.shared::cta: 向异步操作发布调用线程对共享内存的写入.
// 让后续通过 async proxy 读取共享内存的 bulk 拷贝能看到调用线程先前通过 generic proxy 写入的数据.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// cp.async.bulk.global.shared::cta.bulk_group [dst], [src], bytes: 发起从共享内存到全局内存的异步拷贝.
// 从共享内存地址 src 起连续读取 bytes 字节, 写到全局内存地址 dst, 由发起线程用 bulk group 跟踪完成进度.
// dst   (%0, "l"): 全局内存中目标缓冲区的 64 位起始地址, 需 16 字节对齐.
// src   (%1, "r"): CTA 共享内存中源数据的 32 位起始地址, 需 16 字节对齐.
// bytes (%2, "n"): 拷贝的字节数, 必须是 16 的整数倍且为编译期常量.
#define CP_ASYNC_BULK_S2G(dst, src, bytes) \
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "n"(bytes) : "memory")
// cp.async.bulk.commit_group: 提交一个异步拷贝组.
// 将当前线程此前发起且尚未分组的 bulk_group 操作归入新组, 供该线程随后用 wait_group 等待.
#define CP_ASYNC_BULK_COMMIT_GROUP() asm volatile("cp.async.bulk.commit_group;" ::: "memory")
// cp.async.bulk.wait_group n: 等待已提交的异步拷贝组完成.
// 当前线程等到除最近 n 组外的所有已提交组都完成后才继续执行. n=0 时等待所有组完成, 包括目标写入.
// n (%0, "n"): 允许仍未完成的最新组数上限, 必须是非负整数立即数.
#define CP_ASYNC_BULK_WAIT_GROUP(n) asm volatile("cp.async.bulk.wait_group %0;" ::"n"(n) : "memory")

__global__ void bulk_store_kernel(const int* input, int* output) {
    __shared__ __align__(16) int s[32];
    s[threadIdx.x] = input[threadIdx.x];
    // 每个线程写一个 int, s[0..31]=[1,4,7,...,94]. 例如 T5 写入 s[5]=16.
    // 让每个线程先前的写入 SMem (generic proxy 访问方式) 对 (async proxy 访问方式可见) SMem 读取可见
    // 每个写入者先用 fence 发布自己的写入.
    // __syncthreads() 保证 T0 发起拷贝前所有线程都已执行 fence.
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    if (threadIdx.x == 0) {
        // 将 s[0] 的通用指针转为 32 位共享内存地址 addr. output 指向全局内存中的 output[0].
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(s));
        // SM90 支持 SMem --> GMem 异步写入,
        // T0 发起一次 32*sizeof(int)=128 B 的拷贝, 将 s[0..31] 写到 output[0..31], 再单独提交为一组.
        CP_ASYNC_BULK_S2G(output, addr, 128);
        CP_ASYNC_BULK_COMMIT_GROUP();
        // 只有 T0 提交了这一组. n=0 让 T0 等到全部 128 B 写完再退出, 此时 output[5]=16.
        CP_ASYNC_BULK_WAIT_GROUP(0);
    }
}

int main() {
    int source[32], result[32]{};
    for (int i = 0; i < 32; ++i) source[i] = i * 3 + 1;
    int *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));

    bulk_store_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
