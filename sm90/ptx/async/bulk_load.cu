/* demo-meta
{
  "id": "sm90.ptx.async.bulk_load",
  "title": "Bulk global to shared copy",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "cp.async.bulk.shared::cta.global",
    "mbarrier.arrive.expect_tx",
    "fence.proxy.async.shared::cta"
  ],
  "variants": [
    "mbarrier.arrive.expect_tx.shared::cta.b64"
  ],
  "knowledge_points": [
    "One thread initiates a bulk copy; the transaction barrier completes only after expected bytes arrive."
  ],
  "prerequisites": [
    "sm90.ptx.synchronization.mbarrier_parity",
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

// CUDA_CHECK(call): 检查 CUDA Runtime API 的返回值.
// 执行 call 一次, 若返回值为错误码, 则打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// mbarrier.init.shared.b64 [addr], count: 初始化共享内存中的屏障.
// 在 addr 处创建第 0 轮的屏障状态, 将 expected 和 pending 都设为 count, 将 tx-count 设为 0.
// addr  (%0, "r"): CTA 共享内存中存放屏障的 32 位地址, 需 8 字节对齐.
// count (%1, "n"): 每轮预期的到达次数, 必须是编译期常量, 只有 T0 到达, 因此 count=1.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// fence.proxy.async.shared::cta: 向异步操作发布调用线程对共享内存的写入.
// 让异步拷贝引擎能看到 T0 先前通过 generic proxy 初始化的屏障, 后续 bulk 拷贝通过 async proxy 访问它.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// mbarrier.try_wait.parity.shared.b64 p, [addr], 0: 查询第 0 轮是否完成.
// T0 用固定的 parity=0 查询 addr 处的屏障, 指令可短暂挂起线程. selp.u32 将谓词 p 转为 done = p ? 1 : 0.
// done (%0, "=r"): 32 位输出, 0 表示查询尚未确认完成, 需重试. 1 表示第 0 轮已完成, T0 可读取拷贝结果.
// addr (%1, "r"): CTA 共享内存中待查询屏障的 32 位地址, 需 8 字节对齐.
#define MBARRIER_TRY_WAIT_PARITY(done, addr)                              \
    asm volatile(                                                         \
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0;" \
        " selp.u32 %0, 1, 0, p; }"                                        \
        : "=r"(done)                                                      \
        : "r"(addr)                                                       \
        : "memory")
// mbarrier.arrive.expect_tx.shared::cta.b64 _, [bar], bytes: 报告一次到达并登记预期拷贝量.
// T0 将 bar 处屏障的 pending 减 1, 同时将 tx-count 加上 bytes. 两者都归零后屏障才进入下一轮. _ 表示丢弃状态 token.
// bar   (%0, "r"): CTA 共享内存中记录到达次数和事务字节数的屏障的 32 位地址, 需 8 字节对齐.
// bytes (%1, "n"): 新增的预期字节数, 必须是编译期常量, 传入 128, 对应 32 个 int.
#define MBARRIER_ARRIVE_EXPECT_TX(bar, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "n"(bytes) : "memory")
// cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dst],[src],bytes,[bar]: 单线程提交整块异步拷贝.
// 从全局内存地址 src 起连续读取 bytes 字节, 写入共享内存中从 dst 开始的区域, 完成后硬件将 bar 指向的 mbarrier 的 tx-count 减去 bytes.
// dst   (%0, "r"): 目标缓冲区的 32 位 CTA shared 起始地址, 需 16 字节对齐.
// src   (%1, "l"): 源数据的 64 位 global 起始地址, 需 16 字节对齐.
// bar   (%2, "r"): 接收完成通知的 mbarrier 的 32 位 CTA shared 地址, 需 8 字节对齐.
// bytes (%3, "n"): 拷贝的字节数, 必须是 16 的整数倍且为编译期常量.
#define CP_ASYNC_BULK_G2S(dst, src, bar, bytes)                                                                                                   \
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %3, [%2];" ::"r"(dst), "l"(src), "r"(bar), "n"(bytes) \
                 : "memory")

__device__ unsigned init_barrier(unsigned long long* barrier) {
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    MBARRIER_INIT(address, 1);
    FENCE_PROXY_ASYNC_SHARED();
    return address;
}
__device__ void wait_barrier(unsigned address) {
    unsigned done;
    do {
        MBARRIER_TRY_WAIT_PARITY(done, address);
    } while (!done);
}

__global__ void bulk_load_kernel(const int* input, int* output) {
    __shared__ __align__(16) int s[32];
    __shared__ __align__(8) unsigned long long barrier;
    if (threadIdx.x == 0) {
        // &barrier 指向共享内存中的 barrier 对象.
        // 只有 T0 执行一次 arrive, 因此 expected 和 pending 都初始化为 1, phase 初始化为 0.
        // addr 是它的 shared 地址, dest 指向 s[0].
        unsigned addr = init_barrier(&barrier);
        unsigned dest = static_cast<unsigned>(__cvta_generic_to_shared(s));
        // input 是全局内存中第一个 int 的地址. 指令从这里连续读 128 B, 一次填满 s.
        // T0 一次负责搬运整个 tile: input[0..31]=[1,4,7,...,94] -> s[0..31], 32*sizeof(int)=128 B.
        // 时序图 (i=threadIdx.x, CTA 同步指 __syncthreads(), addr 和 dest 在拷贝期间保持不变):
        // Time ->      | init + fence  | arrive.expect_tx  | bulk issue | bulk complete | after CTA sync
        // -------------+---------------+-------------------+------------+---------------+---------------
        // T0           | init_barrier  | arrive(1) + 128 B | issue copy | wait -> sync  | copy i=0
        // T1..T31      | CTA sync      | CTA sync          | CTA sync   | CTA sync      | copy i=1..31
        // phase        | 0             | 0                 | 0          | 0 -> 1        | 1
        // expected     | 1             | 1                 | 1          | 1             | 1
        // pending      | 1             | 1 -> 0            | 0          | 0 -> 1        | 1
        // tx-count (B) | 0             | 0 -> 128          | 128        | 128 -> 0      | 0
        // done         | -             | -                 | 0 if busy  | 1 on success  | -
        // input[i]     | 3*i+1         | 3*i+1             | 3*i+1      | 3*i+1         | 3*i+1
        // s[i]         | uninitialized | uninitialized     | in flight  | 3*i+1         | 3*i+1
        // output[i]    | unwritten     | unwritten         | unwritten  | unwritten     | store 3*i+1
        // 各列按事件划分. T1..T31 到达 CTA 同步的时间可变, bulk 也可能在 T0 首次查询前完成.
        // pending 先归零, tx-count 归零时 phase 0 才完成, 此时 pending 自动恢复为 expected.
        // wait_barrier 查询 phase 0 的完成状态, T0 看到 done=1 后才参与 CTA 同步.
        MBARRIER_ARRIVE_EXPECT_TX(addr, 128);
        CP_ASYNC_BULK_G2S(dest, input, addr, 128);
        wait_barrier(addr);
    }
    // 其他线程没有直接等待 mbarrier, 因此 CTA 同步等待 T0 完成 wait_barrier, 然后共同读取 shared.
    __syncthreads();
    // 32 个线程都到达 __syncthreads() 后各取一个元素. 例如 T5 读 s[5]=1+3*5=16, 写入 output[5].
    output[threadIdx.x] = s[threadIdx.x];
}

int main() {
    int source[32], result[32]{};
    for (int i = 0; i < 32; ++i) source[i] = i * 3 + 1;
    int *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));

    bulk_load_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
