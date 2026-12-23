/* demo-meta
{
  "id": "sm80.ptx.synchronization.atom_cas_memory_order",
  "title": "System-scope CAS memory ordering",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "atom.global.release.sys.cas.b32",
    "atom.global.acquire.sys.cas.b32",
    "atom.global.relaxed.sys.cas.b32"
  ],
  "variants": [],
  "knowledge_points": [
    "A producer warp releases 32 payload values through a flag, an acquiring consumer warp sees the payload, and a relaxed CAS resets the flag."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_cas",
    "sm80.cuda.synchronization.syncwarp",
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// atom.global.{release,acquire,relaxed}.sys.cas.b32 old,[addr],cmp,val
// CAS (compare-and-swap): 原子读取 *addr 到 old, 若 old==cmp 则写 *addr=val, 无论比较结果如何都返回 old.
// .global 指 global memory, .sys 指系统作用域 (包括同一系统内参与同步的 CPU/GPU 线程).
// .release 使本线程在 CAS 前的写入能通过这次 CAS release 给观察到它的 acquire 操作.
// .acquire 观察到匹配的 release 写入后, 保证本线程随后读取相应已发布的数据.
// .relaxed 保证 CAS 的原子性, 不建立上述 release/acquire 同步关系.
// %0=old, %1=addr, %2=cmp, %3=val, "=r"/"r" 为 32 位寄存器, "l" 为 64 位地址.
// memory clobber 告知编译器该 asm 访问内存, 限制编译器重排; GPU 的内存序由 PTX 修饰符决定.
#define ATOM_CAS_RELEASE(old, addr, cmp, val) \
    asm volatile("atom.global.release.sys.cas.b32 %0,[%1],%2,%3;" : "=r"(old) : "l"(addr), "r"(cmp), "r"(val) : "memory")
#define ATOM_CAS_ACQUIRE(old, addr, cmp, val) \
    asm volatile("atom.global.acquire.sys.cas.b32 %0,[%1],%2,%3;" : "=r"(old) : "l"(addr), "r"(cmp), "r"(val) : "memory")
#define ATOM_CAS_RELAXED(old, addr, cmp, val) \
    asm volatile("atom.global.relaxed.sys.cas.b32 %0,[%1],%2,%3;" : "=r"(old) : "l"(addr), "r"(cmp), "r"(val) : "memory")
__global__ void atom_cas_memory_order_kernel(const int* in, int* out, int* flag) {
    int tid = threadIdx.x;
    int lane = tid % 32;
    // warp 0 (T0~T31) 写入 out[0..31],
    // warp 1 (T32~T63) 读取并写入 out[32..63].
    // *flag=0 表示数据未发布, *flag=1 表示全部 32 个元素已发布.
    if (tid < 32) {
        out[lane] = in[lane];
        // 保证 warp 0 的全部写入先于 T0 的 release CAS.
        __syncwarp();
        if (lane == 0) {
            unsigned old;
            ATOM_CAS_RELEASE(old, flag, 0, 1);
            assert(old == 0);
        }
    } else {
        if (lane == 0) {
            unsigned old;
            do {
                // flag=0 时 CAS 失败, 继续等待;
                // flag=1 时 CAS 成功, flag 保持为 1.
                // T32 通过 acquire 与 T0 的 release 建立同步关系.
                ATOM_CAS_ACQUIRE(old, flag, 1, 1);
            } while (old != 1);
        }
        // 将 T32 获取的内存顺序传递给 warp 1 的其他 lane, 再读取 payload.
        __syncwarp();
        out[32 + lane] = out[lane];
    }
    // 等待全部消费者完成读取, 才能重置 flag.
    __syncthreads();
    if (tid == 0) {
        unsigned old;
        // 用 relaxed CAS 将 flag 从 1 恢复为 0, 交接已经完成, 这里只需要原子修改 flag.
        ATOM_CAS_RELAXED(old, flag, 1, 0);
        assert(old == 1);
    }
}
int main() {
    int host[64]{}, host_flag = -1;
    int *device = nullptr, *flag = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = 123 + i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&flag, sizeof(int)));
    CUDA_CHECK(cudaMemset(flag, 0, sizeof(int)));

    atom_cas_memory_order_kernel<<<1, 64>>>(device_in, device, flag);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&host_flag, flag, sizeof(host_flag), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return 123 + i % 32; });
    verify::require(host_flag == 0);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(flag));
    CUDA_CHECK(cudaFree(device_in));
}
