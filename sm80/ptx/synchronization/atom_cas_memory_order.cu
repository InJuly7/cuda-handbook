/* demo-meta
{
  "id": "sm80.ptx.synchronization.atom_cas_memory_order",
  "title": "System-scope CAS memory ordering",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "atom.global.release.sys.cas.b32",
    "atom.global.acquire.sys.cas.b32",
    "atom.global.relaxed.sys.cas.b32"
  ],
  "variants": [],
  "knowledge_points": [
    "A producer releases a payload through a flag, an acquiring consumer sees the payload, and a relaxed CAS resets the flag."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_cas"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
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

// atom.global.{release,acquire,relaxed}.sys.cas.b32 old,[addr],cmp,val: 原子比较旧值与 cmp, 相等时写入 val, 并返回旧值.
// .sys 指 system scope; release 发布此前的访问, acquire 获取同步发布的数据, relaxed 只提供原子性等基本约束.
// "=r"/"r" 为 32 位 old/cmp/val, "l" 为 64 位地址, memory clobber 约束编译器重排.
#define ATOM_CAS_RELEASE(old, addr, cmp, val) \
    asm volatile("atom.global.release.sys.cas.b32 %0,[%1],%2,%3;" : "=r"(old) : "l"(addr), "r"(cmp), "r"(val) : "memory")
#define ATOM_CAS_ACQUIRE(old, addr, cmp, val) \
    asm volatile("atom.global.acquire.sys.cas.b32 %0,[%1],%2,%3;" : "=r"(old) : "l"(addr), "r"(cmp), "r"(val) : "memory")
#define ATOM_CAS_RELAXED(old, addr, cmp, val) \
    asm volatile("atom.global.relaxed.sys.cas.b32 %0,[%1],%2,%3;" : "=r"(old) : "l"(addr), "r"(cmp), "r"(val) : "memory")
__global__ void atom_cas_memory_order_kernel(int* out) {
    __shared__ int value;
    int lane = threadIdx.x;
    if (lane == 0) {
        out[0] = 0;
        out[1] = 0;
        out[2] = 0;
    }
    __syncthreads();
    if (lane == 0) {
        out[1] = 123;
        unsigned old;
        // 通过 release CAS 将 system scope 的 flag 从 0 改为 1, 发布 payload.
        ATOM_CAS_RELEASE(old, out, 0, 1);
    }
    if (lane == 32) {
        unsigned old;
        do {
            // 使用 acquire CAS 观察到 flag 为 1 后, consumer 可见已发布的 payload.
            ATOM_CAS_ACQUIRE(old, out, 1, 1);
        } while (old != 1);
        value = old == 1 ? out[1] : -1;
    }
    __syncthreads();
    if (lane == 0) {
        unsigned old;
        // 交接完成后重置 flag, 此处 CAS 仅需保证原子性.
        ATOM_CAS_RELAXED(old, out, 1, 0);
        out[2] = value;
    }
}
int main() {
    int host[3]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    atom_cas_memory_order_kernel<<<1, 64>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    const int ref[] = {0, 123, 123};
    verify::equal(host, ref);

    CUDA_CHECK(cudaFree(device));
}
