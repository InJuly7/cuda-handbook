/* demo-meta
{
  "id": "blackwell.ptx.tensor_memory.tmem_wide_load",
  "title": "Wide tensor-memory load shapes",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "tensor_memory",
  "target": "sm_100a",
  "learned": false,
  "primitives": [
    "tcgen05.ld.sync.aligned.16x256b.x2.b32",
    "tcgen05.ld.sync.aligned.16x256b.x4.b32",
    "tcgen05.ld.sync.aligned.32x32b.x8.b32"
  ],
  "variants": [],
  "knowledge_points": [
    "The 16x256b x2/x4 and 32x32b x8 load variants return different register counts from initialized tensor memory."
  ],
  "prerequisites": [
    "blackwell.ptx.tensor_memory.tmem_store_load"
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

#define TCGEN05_ALLOC(addr) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],32;" ::"r"(addr) : "memory")
#define TCGEN05_RELINQUISH() asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory")
#define TCGEN05_DEALLOC(addr) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32;" ::"r"(addr) : "memory")
#define TCGEN05_ST(addr, value) asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0],{%1};" ::"r"(addr), "r"(value) : "memory")
#define TCGEN05_WAIT_ST() asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory")
#define TCGEN05_WAIT_LD() asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory")
#define TCGEN05_LD_16X256_X2(R, addr)                                                                             \
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"                         \
                 : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3]), "=r"(R[4]), "=r"(R[5]), "=r"(R[6]), "=r"(R[7]) \
                 : "r"(addr)                                                                                      \
                 : "memory")
#define TCGEN05_LD_16X256_X4(R, addr)                                                                                    \
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];" \
                 : "=r"(R[0]),                                                                                           \
                   "=r"(R[1]),                                                                                           \
                   "=r"(R[2]),                                                                                           \
                   "=r"(R[3]),                                                                                           \
                   "=r"(R[4]),                                                                                           \
                   "=r"(R[5]),                                                                                           \
                   "=r"(R[6]),                                                                                           \
                   "=r"(R[7]),                                                                                           \
                   "=r"(R[8]),                                                                                           \
                   "=r"(R[9]),                                                                                           \
                   "=r"(R[10]),                                                                                          \
                   "=r"(R[11]),                                                                                          \
                   "=r"(R[12]),                                                                                          \
                   "=r"(R[13]),                                                                                          \
                   "=r"(R[14]),                                                                                          \
                   "=r"(R[15])                                                                                           \
                 : "r"(addr)                                                                                             \
                 : "memory")
#define TCGEN05_LD_32X32_X8(R, addr)                                                                              \
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"                          \
                 : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3]), "=r"(R[4]), "=r"(R[5]), "=r"(R[6]), "=r"(R[7]) \
                 : "r"(addr)                                                                                      \
                 : "memory")
__global__ void tmem_wide_load_kernel(unsigned value, int* out) {
    __shared__ unsigned base;
    int t = threadIdx.x;
    if (t < 32) {
        TCGEN05_ALLOC(static_cast<unsigned>(__cvta_generic_to_shared(&base)));
        TCGEN05_RELINQUISH();
    }
    __syncthreads();
    unsigned addr = base + ((t / 32) * 32u << 16);
    for (int col = 0; col < 32; ++col) TCGEN05_ST(addr + col, value);
    TCGEN05_WAIT_ST();
    unsigned a[8], b[16], c[8];
    TCGEN05_LD_16X256_X2(a, addr);
    TCGEN05_WAIT_LD();
    TCGEN05_LD_16X256_X4(b, addr);
    TCGEN05_WAIT_LD();
    TCGEN05_LD_32X32_X8(c, addr);
    TCGEN05_WAIT_LD();
    bool ok = true;
    for (unsigned x : a) ok &= x == 0x13579u;
    for (unsigned x : b) ok &= x == 0x13579u;
    for (unsigned x : c) ok &= x == 0x13579u;
    out[t] = ok;
    __syncthreads();
    if (t < 32) TCGEN05_DEALLOC(base);
}
int main() {
    int *p = nullptr, host[128]{};
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    tmem_wide_load_kernel<<<1, 128>>>(0x13579u, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(p));
}
