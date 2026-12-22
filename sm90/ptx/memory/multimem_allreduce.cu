/* demo-meta
{
  "id": "sm90.ptx.memory.multimem_allreduce",
  "title": "NVLink multicast load-reduce and store",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "cuMulticastCreate",
    "cuMulticastAddDevice",
    "cuMulticastBindMem",
    "cuMulticastUnbind",
    "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2",
    "multimem.st.relaxed.sys.global.v4.f32",
    "multimem.st.relaxed.sys.global.v2.f32"
  ],
  "variants": [],
  "knowledge_points": [
    "Two multicast-bound physical allocations are reduced by a vector BF16x2 load and updated on both GPUs by multimem stores."
  ],
  "prerequisites": [
    "sm80.cuda.memory.vmm_shareable_handle",
    "sm90.ptx.memory.red_bf16_vector"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/index.html",
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ],
  "driver_api": true,
  "may_skip": true,
  "required_gpu_count": 2
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define CUDA_DRIVER_CHECK(call)                                                                                    \
    do {                                                                                                           \
        CUresult err = (call);                                                                                     \
        if (err != CUDA_SUCCESS) {                                                                                 \
            const char* name = nullptr;                                                                            \
            cuGetErrorName(err, &name);                                                                            \
            std::fprintf(stderr, "CUDA driver error at %s:%d: %s\n", __FILE__, __LINE__, name ? name : "unknown"); \
            std::exit(EXIT_FAILURE);                                                                               \
        }                                                                                                          \
    } while (0)
// multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 从 multicast 地址关联的各物理副本加载并逐元素归约.
// .acc::f32 使用 FP32 中间累加, 结果为 4 个 packed BF16x2; .sys 为 system scope, .relaxed 为 relaxed 顺序.
// "=r" 为 32 位结果寄存器, "l" 为 64 位 multimem 地址.
#define MULTIMEM_LD_ADD(r0, r1, r2, r3, addr)                                                       \
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3},[%4];" \
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)                                           \
                 : "l"(addr)                                                                        \
                 : "memory")
// multimem.st...v4.f32 将 4 个 32 位字复制到所有副本, v2 仅写 2 个字.
// 本例直接保存 packed BF16 bit pattern, "r" 传入 32 位数据, "l" 传入地址.
#define MULTIMEM_ST_V4(addr, r0, r1, r2, r3) \
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};" ::"l"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory")
#define MULTIMEM_ST_V2(addr, r0, r1) asm volatile("multimem.st.relaxed.sys.global.v2.f32 [%0],{%1,%2};" ::"l"(addr), "r"(r0), "r"(r1) : "memory")
__global__ void multimem_allreduce_kernel(unsigned* ptr, unsigned* result) {
    if (threadIdx.x == 0) {
        unsigned a, b, c, d;
        // GPU0 的元素为 1, GPU1 为 2; 两个副本逐元素归约为 BF16 的 3 (0x4040).
        MULTIMEM_LD_ADD(a, b, c, d, ptr);
        result[0] = a;
        result[1] = b;
        result[2] = c;
        result[3] = d;
        // 广播全部 8 个 BF16 的结果, system fence 排序后再广播前 4 个 BF16 的 4.0 编码.
        MULTIMEM_ST_V4(ptr, a, b, c, d);
        __threadfence_system();
        MULTIMEM_ST_V2(ptr, 0x40804080u, 0x40804080u);
        __threadfence_system();
    }
}
int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < 2) {
        std::puts("SKIP: two NVLink multicast-capable GPUs required");
        return 77;
    }
    CUDA_DRIVER_CHECK(cuInit(0));
    CUmemAllocationProp props[2]{};
    size_t gran[2]{};
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        int supported = 0;
        CUDA_DRIVER_CHECK(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, i));
        if (!supported) {
            std::puts("SKIP: NVLink multicast unsupported");
            return 77;
        }
        props[i].type = CU_MEM_ALLOCATION_TYPE_PINNED;
        props[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        props[i].location.id = i;
        CUDA_DRIVER_CHECK(cuMemGetAllocationGranularity(&gran[i], &props[i], CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    }
    CUDA_CHECK(cudaSetDevice(0));
    // multicast object 用 multi.numDevices/multi.size 指定参与设备数和统一 VA 映射大小, 查询所需分配粒度.
    CUmulticastObjectProp multi{};
    multi.numDevices = 2;
    multi.size = gran[0] > gran[1] ? gran[0] : gran[1];
    size_t mcgran = 0;
    CUDA_DRIVER_CHECK(cuMulticastGetGranularity(&mcgran, &multi, CU_MULTICAST_GRANULARITY_MINIMUM));
    size_t size = mcgran;
    while (size % gran[0] || size % gran[1]) size += mcgran;
    multi.size = size;
    CUmemGenericAllocationHandle mc, local[2];
    // cuMulticastCreate 创建 multicast handle, cuMulticastAddDevice 将所有参与 GPU 加入同一对象.
    CUDA_DRIVER_CHECK(cuMulticastCreate(&mc, &multi));
    for (int i = 0; i < 2; ++i) CUDA_DRIVER_CHECK(cuMulticastAddDevice(mc, i));
    CUdeviceptr va[2]{}, shared = 0;
    CUmemAccessDesc access[2]{};
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        CUDA_DRIVER_CHECK(cuMemCreate(&local[i], size, &props[i], 0));
        // cuMulticastBindMem(mc, mcOffset, localHandle, memOffset, size, flags) 关联该 GPU 的物理分配.
        CUDA_DRIVER_CHECK(cuMulticastBindMem(mc, 0, local[i], 0, size, 0));
        CUDA_DRIVER_CHECK(cuMemAddressReserve(&va[i], size, 0, 0, 0));
        CUDA_DRIVER_CHECK(cuMemMap(va[i], size, 0, local[i], 0));
        access[i].location = props[i].location;
        access[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CUDA_DRIVER_CHECK(cuMemSetAccess(va[i], size, &access[i], 1));
        unsigned packed = i == 0 ? 0x3f803f80u : 0x40004000u;
        unsigned host[] = {packed, packed, packed, packed};
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(va[i]), host, sizeof(host), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&shared, size, 0, 0, 0));
    // 将 multicast handle 映射到统一 VA; 此地址的 multimem 指令可访问两个 GPU 的 backing allocation.
    CUDA_DRIVER_CHECK(cuMemMap(shared, size, 0, mc, 0));
    CUDA_DRIVER_CHECK(cuMemSetAccess(shared, size, access, 2));
    unsigned *result = nullptr, host[4]{};
    CUDA_CHECK(cudaMalloc(&result, sizeof(host)));
    multimem_allreduce_kernel<<<1, 32>>>(reinterpret_cast<unsigned*>(shared), result);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, result, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x40404040u);
    CUDA_CHECK(cudaFree(result));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        CUDA_CHECK(cudaMemcpy(host, reinterpret_cast<void*>(va[i]), sizeof(host), cudaMemcpyDeviceToHost));
        const unsigned ref[] = {0x40804080u, 0x40804080u, 0x40404040u, 0x40404040u};
        verify::equal(host, ref);
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_DRIVER_CHECK(cuMemUnmap(shared, size));
    CUDA_DRIVER_CHECK(cuMemAddressFree(shared, size));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        CUDA_DRIVER_CHECK(cuMulticastUnbind(mc, i, 0, size));
        CUDA_DRIVER_CHECK(cuMemUnmap(va[i], size));
        CUDA_DRIVER_CHECK(cuMemAddressFree(va[i], size));
        CUDA_DRIVER_CHECK(cuMemRelease(local[i]));
    }
    CUDA_DRIVER_CHECK(cuMemRelease(mc));
}
