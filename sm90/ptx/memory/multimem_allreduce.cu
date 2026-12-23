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
// multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2: 从同一 multicast VA 对应的多个 GPU 物理副本读取并逐元素求和.
// .v4.bf16x2 表示 4 个 32 bit packed word (8 个 BF16), .acc::f32 使用 FP32 中间累加, 最后转回 BF16.
// .sys 为系统作用域, .relaxed 不提供额外跨指令排序; %0..%3 为 32 位结果寄存器 ("=r"), %4 为 64 位地址 ("l").
#define MULTIMEM_LD_ADD(r0, r1, r2, r3, addr)                                                       \
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3},[%4];" \
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)                                           \
                 : "l"(addr)                                                                        \
                 : "memory")
// multimem.st...v4.f32 将 4 个 32 位字复制到所有副本, v2 仅写 2 个字.
// 本例以 .f32 word 形式原样写入 packed BF16 的 bit pattern, "r" 传入 32 位编码, "l" 传入地址.
#define MULTIMEM_ST_V4(addr, r0, r1, r2, r3) \
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};" ::"l"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory")
#define MULTIMEM_ST_V2(addr, r0, r1) asm volatile("multimem.st.relaxed.sys.global.v2.f32 [%0],{%1,%2};" ::"l"(addr), "r"(r0), "r"(r1) : "memory")
__global__ void multimem_allreduce_kernel(unsigned* ptr, unsigned* result) {
    if (threadIdx.x == 0) {
        unsigned a, b, c, d;
        // 两份物理显存各保存 8 个 BF16:
        // GPU0: [1,1,1,1,1,1,1,1], 每个 packed word=0x3F803F80
        // GPU1: [2,2,2,2,2,2,2,2], 每个 packed word=0x40004000
        // T0 通过 multicast VA 逐元素求和 (1+2), 返回 a,b,c,d 均为 0x40404040 (两个 BF16 的 3.0).
        MULTIMEM_LD_ADD(a, b, c, d, ptr);
        result[0] = a;
        result[1] = b;
        result[2] = c;
        result[3] = d;
        // ST_V4 广播到两个 GPU, 每份变为 [3,3,3,3,3,3,3,3].
        // system fence 对两次写入排序后, ST_V2 只广播前 2 个 word, 最终每份为 [4,4,4,4,3,3,3,3].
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
    // multicast object 描述跨 GPU 的多重映射, numDevices=2, size 必须满足 multicast 及两块物理分配的粒度.
    CUmulticastObjectProp multi{};
    multi.numDevices = 2;
    multi.size = gran[0] > gran[1] ? gran[0] : gran[1];
    size_t mcgran = 0;
    CUDA_DRIVER_CHECK(cuMulticastGetGranularity(&mcgran, &multi, CU_MULTICAST_GRANULARITY_MINIMUM));
    size_t size = mcgran;
    while (size % gran[0] || size % gran[1]) size += mcgran;
    multi.size = size;
    CUmemGenericAllocationHandle mc, local[2];
    // cuMulticastCreate 创建 multicast handle, cuMulticastAddDevice 把 GPU0/GPU1 加入同一对象.
    // 此时还要分别创建两块物理显存并绑定到同一个 mc, 才能访问实际的多个副本.
    CUDA_DRIVER_CHECK(cuMulticastCreate(&mc, &multi));
    for (int i = 0; i < 2; ++i) CUDA_DRIVER_CHECK(cuMulticastAddDevice(mc, i));
    CUdeviceptr va[2]{}, shared = 0;
    CUmemAccessDesc access[2]{};
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        CUDA_DRIVER_CHECK(cuMemCreate(&local[i], size, &props[i], 0));
        // cuMulticastBindMem(mc,mcOffset,localHandle,memOffset,size,flags) 将当前 GPU 的物理分配绑定到 mc 的相同区间 [0,size).
        // local[i] 映射到独立 VA va[i], 仅访问 GPU i 的副本, 用于各自初始化和最终验证.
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
    // 普通地址 va[0] ---------> GPU0 物理分配
    //                           ^
    // multicast VA shared -----+----> GPU1 物理分配 <----- 普通地址 va[1]
    // 将 mc 映射到 shared 并同时为两 GPU 设置访问权限, 通过 shared 执行 multimem 才能加载/广播两份数据.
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
    // 通过每个 GPU 的普通 VA 单独读取该 GPU 的副本, 验证两者都收到相同广播, 前 4 项=4, 后 4 项=3.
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
