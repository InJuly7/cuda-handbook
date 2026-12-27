/* demo-meta
{
  "id": "sm90.ptx.memory.multimem_allreduce",
  "title": "NVLink multicast load-reduce and store",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "memory",
  "target": "sm_90",
  "learned": true,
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
// multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2: 从同一多播虚拟地址对应的多个 GPU 物理副本读取并逐元素求和.
// .v4.bf16x2 表示 4 个 32 位字 (8 个 BF16), .acc::f32 使用 FP32 中间累加, 最后转回 BF16.
// .sys 为系统作用域, .relaxed 不提供额外跨指令排序; %0..%3 为 32 位结果寄存器 ("=r"), %4 为 64 位地址 ("l").
#define MULTIMEM_LD_ADD(word_0, word_1, word_2, word_3, multicast_address)                          \
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3},[%4];" \
                 : "=r"(word_0), "=r"(word_1), "=r"(word_2), "=r"(word_3)                           \
                 : "l"(multicast_address)                                                           \
                 : "memory")
// multimem.st...v4.f32 将 4 个 32 位字复制到所有副本, v2 仅写 2 个字.
// 按 32 位字原样写入打包后的 BF16 数据, "r" 传入 32 位编码, "l" 传入地址.
#define MULTIMEM_ST_V4(multicast_address, word_0, word_1, word_2, word_3)                                                                        \
    asm volatile(                                                                                                                                \
        "multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};" ::"l"(multicast_address), "r"(word_0), "r"(word_1), "r"(word_2), "r"(word_3) \
        : "memory")
#define MULTIMEM_ST_V2(multicast_address, word_0, word_1) \
    asm volatile("multimem.st.relaxed.sys.global.v2.f32 [%0],{%1,%2};" ::"l"(multicast_address), "r"(word_0), "r"(word_1) : "memory")
__global__ void multimem_allreduce_kernel(unsigned* multicast_data, unsigned* device_reduction_result) {
    if (threadIdx.x == 0) {
        // 每个寄存器打包两个独立的 BF16 归约结果. 变量名末尾的两个数字表示对应的元素下标.
        unsigned packed_sum_0_1, packed_sum_2_3, packed_sum_4_5, packed_sum_6_7;
        // 两份物理显存各保存 8 个 BF16:
        // GPU0: [1,1,1,1,1,1,1,1], 每个 32 位字=0x3F803F80
        // GPU1: [2,2,2,2,2,2,2,2], 每个 32 位字=0x40004000
        // 线程 0 通过多播虚拟地址逐元素求和 (1+2), 返回的 4 个寄存器均为 0x40404040 (两个 BF16 的 3.0).
        MULTIMEM_LD_ADD(packed_sum_0_1, packed_sum_2_3, packed_sum_4_5, packed_sum_6_7, multicast_data);
        device_reduction_result[0] = packed_sum_0_1;
        device_reduction_result[1] = packed_sum_2_3;
        device_reduction_result[2] = packed_sum_4_5;
        device_reduction_result[3] = packed_sum_6_7;
        // ST_V4 广播到两个 GPU, 每份变为 [3,3,3,3,3,3,3,3].
        MULTIMEM_ST_V4(multicast_data, packed_sum_0_1, packed_sum_2_3, packed_sum_4_5, packed_sum_6_7);
        // __threadfence_system() 系统级内存屏障, 用来保证同一个线程前后两次写入的顺序.
        __threadfence_system();
        // ST_V2 只广播前 2 个 word, 最终每份为 [4,4,4,4,3,3,3,3]
        MULTIMEM_ST_V2(multicast_data, 0x40804080u, 0x40804080u);
        __threadfence_system();
    }
}
int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < 2) {
        std::puts("SKIP: two NVLink multicast-capable GPUs required");
        return 77;
    }
    // cuInit(unsigned int Flags) 初始化当前进程的 CUDA Driver API, 使用 cuMem* 等接口前先调用它.
    // Flags 目前必须为 0. cudaSetDevice(device_index) 为当前 CPU 线程选择设备.
    CUDA_DRIVER_CHECK(cuInit(0));
    // 分别保存 GPU0 和 GPU1 的物理显存分配属性
    CUmemAllocationProp allocation_prop[2]{};
    size_t allocation_granularity[2]{};
    for (int device_index = 0; device_index < 2; ++device_index) {
        // 依次将 GPU0 和 GPU1 设置为当前 CPU 线程使用的设备, 分别完成两块 GPU 的配置.
        CUDA_CHECK(cudaSetDevice(device_index));
        int multicast_supported = 0;
        // 查询当前 GPU 是否支持 NVSwitch 硬件多播和归约.
        // 多播: 一次写入, 同时更新多块 GPU 的显存.
        // 归约: 一次读取, 对多块 GPU 的数据逐元素求和.
        // multicast_supported=1 表示支持, multicast_supported=0 表示不支持.
        CUDA_DRIVER_CHECK(cuDeviceGetAttribute(&multicast_supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, device_index));
        if (!multicast_supported) {
            std::puts("SKIP: NVLink multicast unsupported");
            return 77;
        }
        allocation_prop[device_index].type = CU_MEM_ALLOCATION_TYPE_PINNED;
        // 物理内存位于 GPU 显存中.
        allocation_prop[device_index].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        // 指定物理显存所属的 GPU 编号.
        allocation_prop[device_index].location.id = device_index;
        // 查询 GPU 物理显存分配的最小粒度
        // cuMemCreate 分配的显存大小必须是最小粒度的整数倍.
        CUDA_DRIVER_CHECK(
            cuMemGetAllocationGranularity(&allocation_granularity[device_index], &allocation_prop[device_index], CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    }
    CUDA_CHECK(cudaSetDevice(0));

    // 多播对象描述跨 GPU 的多重映射, 大小必须同时满足多播和两块 GPU 的分配粒度.
    CUmulticastObjectProp multicast_prop{};
    // 指定参与多播的 GPU 数量. 具体是哪两块 GPU, 由后面的 cuMulticastAddDevice 指定.
    multicast_prop.numDevices = 2;
    // 先取两块 GPU 中较大的最小分配粒度作为初始大小, 用于查询多播对象的分配粒度.
    multicast_prop.size = allocation_granularity[0] > allocation_granularity[1] ? allocation_granularity[0] : allocation_granularity[1];
    size_t multicast_granularity = 0;
    // 根据多播对象的属性 multicast_prop, 查询最小分配粒度 multicast_granularity (单位: 字节).
    CUDA_DRIVER_CHECK(cuMulticastGetGranularity(&multicast_granularity, &multicast_prop, CU_MULTICAST_GRANULARITY_MINIMUM));
    // 从多播的最小分配粒度开始, 每次增加一个粒度, 直到分配大小也是两块 GPU 各自最小分配粒度的整数倍.
    // 这样两块 GPU 各分配 allocation_size 字节的显存, 都能绑定到多播对象的同一区间 [0, allocation_size).
    size_t allocation_size = multicast_granularity;
    while (allocation_size % allocation_granularity[0] || allocation_size % allocation_granularity[1]) allocation_size += multicast_granularity;
    multicast_prop.size = allocation_size;

    // multicast_handle 保存多播对象的句柄, allocation_handles[0] 和 allocation_handles[1] 分别保存两块 GPU 的物理显存句柄.
    CUmemGenericAllocationHandle multicast_handle, allocation_handles[2];
    // 根据 multicast_prop 创建多播对象. 此时还没有为两块 GPU 分配物理显存.
    CUDA_DRIVER_CHECK(cuMulticastCreate(&multicast_handle, &multicast_prop));
    // 将 GPU0 和 GPU1 加入同一个多播对象 multicast_handle, 再分别绑定各自的物理显存.
    for (int device_index = 0; device_index < 2; ++device_index) CUDA_DRIVER_CHECK(cuMulticastAddDevice(multicast_handle, device_index));

    // 每个普通地址只对应一块 GPU 的显存, 多播地址同时对应两块 GPU 的显存.
    CUdeviceptr device_virtual_addr[2]{}, multicast_virtual_address = 0;
    // 分别保存 GPU0 和 GPU1 的访问权限配置.
    CUmemAccessDesc access_descriptors[2]{};
    for (int device_index = 0; device_index < 2; ++device_index) {
        // 将当前 CPU 线程切换到 device_index 指定的 GPU.
        CUDA_CHECK(cudaSetDevice(device_index));
        // 根据 allocation_prop[device_index] 在当前 GPU 上分配显存, 将句柄保存到 allocation_handles[device_index].
        CUDA_DRIVER_CHECK(cuMemCreate(&allocation_handles[device_index], allocation_size, &allocation_prop[device_index], 0));
        // 将 allocation_handles[device_index] 从偏移 0 开始的 allocation_size 字节绑定到 multicast_handle 的偏移 0 处.
        // 两块 GPU 绑定的偏移相同, 因此归约时会将两块显存中相同位置的元素相加.
        CUDA_DRIVER_CHECK(cuMulticastBindMem(multicast_handle, 0, allocation_handles[device_index], 0, allocation_size, 0));
        // 预留 allocation_size 字节的虚拟地址空间, 起始地址保存在 device_virtual_addr[device_index] 中.
        CUDA_DRIVER_CHECK(cuMemAddressReserve(&device_virtual_addr[device_index], allocation_size, 0, 0, 0));
        // 将当前 GPU 的物理显存映射到 device_virtual_addr[device_index].
        CUDA_DRIVER_CHECK(cuMemMap(device_virtual_addr[device_index], allocation_size, 0, allocation_handles[device_index], 0));
        // 映射后需要设置访问权限.
        // 允许当前 GPU 读写 device_virtual_addr[device_index] 对应的显存. 最后一个参数 1 表示只传入一份权限配置.
        access_descriptors[device_index].location = allocation_prop[device_index].location;
        access_descriptors[device_index].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CUDA_DRIVER_CHECK(cuMemSetAccess(device_virtual_addr[device_index], allocation_size, &access_descriptors[device_index], 1));
        // 一个 unsigned 存放两个 BF16. 0x3f80 表示 1.0, 0x4000 表示 2.0.
        unsigned packed_input_pair = device_index == 0 ? 0x3f803f80u : 0x40004000u;
        unsigned host_input[] = {packed_input_pair, packed_input_pair, packed_input_pair, packed_input_pair};
        // 通过各自的普通地址写入 4 个 unsigned, 即 GPU0 写入 8 个 1.0, GPU1 写入 8 个 2.0.
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(device_virtual_addr[device_index]), host_input, sizeof(host_input), cudaMemcpyHostToDevice));
        // 等待当前 GPU 完成初始化, 确保核函数读取前两块 GPU 的输入都已就绪.
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaSetDevice(0));
    // 为多播对象单独预留一段虚拟地址空间. multicast_virtual_address 指向全局显存, 与 CTA 的共享内存无关.
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&multicast_virtual_address, allocation_size, 0, 0, 0));
    // 将多播对象 multicast_handle 映射到 multicast_virtual_address, 两块 GPU 仍然各自保留一份数据.
    // device_virtual_addr[0] ----> GPU0 显存 <----+
    //                                            +---- multicast_virtual_address
    // device_virtual_addr[1] ----> GPU1 显存 <----+
    CUDA_DRIVER_CHECK(cuMemMap(multicast_virtual_address, allocation_size, 0, multicast_handle, 0));
    // 最后一个参数 2 表示传入 access_descriptors[0] 和 access_descriptors[1],
    // 允许两块 GPU 权限通过多播虚拟地址发起读写.
    CUDA_DRIVER_CHECK(cuMemSetAccess(multicast_virtual_address, allocation_size, access_descriptors, 2));
    unsigned *device_reduction_result = nullptr, host_output[4]{};
    // 在 GPU0 上单独分配 16 字节, 保存归约结果,
    // 在广播覆盖输入后独立验证求和结果.
    CUDA_CHECK(cudaMalloc(&device_reduction_result, sizeof(host_output)));
    // 只在 GPU0 上启动一个 warp, 由线程 0 通过 multicast_virtual_address 读取两份输入, 逐元素求和后广播到两块 GPU.
    multimem_allreduce_kernel<<<1, 32>>>(reinterpret_cast<unsigned*>(multicast_virtual_address), device_reduction_result);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    // 检查归约结果. 每个位置都是 1.0 + 2.0 = 3.0, 两个 BF16 的 3.0 打包后为 0x40404040.
    CUDA_CHECK(cudaMemcpy(host_output, device_reduction_result, sizeof(host_output), cudaMemcpyDeviceToHost));
    verify::all_equal(host_output, 0x40404040u);
    CUDA_CHECK(cudaFree(device_reduction_result));

    // 分别通过 device_virtual_addr[0] 和 device_virtual_addr[1] 读回各自的显存, 检查两块 GPU 是否都收到了两次广播.
    for (int device_index = 0; device_index < 2; ++device_index) {
        CUDA_CHECK(cudaSetDevice(device_index));
        CUDA_CHECK(cudaMemcpy(host_output, reinterpret_cast<void*>(device_virtual_addr[device_index]), sizeof(host_output), cudaMemcpyDeviceToHost));
        // 第一次广播写入 8 个 3.0, 第二次只将前 4 个元素改为 4.0.
        // 每块 GPU 最终都应得到 [4,4,4,4,3,3,3,3].
        const unsigned expected_output[] = {0x40804080u, 0x40804080u, 0x40404040u, 0x40404040u};
        verify::equal(host_output, expected_output);
    }
    CUDA_CHECK(cudaSetDevice(0));
    // 先解除 multicast_virtual_address 与 multicast_handle 的映射, 再释放预留的虚拟地址空间. 两块 GPU 的物理显存仍绑定在 multicast_handle 上.
    CUDA_DRIVER_CHECK(cuMemUnmap(multicast_virtual_address, allocation_size));
    CUDA_DRIVER_CHECK(cuMemAddressFree(multicast_virtual_address, allocation_size));
    for (int device_index = 0; device_index < 2; ++device_index) {
        CUDA_CHECK(cudaSetDevice(device_index));
        // 解除当前 GPU 的物理显存与 multicast_handle 在 [0, allocation_size) 区间的绑定.
        CUDA_DRIVER_CHECK(cuMulticastUnbind(multicast_handle, device_index, 0, allocation_size));
        // 解除普通地址 device_virtual_addr[device_index] 的映射, 再释放对应的虚拟地址空间.
        CUDA_DRIVER_CHECK(cuMemUnmap(device_virtual_addr[device_index], allocation_size));
        CUDA_DRIVER_CHECK(cuMemAddressFree(device_virtual_addr[device_index], allocation_size));
        // 释放当前 GPU 的物理显存句柄.
        CUDA_DRIVER_CHECK(cuMemRelease(allocation_handles[device_index]));
    }
    // 两块 GPU 的显存都已解绑, 最后释放多播对象的句柄 multicast_handle.
    CUDA_DRIVER_CHECK(cuMemRelease(multicast_handle));
}
