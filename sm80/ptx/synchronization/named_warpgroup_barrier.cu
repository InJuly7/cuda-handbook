/* demo-meta
{
  "id": "sm80.ptx.synchronization.named_warpgroup_barrier",
  "title": "Runtime named warpgroup barrier",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "barrier.cta.sync",
    "barrier.cta.arrive"
  ],
  "variants": [],
  "knowledge_points": [
    "One warpgroup completes barrier 1 while barrier 2 is still waiting for 96 threads."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.bar_sync",
    "sm80.ptx.synchronization.bar_arrive",
    "sm80.ptx.synchronization.atom_cas_memory_order"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include <cuda/atomic>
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

// barrier.cta.sync id,count: CTA (thread block) 内的命名屏障, id 选择 16 个屏障中的一个 (0..15).
// count 是此屏障等待的线程数, 必须为 warp 大小 (32) 的整数倍, 参与的 warp 到达同一 id 后才能继续.
// .sync 同时保证参与者此前的内存写入对同一屏障中的其他线程可见.
// %0=id ("r", 运行时 32 位寄存器), %1=count ("n", 编译期立即数);
// memory clobber 约束编译器重排.
#define BAR_CTA_SYNC(id, count) asm volatile("barrier.cta.sync %0, %1;" ::"r"(id), "n"(count) : "memory")
// barrier.cta.arrive id,count: 登记当前 warp 到达指定屏障, 不等待其余 warp 到达.
// 操作数约束同 BAR_CTA_SYNC, 同一轮到达后不能再次对相同屏障执行 arrive/sync.
#define BAR_CTA_ARRIVE(id, count) asm volatile("barrier.cta.arrive %0, %1;" ::"r"(id), "n"(count) : "memory")
__global__ void named_warpgroup_barrier_kernel(const int* in, int* out, int* phase) {
    __shared__ int values[256];
    int i = threadIdx.x;
    int warp_id = i / 32;
    int group = warp_id < 4 ? 0 : 1;
    int barrier_id = group + 1;
    // 256 个线程组成 8 个 warp, 将连续 4 个 warp (128 个线程) 分成一组:
    // group=0: warp 0..3 (T0..T127)   -> barrier id=1, count=128
    // group=1: warp 4..7 (T128..T255) -> barrier id=2, count=128
    // 每个线程根据自己的 warp_id 选择 barrier_id, 同一个 warp 内的选择相同.
    // count=128 表示该 barrier 等待 128 个线程到达, 参与者由实际传入相同 barrier_id 的线程决定.
    // 用 phase (Host 初始化为 0) 控制实验的到达顺序, 观察两个独立屏障同时存在的情况.
    // 时序图 (write/read 指 shared memory, wait 指 phase 的自旋等待):
    // phase update 行表示当前阶段结束时, 由对应线程发布下一阶段.
    // Time ->          | phase=0                  | phase=1                  | phase=2                  | phase=3
    // -----------------+--------------------------+--------------------------+--------------------------+-----------------
    // G0: warp 0..3    | wait(phase>=1)           | write -> sync(1,128)     | read / return            | read / return
    // G1: warp 4       | write -> arrive(2,128)   | wait(phase>=3)           | wait(phase>=3)           | read / return
    // G1: warp 5..7    | wait(phase>=2)           | wait(phase>=2)           | write -> sync(2,128)     | read / return
    // Barrier 1        | 0/128                    | 0 -> 128/128 (done)      | completed                | completed
    // Barrier 2        | 0 -> 32/128              | 32/128                   | 32 -> 128/128 (done)     | completed
    // phase update     | T128: store(1)           | T0: store(2)             | T160: store(3)           | -
    // sync 返回后该组就可以读取, read 可能跨越后续 phase, 不要求精确的时间重叠.
    // 关键时刻 phase=1: barrier 2 尚缺 96 个线程, barrier 1 仍可独立完成.
    cuda::atomic_ref<int, cuda::thread_scope_block> ready(*phase);
    if (group == 0) {
        // 等待 warp 4 已先到达 barrier 2,
        // 此时 barrier 2 只到达 32 个线程, 还缺 96 个.
        while (ready.load(cuda::memory_order_acquire) < 1) {
        }
        values[i] = in[i];
        // group 0 的 128 个线程独立完成 barrier 1, 即使 barrier 2 尚未完成也能继续.
        BAR_CTA_SYNC(barrier_id, 128);
        if (i == 0) ready.store(2, cuda::memory_order_release);
    } else if (warp_id == 4) {
        values[i] = in[i];
        // warp 4 先贡献 32 个到达, 不阻塞, 然后通知 group 0 开始.
        BAR_CTA_ARRIVE(barrier_id, 128);
        if (i == 128) ready.store(1, cuda::memory_order_release);
        // 已贡献过到达, 用 acquire 等待 barrier 2 完成后再读其他 warp 写入的数据.
        while (ready.load(cuda::memory_order_acquire) < 3) {
        }
    } else {
        // warp 5..7 故意延迟到达, 直到 group 0 已通过 barrier 1.
        while (ready.load(cuda::memory_order_acquire) < 2) {
        }
        values[i] = in[i];
        // 贡献剩余 96 个到达, 加上 warp 4 的 32 个, barrier 2 才能完成.
        BAR_CTA_SYNC(barrier_id, 128);
        // T160 在 barrier 2 完成后发布 phase=3, warp 4 acquire 后能读取组内数据.
        if (i == 160) ready.store(3, cuda::memory_order_release);
    }
    // 在组内将读取位置向后偏移 33, 超出组尾后回到组首.
    // T0 读取 values[33]=34 (跨 warp), T127 读取 values[32]=33 (回绕).
    // T128 读取 values[161]=162, 仍在 group=1 的数据范围内.
    out[i] = values[group * 128 + (i + 33) % 128];
}
int main() {
    int host[256]{}, host_phase = 0;
    int *device = nullptr, *device_phase = nullptr;
    int host_in[256];
    for (int i = 0; i < 256; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&device_phase, sizeof(int)));
    CUDA_CHECK(cudaMemset(device_phase, 0, sizeof(int)));

    named_warpgroup_barrier_kernel<<<1, 256>>>(device_in, device, device_phase);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&host_phase, device_phase, sizeof(host_phase), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i / 128 * 128 + (i + 33) % 128 + 1; });
    verify::require(host_phase == 3);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_phase));
}
