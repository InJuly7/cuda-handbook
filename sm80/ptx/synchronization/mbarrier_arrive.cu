/* demo-meta
{
  "id": "sm80.ptx.synchronization.mbarrier_arrive",
  "title": "mbarrier arrival and state",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "mbarrier.init",
    "mbarrier.arrive",
    "mbarrier.test_wait",
    "mbarrier.inval"
  ],
  "variants": [
    "mbarrier.init.shared.b64",
    "mbarrier.arrive.shared.b64",
    "mbarrier.test_wait.shared.b64"
  ],
  "knowledge_points": [
    "One arrival per lane completes the phase; test_wait on the state waits for all shared writes."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.bar_sync",
    "sm80.cuda.memory.cvta_generic_to_shared"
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

// mbarrier 的语义模型, 仅用于理解, 不调用. 可将 address 想象成 MBarrierModel*.
// 字段表示逻辑状态. 实际硬件以 64 位对象保存状态, arrive 原子更新状态并提供内存同步.
struct MBarrierModel {
    unsigned expected;  // 每轮预期到达次数.
    unsigned pending;   // 本轮剩余到达次数.
    unsigned phase;     // 当前同步轮次.
    bool valid;         // 对象是否有效.

    // MBARRIER_INIT(address, 32) 对应 address->init(32).
    void init(unsigned count) {
        expected = count;
        pending = count;
        phase = 0;
        valid = true;
    }

    // MBARRIER_ARRIVE(state, address) 对应 state = address->arrive().
    uint64_t arrive() {
        uint64_t state = phase;  // 用 phase 表示真实 token 的等待语义.
        --pending;
        if (pending == 0) {
            ++phase;
            pending = expected;
        }
        return state;
    }

    // MBARRIER_TEST_WAIT(done, address, state) 对应 done = address->test_wait(state).
    // state 必须来自同一个 barrier 的当前轮或刚完成的上一轮.
    bool test_wait(uint64_t state) const { return phase != state; }

    // MBARRIER_INVAL(address) 对应 address->inval().
    void inval() { valid = false; }
};

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// mbarrier.init.shared.b64 [addr], count: addr 为 shared 字节地址, count 是每个 phase 的预期到达次数.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")

// mbarrier.arrive.shared.b64 state, [addr]: 当前线程到达 barrier, 将待到达次数减 1.
// state 是 64 位 opaque token (不透明状态标记), 记录执行 arrive 前的 phase, 供后续等待使用.
// arrive 本身不会等待其他线程. 当剩余到达次数变为 0 时, 此 phase 完成并进入下一 phase.
#define MBARRIER_ARRIVE(state, addr) asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(addr) : "memory")

// mbarrier.test_wait.shared.b64 p, [addr],
// state: 检查 state 所代表的 phase 是否已经完成.
// p 为 PTX 谓词寄存器, selp.u32 将其转换为 0 或 1, 通过 done 返回给 C++.
#define MBARRIER_TEST_WAIT(done, addr, state)                        \
    asm volatile(                                                    \
        "{ .reg .pred p; mbarrier.test_wait.shared.b64 p, [%1], %2;" \
        " selp.u32 %0, 1, 0, p; }"                                   \
        : "=r"(done)                                                 \
        : "r"(addr), "l"(state)                                      \
        : "memory")

// mbarrier.inval.shared.b64 [addr]: 将 shared memory 中的 barrier 对象标记为无效.
#define MBARRIER_INVAL(addr) asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(addr) : "memory")

__global__ void mbarrier_arrive_kernel(const int* in, int* out) {
    // 使用 mbarrier 实现分离式同步 (Split-phase Barrier), 保证线程之间能够安全地交换 shared memory 中的数据.
    // mbarrier = memory barrier, 由 shared memory 中按 8 字节对齐的 64 位对象保存状态.
    __shared__ __align__(8) unsigned long long barrier;
    __shared__ int shared[32];
    // address 指向所有 lane 共同使用的同一个 barrier 对象.
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    // 只由 lane 0 初始化 barrier, 相当于模型中的 address->init(32).
    // 32 表示本轮预期执行 32 次 arrive, 将 expected 和 pending 都初始化为 32, phase 初始化为 0.
    if (threadIdx.x == 0) MBARRIER_INIT(address, 32);
    // 等待 lane 0 完成初始化, 此后所有 lane 才可使用 barrier.
    __syncwarp();

    // 每个 lane 先执行 1 次 shared memory 写入, 再执行 1 次 arrive.
    // 计数由 arrive 更新, 每个 lane 也可以在一次 arrive 前执行多次写入.
    shared[threadIdx.x] = in[threadIdx.x];
    unsigned long long state;
    // 每个 lane 执行到这里时, 原子地将 address 指向的 barrier 的 pending 减 1.
    // 32 -> 31 -> ... -> 1 -> 0. 最后一次 arrive 使 phase 从 0 变为 1, pending 自动重置为 32.
    // 各 lane 的 state 记录自己所参与的 phase 0, 即使最后一次 arrive 已经推进了 phase.
    MBARRIER_ARRIVE(state, address);

    unsigned done;
    do {
        // 使用 state 检查该 lane 参与的 phase 0 是否已完成.
        // phase 仍为 0 时 done = 0, 继续检查. phase 推进到 1 后 done = 1, 循环结束.
        // 此时所有 lane 在 arrive 前的 shared memory 写入对当前 lane 可见.
        MBARRIER_TEST_WAIT(done, address, state);
    } while (!done);
    // 所有 32 次写入均已发布, 现在可以安全读取相邻 lane 写入的数据.
    out[threadIdx.x] = shared[threadIdx.x ^ 1];
    __syncwarp();
    // 在所有 lane 使用完 barrier 后由 lane 0 将对象标记为无效.
    if (threadIdx.x == 0) MBARRIER_INVAL(address);
}

int main() {
    int* device = nullptr;
    int host[32]{};
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mbarrier_arrive_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i ^ 1) + 1; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
