/* demo-meta
{
  "id": "sm80.ptx.synchronization.bar_arrive",
  "title": "Split CTA named barrier",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "bar.arrive"
  ],
  "variants": [],
  "knowledge_points": [
    "A producer warp arrives without waiting; consumer warp waits for both warps before reading shared payload."
  ],
  "prerequisites": [
    "sm80.ptx.synchronization.bar_sync"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "Producer and consumer each occupy one warp."
}
*/

#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
__global__ void demo(int* out) {
    __shared__ int s[32];
    if(threadIdx.x<32) {
        s[threadIdx.x]=threadIdx.x+1;
        asm volatile("bar.arrive 1, 64;" ::: "memory");
    } else {
        asm volatile("bar.sync 1, 64;" ::: "memory");
        out[threadIdx.x-32]=s[threadIdx.x-32];
    }
}
int main() {
    int host[32]{}, *device=nullptr;
    check(cudaMalloc(&device,sizeof(host)));
    demo<<<1,64>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host,device,sizeof(host),cudaMemcpyDeviceToHost));
    for(int i=0;i<32;++i) assert(host[i]==i+1);
    check(cudaFree(device));
}
