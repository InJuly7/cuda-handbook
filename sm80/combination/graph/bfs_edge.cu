/* demo-meta
{
  "id": "sm80.combination.graph.bfs_edge",
  "title": "BFS edge",
  "stage": "sm80",
  "kind": "combination",
  "topic": "graph",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A level-synchronous traversal assigns minimal hop distance; repeated edges do not rediscover vertices. Distinct threads process edge."
  ],
  "prerequisites": [
    "sm80.combination.sparse.spmv_csr",
    "sm80.cuda.memory.atomic_cas",
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.memory.atomic_exch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    354,
    355
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void bfs_edge_kernel(const int* offsets, const int* edges, int* levels, int depth) {
    int e = threadIdx.x;
    if (e >= 10) return;
    int u = 0;
    // 通过 CSR 行偏移确定边 e 对应的源顶点.
    while (offsets[u + 1] <= e) ++u;
    // 只有当前深度的源顶点才能通过边发现下一层未访问的顶点.
    if (atomicAdd(levels + u, 0) == depth) atomicCAS(levels + edges[e], -1, depth + 1);
}
int main() {
    const int offsets[9] = {0, 3, 5, 7, 8, 9, 10, 10, 10};
    const int edges[10] = {1, 2, 1, 3, 4, 3, 5, 6, 6, 6};
    int host[8] = {0, -1, -1, -1, -1, -1, -1, -1}, *off = nullptr, *edge = nullptr, *levels = nullptr;
    CUDA_CHECK(cudaMalloc(&off, sizeof(offsets)));
    CUDA_CHECK(cudaMalloc(&edge, sizeof(edges)));
    CUDA_CHECK(cudaMalloc(&levels, sizeof(host)));
    CUDA_CHECK(cudaMemcpy(off, offsets, sizeof(offsets), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(edge, edges, sizeof(edges), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(levels, host, sizeof(host), cudaMemcpyHostToDevice));
    for (int depth = 0; depth < 4; ++depth) {
        bfs_edge_kernel<<<1, 32>>>(off, edge, levels, depth);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, levels, sizeof(host), cudaMemcpyDeviceToHost));
    const int expected[8] = {0, 1, 1, 2, 2, 2, 3, -1};
    verify::equal(host, expected);
    CUDA_CHECK(cudaFree(off));
    CUDA_CHECK(cudaFree(edge));
    CUDA_CHECK(cudaFree(levels));
}
