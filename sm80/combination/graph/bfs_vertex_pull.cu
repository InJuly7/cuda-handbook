/* demo-meta
{
  "id": "sm80.combination.graph.bfs_vertex_pull",
  "title": "BFS vertex pull",
  "stage": "sm80",
  "kind": "combination",
  "topic": "graph",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A level-synchronous traversal assigns minimal hop distance; repeated edges do not rediscover vertices. Each destination lane inspects its incoming adjacency list (CSC) for a predecessor at the previous depth."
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
    349,
    353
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

__global__ void bfs_vertex_pull_kernel(const int* offsets, const int* edges, int* levels, int depth) {
    int v = threadIdx.x;
    if (v >= 8 || atomicAdd(levels + v, 0) != -1) return;
    // 按 CSC 入边遍历, 找到第一个属于当前深度的前驱后即可停止.
    for (int e = offsets[v]; e < offsets[v + 1]; ++e) {
        if (atomicAdd(levels + edges[e], 0) == depth) {
            atomicExch(levels + v, depth + 1);
            return;
        }
    }
}
int main() {
    const int offsets[9] = {0, 0, 2, 3, 5, 6, 7, 10, 10};
    const int edges[10] = {0, 0, 0, 1, 2, 1, 2, 3, 4, 5};
    int host[8] = {0, -1, -1, -1, -1, -1, -1, -1}, *off = nullptr, *edge = nullptr, *levels = nullptr;
    CUDA_CHECK(cudaMalloc(&off, sizeof(offsets)));
    CUDA_CHECK(cudaMalloc(&edge, sizeof(edges)));
    CUDA_CHECK(cudaMalloc(&levels, sizeof(host)));
    CUDA_CHECK(cudaMemcpy(off, offsets, sizeof(offsets), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(edge, edges, sizeof(edges), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(levels, host, sizeof(host), cudaMemcpyHostToDevice));
    for (int depth = 0; depth < 4; ++depth) {
        bfs_vertex_pull_kernel<<<1, 32>>>(off, edge, levels, depth);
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
