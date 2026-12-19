# Ampere / SM80 / combination / graph

已学习 0 / 5

- [ ] [BFS vertex push](bfs_vertex_push.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_vertex_push -->
  - A level-synchronous traversal assigns minimal hop distance; repeated edges do not rediscover vertices. Distinct threads process vertex push.
  - 先修 [spmv_csr](../sparse/spmv_csr.cu), [atomic_cas](../../cuda/memory/atomic_cas.cu), [atomic_add](../../cuda/memory/atomic_add.cu), [atomic_exch](../../cuda/memory/atomic_exch.cu)
- [ ] [BFS vertex pull](bfs_vertex_pull.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_vertex_pull -->
  - A level-synchronous traversal assigns minimal hop distance; repeated edges do not rediscover vertices. Each destination lane inspects its incoming adjacency list (CSC) for a predecessor at the previous depth.
  - 先修 [spmv_csr](../sparse/spmv_csr.cu), [atomic_cas](../../cuda/memory/atomic_cas.cu), [atomic_add](../../cuda/memory/atomic_add.cu), [atomic_exch](../../cuda/memory/atomic_exch.cu)
- [ ] [BFS edge](bfs_edge.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_edge -->
  - A level-synchronous traversal assigns minimal hop distance; repeated edges do not rediscover vertices. Distinct threads process edge.
  - 先修 [spmv_csr](../sparse/spmv_csr.cu), [atomic_cas](../../cuda/memory/atomic_cas.cu), [atomic_add](../../cuda/memory/atomic_add.cu), [atomic_exch](../../cuda/memory/atomic_exch.cu)
- [ ] [BFS frontier compaction](bfs_frontier.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_frontier -->
  - New vertices reserve queue slots atomically; the next grid processes only the current frontier.
  - 先修 [bfs_vertex_push](bfs_vertex_push.cu), [atomic_add](../../cuda/memory/atomic_add.cu)
- [ ] [BFS shared frontier privatization](bfs_private_frontier.cu) - `sm_80`  <!-- lesson: sm80.combination.graph.bfs_private_frontier -->
  - New vertices reserve queue slots atomically; the next grid processes only the current frontier. Shared privatization reserves a contiguous global range per block.
  - 先修 [bfs_frontier](bfs_frontier.cu), [histogram_private](../histogram/histogram_private.cu)
