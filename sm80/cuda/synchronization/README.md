# Ampere / SM80 / cuda / synchronization

已学习 0 / 3

- [ ] [Block synchronization](syncthreads.cu) · `sm_80`  <!-- lesson: sm80.cuda.synchronization.syncthreads -->
  - All block threads reach the barrier before reading other threads’ shared-memory writes.
  - 先修 [shared_memory](../memory/shared_memory.cu)
- [ ] [Warp synchronization](syncwarp.cu) · `sm_80`  <!-- lesson: sm80.cuda.synchronization.syncwarp -->
  - __syncwarp orders shared memory writes among participating lanes.
  - 先修 [shared_memory](../memory/shared_memory.cu), [warp_size](../execution/warp_size.cu)
- [ ] [Device fence with atomic publication](threadfence.cu) · `sm_80`  <!-- lesson: sm80.cuda.synchronization.threadfence -->
  - A release device fence before a relaxed atomic store and an acquire device fence after a relaxed atomic load publish the payload.
  - 先修 [atomic_add](../memory/atomic_add.cu), [atomic_exch](../memory/atomic_exch.cu)
