# Ampere / SM80 / ptx / synchronization

已学习 3 / 5

- [x] [Named CTA barrier](bar_sync.cu) - `sm_80` 12-21 14:31 <!-- lesson: sm80.ptx.synchronization.bar_sync -->
  - Two disjoint pairs of warps synchronize using separate named barriers with a count of 64, then all four warps synchronize using a count of 128. Shared-memory exchange is verified at both scopes.
  - 先修 [syncthreads](../../cuda/synchronization/syncthreads.cu)
- [x] [mbarrier arrival and state](mbarrier_arrive.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.synchronization.mbarrier_arrive -->
  - One arrival per lane completes the phase; test_wait on the state waits for all shared writes.
  - 先修 [bar_sync](bar_sync.cu), [cvta_generic_to_shared](../../cuda/memory/cvta_generic_to_shared.cu)
- [x] [Split CTA named barrier](bar_arrive.cu) - `sm_80` 12-21 20:34 <!-- lesson: sm80.ptx.synchronization.bar_arrive -->
  - A producer warp arrives without waiting; consumer warp waits for both warps before reading shared payload.
  - 先修 [bar_sync](bar_sync.cu)
- [ ] [System-scope CAS memory ordering](atom_cas_memory_order.cu) - `sm_80`  <!-- lesson: sm80.ptx.synchronization.atom_cas_memory_order -->
  - A producer releases a payload through a flag, an acquiring consumer sees the payload, and a relaxed CAS resets the flag.
  - 先修 [atomic_cas](../../cuda/memory/atomic_cas.cu)
- [ ] [Runtime named warpgroup barrier](named_warpgroup_barrier.cu) - `sm_80`  <!-- lesson: sm80.ptx.synchronization.named_warpgroup_barrier -->
  - Disjoint warpgroups synchronize their own 128 threads using different barrier ids.
  - 先修 [bar_sync](bar_sync.cu)
