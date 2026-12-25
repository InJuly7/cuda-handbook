# Hopper / SM90 / cuda / runtime

已学习 3 / 3

- [x] [Driver entry point lookup](driver_entry_point.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.runtime.driver_entry_point -->
  - Versioned lookup returns a callable pointer for cuTensorMapEncodeTiled.
  - 先修 [tensor_map](../tma/tensor_map.cu)
- [x] [Programmatic dependent launch](programmatic_launch.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.runtime.programmatic_launch -->
  - A secondary kernel waits for a primary grid before consuming its output using the programmatic serialization launch attribute.
  - 先修 [stream](../../../sm80/cuda/runtime/stream.cu)
- [x] [Runtime cluster launch attribute](cluster_launch_attribute.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.cuda.runtime.cluster_launch_attribute -->
  - cudaLaunchKernelEx specifies a two-CTA cluster at runtime; each CTA observes its cluster-relative rank.
  - 先修 [programmatic_launch](programmatic_launch.cu), [cluster_group](../cluster/cluster_group.cu)
