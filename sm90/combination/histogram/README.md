# Hopper / SM90 / combination / histogram

已学习 1 / 1

- [x] [Distributed shared-memory histogram combine](cluster_histogram.cu) - `sm_90` 12-27 18:09 <!-- lesson: sm90.combination.histogram.cluster_histogram -->
  - Each CTA makes a local histogram and the cluster reads the peer bins before either CTA exits.
  - 先修 [cluster_group](../../cuda/cluster/cluster_group.cu), [histogram_private](../../../sm80/combination/histogram/histogram_private.cu)
