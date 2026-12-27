#include "../../../include/mbarrier_model.hpp"

#include <cassert>
#include <optional>

constexpr int GridCTAs = 2;
constexpr int ThreadsPerCTA = 32;
constexpr int WarpSize = 32;
constexpr int WarpsPerCTA = (ThreadsPerCTA + WarpSize - 1) / WarpSize;

constexpr int ClusterCTAs = 2;
constexpr int Clusters = GridCTAs / ClusterCTAs;
constexpr int ThreadsPerCluster = ClusterCTAs * ThreadsPerCTA;

struct Cluster;
struct CTA;

struct Thread {
    CTA* cta = nullptr;
    int rank = -1, tid = -1;
    int done = -1;
    MBarrierModel* mbarrier_addr = nullptr;
    MBarrierModel* another_mbarrier_addr = nullptr;

    void init(CTA& owner, int cta_rank, int thread_id) {
        cta = &owner;
        rank = cta_rank;
        tid = thread_id;
    }
};

struct CTA {
    Cluster* cluster = nullptr;
    int rank = -1;
    std::optional<MBarrierModel> mbarrier;
    Thread threads[ThreadsPerCTA]{};
    SyncModel<ThreadsPerCTA> cta_sync;

    void init(Cluster& owner, int cta_rank) {
        cluster = &owner;
        rank = cta_rank;
    }

    void allocate_mbarrier() {
        mbarrier.emplace();
        for (auto& thread : threads) {
            thread.mbarrier_addr = &thread.cta->mbarrier.value();
        }
    }
};

struct Cluster {
    CTA ctas[ClusterCTAs]{};
    std::optional<ClusterBarrierModel<ClusterCTAs, ThreadsPerCTA>> cluster_barrier;
    SyncModel<ThreadsPerCluster> cluster_sync;

    MBarrierModel* mapa_shared(unsigned target_rank) { return &ctas[target_rank].mbarrier.value(); }

    auto& allocate_cluster_barrier() { return cluster_barrier.emplace(); }
};

struct Grid {
    Cluster clusters[Clusters]{};
};

int main() {
    int out[GridCTAs] = {-1, -1};
    Grid grid{};
    auto& cluster = grid.clusters[0];
    auto& ctas = cluster.ctas;

    // 初始化 cta, threads
    for (int rank = 0; rank < ClusterCTAs; ++rank) {
        ctas[rank].init(cluster, rank);
        for (int tid = 0; tid < ThreadsPerCTA; ++tid) {
            ctas[rank].threads[tid].init(ctas[rank], rank, tid);
        }
    }
    // 分配 cluster 中用于 CTA 粒度同步的 barrier
    auto& cluster_barrier = cluster.allocate_cluster_barrier();

    // 分配每个 CTA 的 mbarrier 对象
    for (auto& cta : ctas) {
        cta.allocate_mbarrier();
    }

    for (int rank = 0; rank < ClusterCTAs; ++rank) {
        auto& t0 = ctas[rank].threads[0];
        t0.mbarrier_addr->init(1);
        assert(t0.mbarrier_addr->expected == 1);
        cluster_barrier.update_visible(rank, rank, true);
        assert(cluster_barrier.visible[rank][rank] == true);
        t0.mbarrier_addr->init_release();
        assert(t0.mbarrier_addr->released == true);
        ctas[rank].cta_sync.sync();
    }

    for (int rank = 0; rank < ClusterCTAs; ++rank) {
        for (int tid = 0; tid < ThreadsPerCTA; ++tid) {
            cluster_barrier.cluster_arrive_relaxed(rank, tid);
            // cluster 最后一个线程未到达时, CTA_0, T0 还在阻塞
            if (cluster_barrier.pending == 1) {
                int rank_r = 0, thread_id = 0;
                if (cluster_barrier.cluster_wait(rank_r, thread_id)) return 1;
            }
        }
    }

    for (int accessor_rank = 0; accessor_rank < ClusterCTAs; ++accessor_rank) {
        // 检查所有线程都已到达
        for (int tid = 0; tid < ThreadsPerCTA; ++tid) {
            if (!cluster_barrier.cluster_wait(accessor_rank, tid)) return 1;
        }
        const auto& accessor_mbarrier = ctas[accessor_rank].mbarrier;
        if (!accessor_mbarrier || !accessor_mbarrier->released) return 1;
        for (int owner_rank = 0; owner_rank < ClusterCTAs; ++owner_rank) {
            if (owner_rank == accessor_rank) continue;
            const auto& owner_mbarrier = ctas[owner_rank].mbarrier;
            if (!owner_mbarrier || !owner_mbarrier->released) return 1;
            cluster_barrier.update_visible(accessor_rank, owner_rank, true);
        }
    }
    cluster_barrier.reset_arrive();

    for (int accessor_rank = 0; accessor_rank < ClusterCTAs; ++accessor_rank) {
        auto& t0 = ctas[accessor_rank].threads[0];
        for (int owner_rank = 0; owner_rank < ClusterCTAs; ++owner_rank) {
            if (accessor_rank == owner_rank) continue;
            if (!cluster_barrier.visible[accessor_rank][owner_rank]) return 1;
            t0.another_mbarrier_addr = cluster.mapa_shared(owner_rank);
            t0.another_mbarrier_addr->arrive();
        }
    }
    for (int rank = 0; rank < ClusterCTAs; ++rank) {
        auto& t0 = ctas[rank].threads[0];
        do {
            const bool p = t0.mbarrier_addr->wait(0);
            t0.done = p ? 1 : 0;
        } while (!t0.done);
        out[t0.rank] = t0.done;

        ctas[rank].cta_sync.sync();
    }
    cluster.cluster_sync.sync();

    return out[0] == 1 && out[1] == 1 ? 0 : 1;
}
