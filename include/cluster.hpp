#pragma once

template <unsigned CTAs, unsigned Threads>
struct ClusterBarrierModel {
    unsigned pending = CTAs * Threads;
    unsigned next_round[CTAs][Threads]{};
    bool arrived[CTAs][Threads]{};
    unsigned phase = 0;

    bool visible[CTAs][CTAs]{};

    void update_visible(unsigned accessor, unsigned owner, bool value) { visible[accessor][owner] = value; }

    void cluster_arrive_relaxed(unsigned rank, unsigned tid) {
        arrived[rank][tid] = true;
        ++next_round[rank][tid];
        if (--pending == 0) {
            ++phase;
            pending = CTAs * Threads;
        }
    }

    bool cluster_wait(unsigned rank, unsigned tid) const { return phase >= next_round[rank][tid]; }

    void reset_arrive() {
        for (unsigned cta = 0; cta < CTAs; ++cta) {
            for (unsigned tid = 0; tid < Threads; ++tid) {
                arrived[cta][tid] = false;
            }
        }
    }
};

template <int N>
struct SyncModel {
    int pending = N;
    unsigned phase = 0;
    bool waiting[N]{};

    void sync() {
        for (int i = 0; i < N; ++i) {
            waiting[i] = true;
            --pending;
        }
        for (int i = 0; i < N; ++i) {
            waiting[i] = false;
        }
        pending = N;
        ++phase;
    }
};
