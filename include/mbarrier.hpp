#pragma once

struct MBarrierModel {
    unsigned expected = 0;
    unsigned pending = 0;
    unsigned phase = 0;
    int tx_count = 0;
    bool valid = false;
    bool released = false;
    bool async_visible = false;

    void init(unsigned count = 1) {
        expected = pending = count;
        phase = 0;
        tx_count = 0;
        valid = true;
        released = async_visible = false;
    }

    void init_release() { released = true; }

    void arrive() {
        --pending;
        if (pending == 0 && tx_count == 0) {
            ++phase;
            pending = expected;
        }
    }

    bool wait(unsigned parity = 0) const { return (phase & 1u) != parity; }
};
