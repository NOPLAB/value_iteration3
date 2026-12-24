#!/usr/bin/env python3
"""Compile Node B's actual actionCost without ROS, against fixed-point fixtures."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

source = (Path(sys.argv[1]) / 'src/ValueIterator.cpp').read_text()
start = source.index('uint64_t ValueIterator::actionCost(')
end = source.index('\n}', start) + 2
method = source[start:end]
with tempfile.TemporaryDirectory() as directory:
    cpp = Path(directory) / 'test.cpp'
    cpp.write_text('''
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
struct State {
    int ix_, iy_, it_;
    uint64_t total_cost_, penalty_, local_penalty_;
    bool free_;
};
struct Transition { int _dix, _diy, _dit; uint64_t _prob; };
struct Action { std::vector<std::vector<Transition>> _state_transitions; };
struct ValueIterator {
    static constexpr int prob_base_bit_ = 18;
    static constexpr uint64_t max_cost_ = 262144000000000;
    int cell_num_x_=2, cell_num_y_=1, cell_num_t_=1;
    std::vector<State> states_;
    int toIndex(int x, int, int) { return x; }
    uint64_t actionCost(State&, Action&);
};
''' + method + '''
int main() {
    ValueIterator vi;
    constexpr auto cap = ValueIterator::max_cost_;
    vi.states_ = {{0,0,0,cap,2,3,true},{1,0,0,13,5,4,true}};
    Action a{{{{0,0,0,131072},{1,0,0,131072}}}};
    // Same fixed-point rule as Rust: two buckets, each with weight 1/2.
    // Both value*weight and the weighted sum must be evaluated before shifting.
    auto check = [&](const char* name, uint64_t expected) {
        const auto actual = vi.actionCost(vi.states_[0], a);
        if (actual == expected) return true;
        std::cerr << name << ": expected=" << expected << " actual=" << actual << '\\n';
        return false;
    };
    bool ok = check("overflow below cap", (cap + 5 + 22) / 2);
    // Here both products fit in u64, but their sum does not.
    vi.states_[0].total_cost_ = vi.states_[1].total_cost_ = 70000000000000;
    // 70e12 * 2^18 is just below 2^64: push both buckets above that limit.
    vi.states_[0].total_cost_ += 1000000000000;
    vi.states_[1].total_cost_ += 1000000000000;
    ok = check("sum overflow", 71000000000007) && ok;
    vi.states_[0].total_cost_ = vi.states_[1].total_cost_ = cap;
    ok = check("post-shift cap", cap) && ok;
    vi.states_[1].free_ = false;
    ok = check("blocked successor", cap) && ok;
    vi.states_[1].free_ = true;
    vi.states_[0].total_cost_ = 13;
    vi.states_[1].total_cost_ = 20;
    ok = check("non-overflow truncation", 23) && ok;
    if (ok) std::cout << "Node B actionCost: 5 fixtures passed\\n";
    return !ok;
}
''')
    binary = cpp.with_suffix('')
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-Wall', '-Wextra',
                    '-Werror', str(cpp), '-o', str(binary)], check=True)
    sys.exit(subprocess.run([str(binary)]).returncode)
