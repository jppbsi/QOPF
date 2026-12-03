// Same complete-graph minimax OPF as opf_profile.py, compiled for larger grids.
// Binary I/O uses native little-endian uint64/int64/double; see native_profile.py.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;
using u64 = std::uint64_t;
using i64 = std::int64_t;

template<class T> void read_array(std::vector<T>& values) {
    std::cin.read(reinterpret_cast<char*>(values.data()), values.size()*sizeof(T));
    if (!std::cin) throw std::runtime_error("Truncated input");
}
template<class T> void write_array(const std::vector<T>& values) {
    std::cout.write(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(T));
}
struct Entry { double cost; u64 ticket, node, version; };
struct Later {
    bool operator()(const Entry& a, const Entry& b) const {
        return a.cost != b.cost ? a.cost > b.cost : a.ticket > b.ticket;
    }
};

int main() {
    try {
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        std::vector<u64> header(3);
        read_array(header);
        const auto n=header[0], dim=header[1], p=header[2];
        if (!n || !dim || !p || p>n) throw std::runtime_error("Invalid dimensions");
        std::vector<double> x(n*dim);
        std::vector<i64> truth(n), prototypes(p);
        read_array(x); read_array(truth); read_array(prototypes);
        std::vector<double> cost(n, std::numeric_limits<double>::infinity());
        std::vector<i64> pred(n, -1), label(n, -1), counts(n, 0);
        std::vector<u64> version(n, 0);
        std::vector<std::uint8_t> settled(n, 0);
        std::priority_queue<Entry, std::vector<Entry>, Later> queue;
        u64 ticket=0, stale=0, pending=0;
        for (const auto node: prototypes) {
            if (node<0 || static_cast<u64>(node)>=n) throw std::runtime_error("Invalid prototype");
            cost[node]=0.; label[node]=truth[node];
            queue.push({0., ticket++, static_cast<u64>(node), 0});
        }
        std::vector<std::array<double,14>> steps;
        steps.reserve(n);
        std::vector<std::pair<u64,double>> targets;
        targets.reserve(n);
        const auto start=Clock::now();
        while (!queue.empty()) {
            const auto e=queue.top(); queue.pop();
            const auto s=e.node;
            if (settled[s] || version[s]!=e.version) { ++stale; ++pending; continue; }
            settled[s]=1;
            targets.clear();
            u64 eligible=0, decreases=0;
            const auto distance_start=Clock::now();
            for (u64 t=0; t<n; ++t) {
                if (!(cost[t]>e.cost)) continue;
                ++eligible;
                double distance=0.;
                for (u64 j=0; j<dim; ++j) {
                    const double delta=x[t*dim+j]-x[s*dim+j];
                    distance += delta*delta;
                }
                const double tentative=std::max(e.cost, distance);
                if (tentative<cost[t]) {
                    targets.emplace_back(t, tentative);
                    decreases += std::isfinite(cost[t]);
                }
            }
            const double distance_seconds=std::chrono::duration<double>(Clock::now()-distance_start).count();
            for (const auto& item: targets) {
                const auto t=item.first;
                cost[t]=item.second; pred[t]=s; label[t]=label[s];
                ++counts[t]; ++version[t];
                queue.push({cost[t], ticket++, t, version[t]});
            }
            const double k=targets.size();
            steps.push_back({double(steps.size()),double(s),e.cost,double(n),double(eligible),
                             double(eligible),k,k-decreases,double(decreases),k,double(pending),
                             double(queue.size()),distance_seconds,std::sqrt(double(n)*(k+1.))});
            pending=0;
            if (n>=100000 && steps.size()%(n/4)==0)
                std::cerr << "  sources " << steps.size() << "/" << n << "\n";
        }
        const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
        const std::vector<u64> output_header={static_cast<u64>(steps.size()),stale,ticket};
        write_array(output_header);
        std::cout.write(reinterpret_cast<const char*>(&seconds),sizeof(seconds));
        write_array(cost); write_array(pred); write_array(label); write_array(counts);
        write_array(steps);
        if (!std::cout) throw std::runtime_error("Output failed");
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
