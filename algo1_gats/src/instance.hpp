// instance.hpp - PVRPTW instance in Cordeau et al. format (type 5), distances, patterns, granular neighbours.
//
// File format (http://neumann.hec.ca/chairedistributique/data/README.TXT):
//   line 1: type m n t            (type 5 = PVRPTW; m vehicles per day; n customers; t days)
//   next t lines: D Q             (max route duration, vehicle capacity) for each day
//   then for depot (i=0) and customers 1..n:  i x y d q f a list e l
//     d service duration, q demand per visit, f visit frequency, a number of allowed visit combinations,
//     list = combinations coded as decimal of a t-bit string, DAY 1 = LEFT-MOST bit; [e,l] service-start window.
// Conventions implemented (matching Vidal et al. 2013 / Cordeau et al. 2001):
//   * distance = travel time = Euclidean distance in double precision (no rounding);
//   * a route departs the depot at any time >= e_0 and must return by l_0;
//   * route duration = return time - departure time (includes service and waiting) must be <= D;
//   * at most m vehicles (non-empty routes) per day; load per route <= Q.
#pragma once
#include "common.hpp"

namespace pv {

struct Instance {
    std::string name, path, sha256;
    int type = 5, m = 0, n = 0, t = 0;
    std::vector<double> D, Q;                       // per day
    std::vector<double> x, y, svc, dem, e, l;       // index 0..n, 0 = depot
    std::vector<int> freq;                          // per node
    std::vector<std::vector<uint32_t>> patterns;    // per node: allowed day-masks (bit d <-> day d, 0-based)
    std::vector<uint8_t> allowedDay;                // [i*t+d] = 1 if some allowed pattern contains day d
    std::vector<double> dmat;                       // (n+1)^2
    std::vector<std::vector<int>> neigh;            // granular neighbour lists (customers only)
    double avgDepotDist = 0, avgDemand = 0, avgArc = 0, maxDist = 0;
    int totalVisitsLB = 0;                          // sum of frequencies

    inline double dist(int i, int j) const { return dmat[(size_t)i * (n + 1) + j]; }
    int nodes() const { return n + 1; }

    static uint32_t code_to_mask(long long code, int t) {
        uint32_t m = 0;
        for (int d = 0; d < t; ++d)
            if (code & (1LL << (t - 1 - d))) m |= (1u << d);
        return m;
    }

    void load(const std::string& file) {
        path = file;
        std::string txt = read_file(file);
        sha256 = sha256_hex(txt);
        auto slash = file.find_last_of('/');
        name = file.substr(slash == std::string::npos ? 0 : slash + 1);
        auto dot = name.find('.');
        if (dot != std::string::npos) name = name.substr(0, dot);
        std::stringstream ss(txt);
        ss >> type >> m >> n >> t;
        if (!ss || t <= 0 || t > 31 || n <= 0) throw std::runtime_error("bad header in " + file);
        if (type != 5) throw std::runtime_error("instance type " + std::to_string(type) + " is not PVRPTW (5)");
        std::string rest; std::getline(ss, rest);  // tolerate trailing tokens on header line
        D.resize(t); Q.resize(t);
        for (int d = 0; d < t; ++d) ss >> D[d] >> Q[d];
        int N = n + 1;
        x.assign(N, 0); y.assign(N, 0); svc.assign(N, 0); dem.assign(N, 0); e.assign(N, 0); l.assign(N, 0);
        freq.assign(N, 0); patterns.assign(N, {});
        for (int k = 0; k < N; ++k) {
            int id, f, a;
            ss >> id >> x[k] >> y[k] >> svc[k] >> dem[k] >> f >> a;
            if (!ss || id != k) throw std::runtime_error("bad node line " + std::to_string(k) + " in " + file);
            freq[k] = f;
            for (int c = 0; c < a; ++c) {
                long long code; ss >> code;
                uint32_t msk = code_to_mask(code, t);
                if (__builtin_popcount(msk) != f) throw std::runtime_error("pattern frequency mismatch at node " + std::to_string(k));
                patterns[k].push_back(msk);
            }
            ss >> e[k] >> l[k];
            if (!ss) throw std::runtime_error("bad time window at node " + std::to_string(k));
        }
        finalize();
    }

    void finalize(int granularK = 12) {
        int N = n + 1;
        dmat.assign((size_t)N * N, 0);
        double sum = 0; int cnt = 0; maxDist = 0;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                double v = std::sqrt((x[i] - x[j]) * (x[i] - x[j]) + (y[i] - y[j]) * (y[i] - y[j]));
                dmat[(size_t)i * N + j] = v;
                if (i != j) { sum += v; ++cnt; maxDist = std::max(maxDist, v); }
            }
        avgArc = cnt ? sum / cnt : 0;
        avgDepotDist = 0; avgDemand = 0; totalVisitsLB = 0;
        for (int i = 1; i <= n; ++i) { avgDepotDist += dist(0, i); avgDemand += dem[i]; totalVisitsLB += freq[i]; }
        avgDepotDist /= n; avgDemand /= n;
        allowedDay.assign((size_t)N * t, 0);
        for (int i = 1; i <= n; ++i)
            for (auto p : patterns[i])
                for (int d = 0; d < t; ++d) if (p >> d & 1) allowedDay[(size_t)i * t + d] = 1;
        build_neighbours(granularK);
    }

    // Correlation measure of Vidal et al. (2013): c_ij + g_wt*max(e_j - s_i - t_ij - l_i, 0) + g_tw*max(e_i + s_i + t_ij - l_j, 0)
    double corr(int i, int j) const {
        const double gwt = 0.2, gtw = 1.0;
        return dist(i, j) + gwt * std::max(e[j] - svc[i] - dist(i, j) - l[i], 0.0) + gtw * std::max(e[i] + svc[i] + dist(i, j) - l[j], 0.0);
    }
    void build_neighbours(int K) {
        neigh.assign(n + 1, {});
        for (int i = 1; i <= n; ++i) {
            std::vector<std::pair<double, int>> c;
            for (int j = 1; j <= n; ++j) if (j != i) c.push_back({std::min(corr(i, j), corr(j, i)), j});
            int k = std::min<int>(K, (int)c.size());
            std::partial_sort(c.begin(), c.begin() + k, c.end());
            for (int a = 0; a < k; ++a) neigh[i].push_back(c[a].second);
        }
    }

    // Pattern distance V_P for one customer: min over allowed patterns of Hamming distance (wrong frequency AND illegal combos).
    int pattern_dist(int i, uint32_t mask) const {
        int best = 1 << 30;
        for (auto p : patterns[i]) best = std::min(best, __builtin_popcount(p ^ mask));
        return best;
    }
    bool is_allowed(int i, uint32_t mask) const {
        for (auto p : patterns[i]) if (p == mask) return true;
        return false;
    }
};

}  // namespace pv
