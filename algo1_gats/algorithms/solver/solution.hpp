// solution.hpp - plain solution representation, complete (non-incremental) evaluation, signatures and distances.
#pragma once
#include "instance.hpp"

namespace pv {

// Penalty coefficients for Phi(S) = C + lP*VP + lQ*VQ + lT*VT + lD*VD + lK*VK.
// Units: VP = visits (Hamming distance to nearest allowed pattern), VQ = demand units of excess load,
// VT = time units of lateness (customer service-start lateness + depot-return lateness), VD = time units of
// route-duration excess, VK = number of non-empty routes above the daily fleet limit m.
struct Penalty {
    double P = 1, Q = 1, T = 1, D = 1, K = 1;
    static Penalty initial(const Instance& I) {
        Penalty p;
        double d0 = std::max(1e-6, I.avgDepotDist);
        p.P = 2.0 * d0;                                   // ~ cost of a round trip per missing/extra visit
        p.Q = std::max(1e-6, d0 / std::max(1e-6, I.avgDemand));
        p.T = 1.0;                                        // time and distance share units in this benchmark
        p.D = 1.0;
        p.K = 2.0 * d0;
        return p;
    }
    Penalty scaled(double f) const { Penalty o = *this; o.P *= f; o.Q *= f; o.T *= f; o.D *= f; o.K *= f; return o; }
    std::string json() const { return JObj().num("P", P).num("Q", Q).num("T", T).num("D", D).num("K", K).done(); }
};

struct Sol {
    std::vector<std::vector<std::vector<int>>> r;  // [day][route] -> customer sequence (no depot)
    Sol() {}
    explicit Sol(int t) : r(t) {}
    int days() const { return (int)r.size(); }
    void normalize() {  // drop empty routes (route numbering is irrelevant for identical vehicles)
        for (auto& day : r) day.erase(std::remove_if(day.begin(), day.end(), [](const std::vector<int>& v) { return v.empty(); }), day.end());
    }
    void write(WBuf& b) const {
        b.put<int32_t>((int32_t)r.size());
        for (auto& day : r) {
            b.put<int32_t>((int32_t)day.size());
            for (auto& rt : day) { std::vector<int32_t> v(rt.begin(), rt.end()); b.vec(v); }
        }
    }
    static Sol read(RBuf& b) {
        Sol s(b.get<int32_t>());
        for (auto& day : s.r) {
            int nr = b.get<int32_t>();
            for (int k = 0; k < nr; ++k) { auto v = b.vec<int32_t>(); day.emplace_back(v.begin(), v.end()); }
        }
        return s;
    }
};

// ---------------------------------------------------------------- route evaluation (reference implementation)
// Schedule model ("lateness" relaxation): depart at time e_0 (=0), S_k = max(arrival_k, e_k); if S_k > l_k the
// lateness S_k - l_k is counted and the late start propagates. Return lateness = max(0, R - l_0).
// Duration: the departure is delayed by delta* = max(0, min(W, F)) where W = total waiting and
// F = min_k (cumW_k + max(0, l_k - S_k)) over customers and the depot return (Savelsbergh forward time slack,
// restricted to not increase existing lateness). duration = R - delta* (R unchanged since delta* <= W).
// For feasible routes this is exactly the minimum route duration over all feasible departure times.
struct RouteStats {
    double dist = 0, load = 0, lateCust = 0, lateDepot = 0, W = 0, F = INF, R = 0, depart = 0, duration = 0, durExcess = 0;
    std::vector<double> start;  // service start times (with the departure-0 schedule, before delaying)
    double late() const { return lateCust + lateDepot; }
};

inline RouteStats eval_route(const Instance& I, int day, const std::vector<int>& seq) {
    RouteStats s;
    if (seq.empty()) { s.F = 0; return s; }
    double time = I.e[0], cumW = 0;
    int prev = 0;
    for (int u : seq) {
        double arr = time + I.dist(prev, u);
        double S = std::max(arr, I.e[u]);
        cumW += S - arr;
        s.lateCust += std::max(0.0, S - I.l[u]);
        s.F = std::min(s.F, cumW + std::max(0.0, I.l[u] - S));
        s.dist += I.dist(prev, u);
        s.load += I.dem[u];
        s.start.push_back(S);
        time = S + I.svc[u];
        prev = u;
    }
    s.dist += I.dist(prev, 0);
    s.R = time + I.dist(prev, 0);
    s.lateDepot = std::max(0.0, s.R - I.l[0]);
    s.F = std::min(s.F, cumW + std::max(0.0, I.l[0] - s.R));
    s.W = cumW;
    double delta = std::max(0.0, std::min(s.W, s.F));
    s.depart = I.e[0] + delta;
    s.duration = s.R - s.depart;
    s.durExcess = std::max(0.0, s.duration - I.D[day]);
    return s;
}

struct Eval {
    double cost = 0, VQ = 0, VT = 0, VD = 0;
    int VK = 0, VP = 0;
    bool invariantsOk = true;
    std::string invariantError;
    int routesUsed = 0, visits = 0, missingVisits = 0, excessVisits = 0, illegalPatternCustomers = 0;
    bool feasible() const { return invariantsOk && VQ <= EPS && VT <= EPS && VD <= EPS && VK == 0 && VP == 0; }
    double phi(const Penalty& p) const { return cost + p.P * VP + p.Q * VQ + p.T * VT + p.D * VD + p.K * VK; }
    std::string json() const {
        return JObj().num("cost", cost, 12).i("VP", VP).num("VQ", VQ).num("VT", VT).num("VD", VD).i("VK", VK)
            .b("feasible", feasible()).b("invariants_ok", invariantsOk).i("routes_used", routesUsed).i("visits", visits)
            .i("missing_visits", missingVisits).i("excess_visits", excessVisits).i("illegal_pattern_customers", illegalPatternCustomers).done();
    }
};

inline std::vector<uint32_t> visit_masks(const Instance& I, const Sol& s) {
    std::vector<uint32_t> mask(I.n + 1, 0);
    for (int d = 0; d < s.days(); ++d)
        for (auto& rt : s.r[d])
            for (int u : rt) if (u >= 1 && u <= I.n) mask[u] |= 1u << d;
    return mask;
}

// Complete recomputation (used for validation inside the solver and for incremental-evaluation checks).
inline Eval evaluate(const Instance& I, const Sol& s) {
    Eval ev;
    if (s.days() != I.t) { ev.invariantsOk = false; ev.invariantError = "wrong number of days"; return ev; }
    std::vector<int> seen((size_t)(I.n + 1) * I.t, 0);
    for (int d = 0; d < I.t; ++d) {
        int used = 0;
        for (auto& rt : s.r[d]) {
            if (rt.empty()) continue;
            ++used;
            for (int u : rt) {
                if (u < 1 || u > I.n) { ev.invariantsOk = false; ev.invariantError = "invalid customer id"; return ev; }
                if (seen[(size_t)u * I.t + d]++) { ev.invariantsOk = false; ev.invariantError = "same-day duplicate of customer " + std::to_string(u); }
            }
            RouteStats st = eval_route(I, d, rt);
            ev.cost += st.dist;
            ev.VQ += std::max(0.0, st.load - I.Q[d]);
            ev.VT += st.late();
            ev.VD += st.durExcess;
            ev.visits += (int)rt.size();
        }
        ev.routesUsed += used;
        ev.VK += std::max(0, used - I.m);
    }
    auto mask = visit_masks(I, s);
    for (int i = 1; i <= I.n; ++i) {
        int pd = I.pattern_dist(i, mask[i]);
        ev.VP += pd;
        int f = __builtin_popcount(mask[i]);
        if (f < I.freq[i]) ev.missingVisits += I.freq[i] - f;
        if (f > I.freq[i]) ev.excessVisits += f - I.freq[i];
        if (pd > 0) ev.illegalPatternCustomers++;
    }
    return ev;
}

// ---------------------------------------------------------------- signatures and solution distance
struct Sig {
    std::vector<uint32_t> mask;    // visit-day mask per customer
    std::vector<uint64_t> pairs;   // sorted (day, i<j) co-route customer pairs
    std::vector<uint64_t> arcs;    // sorted (day, i, j) directed arcs incl. depot (0)
};
inline uint64_t key3(int d, int i, int j) { return ((uint64_t)d << 42) | ((uint64_t)i << 21) | (uint64_t)j; }

inline Sig make_sig(const Instance& I, const Sol& s) {
    Sig g;
    g.mask = visit_masks(I, s);
    for (int d = 0; d < s.days(); ++d)
        for (auto& rt : s.r[d]) {
            if (rt.empty()) continue;
            int prev = 0;
            for (size_t a = 0; a < rt.size(); ++a) {
                g.arcs.push_back(key3(d, prev, rt[a]));
                prev = rt[a];
                for (size_t b = a + 1; b < rt.size(); ++b)
                    g.pairs.push_back(key3(d, std::min(rt[a], rt[b]), std::max(rt[a], rt[b])));
            }
            g.arcs.push_back(key3(d, prev, 0));
        }
    std::sort(g.pairs.begin(), g.pairs.end());
    std::sort(g.arcs.begin(), g.arcs.end());
    return g;
}

// Jaccard distance 1 - |A∩B|/|A∪B| for sorted vectors; both empty -> 0 (identical empty structures).
inline double jaccard_dist(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    if (a.empty() && b.empty()) return 0.0;
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++inter; ++i; ++j; }
        else if (a[i] < b[j]) ++i; else ++j;
    }
    double uni = (double)(a.size() + b.size() - inter);
    return 1.0 - inter / uni;
}

struct DistParts {
    double pattern = 0, group = 0, arc = 0, total = 0;
    bool patternNA = false;  // no customer with more than one allowed pattern
    std::string json() const {
        return JObj().raw("pattern", patternNA ? "null" : jnum(pattern, 6)).num("group", group, 6).num("arc", arc, 6).num("total", total, 6).done();
    }
};
struct DistWeights { double wp = 1.0 / 3, wg = 1.0 / 3, wa = 1.0 / 3; };

// Pattern disagreement: fraction of flexible customers (|P_i| > 1) whose actual visit-day set differs.
// If no flexible customer exists the component is undefined (patternNA) and its weight is redistributed.
inline DistParts sol_distance(const Instance& I, const Sig& a, const Sig& b, const DistWeights& w) {
    DistParts o;
    int flex = 0, diff = 0;
    for (int i = 1; i <= I.n; ++i)
        if (I.patterns[i].size() > 1) { ++flex; if (a.mask[i] != b.mask[i]) ++diff; }
    o.patternNA = (flex == 0);
    o.pattern = flex ? (double)diff / flex : 0.0;
    o.group = jaccard_dist(a.pairs, b.pairs);
    o.arc = jaccard_dist(a.arcs, b.arcs);
    double wp = o.patternNA ? 0 : w.wp, tot = wp + w.wg + w.wa;
    o.total = tot > 0 ? (wp * o.pattern + w.wg * o.group + w.wa * o.arc) / tot : 0;
    return o;
}

// ---------------------------------------------------------------- JSON solution file (independently validatable)
inline std::string solution_json(const Instance& I, const Sol& s, const std::string& extraFields = "") {
    Eval ev = evaluate(I, s);
    std::string days = "[";
    for (int d = 0; d < s.days(); ++d) {
        if (d) days += ",";
        std::string routes = "[";
        bool first = true;
        for (auto& rt : s.r[d]) {
            if (rt.empty()) continue;
            RouteStats st = eval_route(I, d, rt);
            // service starts after delaying the departure by (depart - e0)
            std::vector<double> starts;
            double time = st.depart; int prev = 0;
            for (int u : rt) { double S = std::max(time + I.dist(prev, u), I.e[u]); starts.push_back(S); time = S + I.svc[u]; prev = u; }
            std::vector<double> cust(rt.begin(), rt.end());
            routes += (first ? "" : ",") + JObj().raw("customers", jarr_num(cust)).num("distance", st.dist, 12).num("load", st.load)
                                              .num("departure", st.depart, 12).num("return", time + I.dist(prev, 0), 12)
                                              .num("duration", st.duration, 12).raw("service_start", jarr_num(starts, 12)).done();
            first = false;
        }
        days += JObj().i("day", d + 1).raw("routes", routes + "]").done();
    }
    days += "]";
    auto mask = visit_masks(I, s);
    std::string pats = "[";
    for (int i = 1; i <= I.n; ++i) {
        long long code = 0;  // re-encode with the file convention (day 1 = left-most bit)
        for (int d = 0; d < I.t; ++d) if (mask[i] >> d & 1) code |= 1LL << (I.t - 1 - d);
        pats += (i > 1 ? "," : "") + jint(code);
    }
    pats += "]";
    JObj o;
    o.str("schema_version", "pvrptw-solution/1").str("instance", I.name).str("instance_sha256", I.sha256)
        .str("day_numbering", "1-based, day 1 = left-most bit of pattern code").str("distance_convention", "euclidean_double")
        .num("objective_distance", ev.cost, 12).raw("solver_evaluation", ev.json()).raw("pattern_codes", pats).raw("days", days);
    std::string out = o.done();
    if (!extraFields.empty()) out = out.substr(0, out.size() - 1) + "," + extraFields + "}";
    return out;
}

}  // namespace pv
