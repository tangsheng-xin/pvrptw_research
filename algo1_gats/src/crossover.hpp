// crossover.hpp - route-block crossovers (day crossover, neighbourhood crossover) and bounded
// penalty-guided reconciliation. Inherited material = complete daily plans, complete routes, or contiguous
// route segments of the parents; same-day duplicates are resolved immediately, cross-day periodic conflicts
// remain and are reconciled afterwards (feasibility is NOT required before tabu search).
#pragma once
#include "search.hpp"

namespace pv {

struct XoParams {
    double pDay = 0.5, regionMin = 0.2, regionMax = 0.5, dayBias = 2.0, wholeRouteFrac = 0.7, arcBreak = 0.1, opsFactor = 4;
    int extraRoutes = 1;
    static XoParams from(const Config& c) {
        XoParams p;
        p.pDay = c.d("xo.p_day"); p.regionMin = c.d("xo.region_min_frac"); p.regionMax = c.d("xo.region_max_frac");
        p.dayBias = c.d("xo.day_bias"); p.wholeRouteFrac = c.d("xo.whole_route_frac"); p.arcBreak = c.d("xo.arc_break_penalty");
        p.opsFactor = c.d("xo.reconcile_ops_factor"); p.extraRoutes = (int)c.i("ts.extra_routes");
        return p;
    }
};

struct XoInfo {
    std::string type = "none";
    int blocksP1 = 0, blocksP2 = 0, custP1 = 0, custP2 = 0, splitP2Routes = 0, center = -1, regionSize = 0;
    std::vector<int> daysFromP1;
    double meanSavingsP2 = 0;
    int recAdd = 0, recDel = 0, recReloc = 0, recMerge = 0, vpBefore = 0, vpAfter = 0, vkBefore = 0, vkAfter = 0;
    std::vector<uint64_t> inheritedArcs;  // sorted key3(d,i,j) customer-customer arcs internal to inherited blocks
    std::string json() const {
        std::vector<double> dd(daysFromP1.begin(), daysFromP1.end());
        return JObj().str("type", type).i("blocks_p1", blocksP1).i("blocks_p2", blocksP2).i("customers_p1", custP1).i("customers_p2", custP2)
            .i("split_p2_routes", splitP2Routes).i("center", center).i("region_size", regionSize).raw("days_from_p1", jarr_num(dd))
            .num("mean_norm_savings_p2", meanSavingsP2, 6).i("inherited_arcs", (long long)inheritedArcs.size())
            .i("reconcile_add", recAdd).i("reconcile_delete", recDel).i("reconcile_relocate", recReloc).i("reconcile_merge", recMerge)
            .i("vp_before", vpBefore).i("vp_after", vpAfter).i("vk_before", vkBefore).i("vk_after", vkAfter).done();
    }
};

inline void collect_internal_arcs(int d, const std::vector<int>& blk, std::vector<uint64_t>& out) {
    for (size_t a = 0; a + 1 < blk.size(); ++a) out.push_back(key3(d, blk[a], blk[a + 1]));
}

// normalised savings of a contiguous block: (sum 2 c_0i - (c_0,b1 + internal + c_bk,0)) / |b|
inline double block_savings(const Instance& I, const std::vector<int>& b) {
    if (b.empty()) return 0;
    double rt = 0, path = I.dist(0, b.front()) + I.dist(b.back(), 0);
    for (size_t k = 0; k < b.size(); ++k) { rt += 2 * I.dist(0, b[k]); if (k + 1 < b.size()) path += I.dist(b[k], b[k + 1]); }
    return (rt - path) / b.size();
}

inline Sol day_crossover(const Instance& I, const Sol& P1, const Sol& P2, Rng& rng, const XoParams& xp, XoInfo& info) {
    info.type = "day";
    int t = I.t;
    std::vector<double> q1(t), q2(t);
    double mq = 0;
    for (int d = 0; d < t; ++d) {
        auto qual = [&](const Sol& P) { double c = 0; int v = 0; for (auto& rt : P.r[d]) { c += eval_route(I, d, rt).dist; v += (int)rt.size(); } return v ? c / v : 0.0; };
        q1[d] = qual(P1); q2[d] = qual(P2); mq += q1[d] + q2[d];
    }
    mq = std::max(1e-9, mq / (2 * t));
    int k = t <= 1 ? 1 : rng.range(1, t - 1);
    std::vector<double> w(t);
    for (int d = 0; d < t; ++d) w[d] = std::exp(xp.dayBias * (q2[d] - q1[d]) / mq);
    std::vector<char> fromP1(t, 0);
    for (int a = 0; a < k; ++a) {
        double tot = 0; for (int d = 0; d < t; ++d) if (!fromP1[d]) tot += w[d];
        double x = rng.uni() * tot; int pick = -1;
        for (int d = 0; d < t; ++d) if (!fromP1[d]) { pick = d; x -= w[d]; if (x <= 0) break; }
        fromP1[pick] = 1;
    }
    Sol child(t);
    for (int d = 0; d < t; ++d) {
        const Sol& P = fromP1[d] ? P1 : P2;
        for (auto& rt : P.r[d]) {
            if (rt.empty()) continue;
            child.r[d].push_back(rt);
            collect_internal_arcs(d, rt, info.inheritedArcs);
            if (fromP1[d]) { info.blocksP1++; info.custP1 += (int)rt.size(); } else { info.blocksP2++; info.custP2 += (int)rt.size(); }
        }
        if (fromP1[d]) info.daysFromP1.push_back(d + 1);
    }
    std::sort(info.inheritedArcs.begin(), info.inheritedArcs.end());
    return child;
}

inline Sol neighbourhood_crossover(const Instance& I, const Sol& P1, const Sol& P2, Rng& rng, const XoParams& xp, const Penalty& pen, XoInfo& info) {
    info.type = "neighbourhood";
    int t = I.t, n = I.n;
    int c = rng.range(1, n);
    int k = std::max(2, (int)std::lround((xp.regionMin + (xp.regionMax - xp.regionMin) * rng.uni()) * n));
    std::vector<int> byDist(n); std::iota(byDist.begin(), byDist.end(), 1);
    std::sort(byDist.begin(), byDist.end(), [&](int a, int b) { return I.dist(c, a) < I.dist(c, b); });
    std::vector<char> inR(n + 1, 0);
    for (int a = 0; a < std::min(k, n); ++a) inR[byDist[a]] = 1;
    info.center = c; info.regionSize = std::min(k, n);
    Sol child(t);
    double savSum = 0; int savCnt = 0;
    for (int d = 0; d < t; ++d) {
        std::vector<char> present(n + 1, 0);
        std::vector<RouteData> routes;
        // P1 blocks: whole route or the contiguous segment spanning the region members of the route
        for (auto& rt : P1.r[d]) {
            int i0 = -1, i1 = -1;
            for (int p = 0; p < (int)rt.size(); ++p) if (inR[rt[p]]) { if (i0 < 0) i0 = p; i1 = p; }
            if (i0 < 0) continue;
            std::vector<int> blk;
            if (i1 - i0 + 1 >= xp.wholeRouteFrac * rt.size()) blk = rt; else blk.assign(rt.begin() + i0, rt.begin() + i1 + 1);
            for (int u : blk) present[u] = 1;
            collect_internal_arcs(d, blk, info.inheritedArcs);
            info.blocksP1++; info.custP1 += (int)blk.size();
            RouteData rd; rd.seq = blk; rd.build(I, d); routes.push_back(std::move(rd));
        }
        // P2 blocks: maximal runs of P2 routes not containing already-present customers (no fake contiguity)
        std::vector<std::vector<int>> blocks;
        for (auto& rt : P2.r[d]) {
            std::vector<int> cur; int runs = 0;
            for (int u : rt) {
                if (present[u]) { if (!cur.empty()) { blocks.push_back(cur); ++runs; cur.clear(); } }
                else cur.push_back(u);
            }
            if (!cur.empty()) { blocks.push_back(cur); ++runs; }
            if (runs > 1 || (runs == 1 && blocks.back().size() != rt.size())) info.splitP2Routes++;
        }
        std::vector<std::pair<double, int>> rank;
        for (size_t b = 0; b < blocks.size(); ++b) { double s = block_savings(I, blocks[b]); rank.push_back({-s, (int)b}); savSum += s; ++savCnt; }
        std::sort(rank.begin(), rank.end());
        std::unordered_set<uint64_t> inh(info.inheritedArcs.begin(), info.inheritedArcs.end());
        for (auto& [negs, b] : rank) {
            const auto& blk = blocks[b];
            // marginal penalized effect of each placement: new route, or segment insertion between two nodes
            int nonEmpty = (int)routes.size();
            RouteData nr; nr.seq = blk; nr.build(I, d);
            double best = nr.dist + pen.Q * std::max(0.0, nr.load - I.Q[d]) + pen.T * nr.late + pen.D * nr.durEx + (nonEmpty >= I.m ? pen.K : 0.0);
            int br = -1, bq = -1;
            for (int r = 0; r < (int)routes.size(); ++r) {
                const RouteData& rd = routes[r];
                double base = rd.dist + pen.Q * std::max(0.0, rd.load - I.Q[d]) + pen.T * rd.late + pen.D * rd.durEx;
                for (int q = -1; q < (int)rd.seq.size(); ++q) {
                    RouteVal v = eval_concat(I, d, &rd, q, blk.data(), (int)blk.size(), &rd, q + 1);
                    double val = v.dist + pen.Q * std::max(0.0, v.load - I.Q[d]) + pen.T * v.late + pen.D * v.durEx - base;
                    int prev = q >= 0 ? rd.seq[q] : 0, next = q + 1 < (int)rd.seq.size() ? rd.seq[q + 1] : 0;
                    if (prev && next && inh.count(key3(d, prev, next))) val += xp.arcBreak * I.avgArc;
                    if (val < best) { best = val; br = r; bq = q; }
                }
            }
            if (br < 0) routes.push_back(std::move(nr));
            else { auto& s = routes[br].seq; s.insert(s.begin() + (bq + 1), blk.begin(), blk.end()); routes[br].build(I, d); }
            for (int u : blk) present[u] = 1;
            collect_internal_arcs(d, blk, info.inheritedArcs);
            for (size_t a = 0; a + 1 < blk.size(); ++a) inh.insert(key3(d, blk[a], blk[a + 1]));
            info.blocksP2++; info.custP2 += (int)blk.size();
        }
        for (auto& rd : routes) child.r[d].push_back(rd.seq);
    }
    info.meanSavingsP2 = savCnt ? savSum / savCnt : 0;
    std::sort(info.inheritedArcs.begin(), info.inheritedArcs.end());
    info.inheritedArcs.erase(std::unique(info.inheritedArcs.begin(), info.inheritedArcs.end()), info.inheritedArcs.end());
    return child;
}

// Bounded penalty-guided reconciliation of periodic conflicts + route reconnection for fleet excess.
inline void reconcile(SearchState& S, Rng& rng, const XoParams& xp, XoInfo& info, long long* evals) {
    const Instance& I = *S.I;
    S.recompute_totals();
    info.vpBefore = S.tP; info.vkBefore = S.tK;
    std::unordered_set<uint64_t> inh(info.inheritedArcs.begin(), info.inheritedArcs.end());
    int maxOps = (int)std::ceil(xp.opsFactor * I.n), ops = 0;
    std::vector<int> order;
    for (int u = 1; u <= I.n; ++u) if (S.vp[u] > 0) order.push_back(u);
    rng.shuffle(order);
    for (int u : order) {
        if (ops >= maxOps) break;
        uint32_t m0 = S.mask[u];
        int bestH = 1 << 30; std::vector<uint32_t> cand;
        for (uint32_t p : I.patterns[u]) { int h = __builtin_popcount(p ^ m0); if (h < bestH) { bestH = h; cand.clear(); } if (h == bestH) cand.push_back(p); }
        uint32_t target = cand[0];
        if (cand.size() > 1) {  // tie-break by estimated insertion/removal cost
            double bv = INF;
            for (uint32_t p : cand) {
                double v = 0;
                for (int d = 0; d < I.t; ++d) {
                    if ((m0 >> d & 1) && !(p >> d & 1)) { RouteVal rv = S.removal_val(u, d); const RouteData& rd = S.R[d][S.RIc(u, d)];
                        v += S.rphi(rv, d) - S.rphi(RouteVal{rd.dist, rd.load, rd.late, rd.durEx, false}, d); }
                    if (!(m0 >> d & 1) && (p >> d & 1)) v += S.best_insertion(u, d, true, evals).dphi;
                }
                if (v < bv) { bv = v; target = p; }
            }
        }
        int nDel = 0, nAdd = 0;
        for (int d = 0; d < I.t; ++d) if ((m0 >> d & 1) && !(target >> d & 1)) { S.remove_visit(u, d); ++nDel; ++ops; }
        for (int d = 0; d < I.t; ++d)
            if (!(m0 >> d & 1) && (target >> d & 1)) {
                std::function<double(int, int, int)> ex = [&, d](int r, int q, int) -> double {
                    const auto& seq = S.R[d][r].seq;
                    int prev = q >= 0 ? seq[q] : 0, next = q + 1 < (int)seq.size() ? seq[q + 1] : 0;
                    return (prev && next && inh.count(key3(d, prev, next))) ? xp.arcBreak * I.avgArc : 0.0;
                };
                auto ins = S.best_insertion(u, d, false, evals, &ex);
                if (ins.r >= 0) { S.insert_at(u, d, ins.r, ins.q); ++nAdd; ++ops; }
            }
        int rel = std::min(nDel, nAdd);
        info.recReloc += rel; info.recDel += nDel - rel; info.recAdd += nAdd - rel;
    }
    // route reconnection: merge routes on days with fleet excess (best order of concatenation)
    for (int d = 0; d < I.t; ++d) {
        int guard = 0;
        while (S.nonEmpty[d] > I.m && guard++ < 4 * S.slots) {
            double best = INF; int ba = -1, bb = -1;
            for (int a = 0; a < S.slots; ++a) {
                if (S.R[d][a].seq.empty()) continue;
                for (int b = 0; b < S.slots; ++b) {
                    if (b == a || S.R[d][b].seq.empty()) continue;
                    const RouteData& A = S.R[d][a]; const RouteData& B = S.R[d][b];
                    RouteVal v = eval_concat(I, d, &A, (int)A.seq.size() - 1, nullptr, 0, &B, 0);
                    if (evals) ++*evals;
                    double val = S.rphi(v, d) - S.rphi(RouteVal{A.dist, A.load, A.late, A.durEx, false}, d) - S.rphi(RouteVal{B.dist, B.load, B.late, B.durEx, false}, d);
                    if (val < best) { best = val; ba = a; bb = b; }
                }
            }
            if (ba < 0) break;
            std::vector<int> s = S.R[d][ba].seq; s.insert(s.end(), S.R[d][bb].seq.begin(), S.R[d][bb].seq.end());
            S.set_route(d, bb, {}); S.set_route(d, ba, std::move(s));
            info.recMerge++;
        }
    }
    S.recompute_totals();
    info.vpAfter = S.tP; info.vkAfter = S.tK;
}

inline double arc_retention(const std::vector<uint64_t>& inherited, const Sig& finalSig) {
    if (inherited.empty()) return std::numeric_limits<double>::quiet_NaN();
    size_t i = 0, j = 0, hit = 0;
    const auto& b = finalSig.arcs;
    while (i < inherited.size() && j < b.size()) {
        if (inherited[i] == b[j]) { ++hit; ++i; ++j; } else if (inherited[i] < b[j]) ++i; else ++j;
    }
    return (double)hit / inherited.size();
}

}  // namespace pv
