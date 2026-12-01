// construct.hpp - diversified construction policies, reproducible seed bank, quality filter and
// farthest-first selection of separated seeds.
#pragma once
#include "search.hpp"

namespace pv {

enum PatternPolicy { PP_RANDOM = 0, PP_BALANCED, PP_COMPAT, PP_NOVELTY, PP_COUNT };
enum RoutePolicy { RP_SWEEP = 0, RP_TWINSERT, RP_REGRET, RP_CLUSTER, RP_COUNT };
static const char* PP_NAMES[PP_COUNT] = {"random", "balanced", "compatibility", "novelty"};
static const char* RP_NAMES[RP_COUNT] = {"sweep", "tw_insertion", "regret2", "cluster"};

// Frequencies of arcs / co-route pairs / patterns among previously constructed bank candidates.
struct BankStats {
    int n = 0, count = 0;
    std::vector<int> arc, pair;                 // (n+1)^2, day-agnostic
    std::vector<std::vector<int>> patCount;     // [u][pattern index]
    void init(const Instance& I) {
        n = I.n; count = 0;
        arc.assign((size_t)(n + 1) * (n + 1), 0); pair.assign((size_t)(n + 1) * (n + 1), 0);
        patCount.assign(n + 1, {});
        for (int u = 1; u <= n; ++u) patCount[u].assign(I.patterns[u].size(), 0);
    }
    void add(const Instance& I, const Sol& s) {
        ++count;
        auto mask = visit_masks(I, s);
        for (int u = 1; u <= n; ++u)
            for (size_t k = 0; k < I.patterns[u].size(); ++k) if (I.patterns[u][k] == mask[u]) patCount[u][k]++;
        for (auto& day : s.r)
            for (auto& rt : day) {
                int prev = 0;
                for (size_t a = 0; a < rt.size(); ++a) {
                    arc[(size_t)prev * (n + 1) + rt[a]]++; prev = rt[a];
                    for (size_t b = a + 1; b < rt.size(); ++b) { pair[(size_t)rt[a] * (n + 1) + rt[b]]++; pair[(size_t)rt[b] * (n + 1) + rt[a]]++; }
                }
                if (!rt.empty()) arc[(size_t)prev * (n + 1)]++;
            }
    }
    int A(int i, int j) const { return arc[(size_t)i * (n + 1) + j]; }
    int Pr(int i, int j) const { return pair[(size_t)i * (n + 1) + j]; }
};

struct Constructor {
    const Instance& I;
    Rng& rng;
    const BankStats& st;
    double arcPen, groupPen;
    long long evals = 0;
    Constructor(const Instance& inst, Rng& r, const BankStats& s, double ap, double gp) : I(inst), rng(r), st(s), arcPen(ap), groupPen(gp) {}

    // ---------------------------------------------------- visiting-pattern assignment
    std::vector<uint32_t> assign_patterns(PatternPolicy pp) {
        std::vector<uint32_t> pat(I.n + 1, 0);
        std::vector<double> load(I.t, 0.0);
        std::vector<std::vector<char>> onDay(I.t, std::vector<char>(I.n + 1, 0));
        std::vector<int> order(I.n); std::iota(order.begin(), order.end(), 1); rng.shuffle(order);
        if (pp == PP_BALANCED) std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return I.dem[a] * I.freq[a] > I.dem[b] * I.freq[b]; });
        double capDay = I.m * I.Q[0];
        for (int u : order) {
            const auto& P = I.patterns[u];
            int bestK = 0; double bestS = INF;
            for (size_t k = 0; k < P.size(); ++k) {
                double bal = 0;
                for (int d = 0; d < I.t; ++d) if (P[k] >> d & 1) bal += (load[d] + I.dem[u]) / capDay;
                double s;
                switch (pp) {
                    case PP_RANDOM: s = rng.uni(); break;
                    case PP_BALANCED: s = bal + 0.05 * rng.uni(); break;
                    case PP_COMPAT: {
                        double coh = 0;
                        for (int v : I.neigh[u]) for (int d = 0; d < I.t; ++d) if ((P[k] >> d & 1) && onDay[d][v]) coh += 1.0;
                        s = -coh + 0.5 * bal + 0.3 * rng.uni();
                        break;
                    }
                    default: {  // novelty: least used pattern in the bank so far, then balance
                        double fr = st.count ? (double)st.patCount[u][k] / st.count : 0.0;
                        s = 2.0 * fr + 0.3 * bal + 0.2 * rng.uni();
                    }
                }
                if (s < bestS) { bestS = s; bestK = (int)k; }
            }
            pat[u] = P[bestK];
            for (int d = 0; d < I.t; ++d) if (pat[u] >> d & 1) { load[d] += I.dem[u]; onDay[d][u] = 1; }
        }
        return pat;
    }

    // construction-time diversification penalty for inserting u after position q of route r
    double div_pen(const SearchState& S, int d, int r, int q, int u) const {
        if (st.count == 0 || (arcPen <= 0 && groupPen <= 0)) return 0.0;
        const auto& seq = S.R[d][r].seq;
        int prev = q >= 0 ? seq[q] : 0, next = q + 1 < (int)seq.size() ? seq[q + 1] : 0;
        double p = arcPen * I.avgDepotDist * (st.A(prev, u) + st.A(u, next)) / (double)st.count;
        if (groupPen > 0 && !seq.empty()) {
            double g = 0; for (int w : seq) g += st.Pr(u, w);
            p += groupPen * I.avgDepotDist * g / ((double)st.count * seq.size());
        }
        return p;
    }

    // ---------------------------------------------------- daily route construction
    void route_day(SearchState& S, int d, std::vector<int> cust, RoutePolicy rp) {
        std::function<double(int, int, int)> extra = [&](int r, int q, int u) { return div_pen(S, d, r, q, u); };
        auto cheapest = [&](int u) { auto ins = S.best_insertion(u, d, false, &evals, &extra); if (ins.r >= 0) S.insert_at(u, d, ins.r, ins.q); };
        if (cust.empty()) return;
        if (rp == RP_SWEEP) {
            double th0 = rng.uni() * 2 * M_PI;
            auto ang = [&](int u) { double a = std::atan2(I.y[u] - I.y[0], I.x[u] - I.x[0]) - th0; while (a < 0) a += 2 * M_PI; return a; };
            std::sort(cust.begin(), cust.end(), [&](int a, int b) { return ang(a) < ang(b); });
            int cur = S.first_empty_slot(d);
            for (int u : cust) {
                // best position in the current route
                RouteData& rd = S.R[d][cur];
                int bq = -1; double bv = INF; RouteVal bvv;
                for (int q = -1; q < (int)rd.seq.size(); ++q) {
                    RouteVal v = S.insertion_val(u, d, cur, q); ++evals;
                    double val = S.rphi(v, d) + extra(cur, q, u);
                    if (val < bv) { bv = val; bq = q; bvv = v; }
                }
                bool infeas = bvv.load > I.Q[d] + EPS || bvv.late > EPS || bvv.durEx > EPS;
                if (infeas && S.nonEmpty[d] < I.m) {
                    int er = S.first_empty_slot(d);
                    if (er >= 0 && er != cur) { cur = er; S.insert_at(u, d, cur, -1); continue; }
                }
                if (infeas) { cheapest(u); continue; }
                S.insert_at(u, d, cur, bq);
            }
        } else if (rp == RP_TWINSERT) {
            std::vector<std::pair<double, int>> key;
            for (int u : cust) key.push_back({I.e[u] + 0.25 * (I.l[u] - I.e[u]) * rng.uni(), u});
            std::sort(key.begin(), key.end());
            for (auto& kv : key) cheapest(kv.second);
        } else if (rp == RP_REGRET) {
            regret_insert(S, d, cust, extra);
        } else {  // RP_CLUSTER: k-means on coordinates, then per-cluster insertion
            int k = std::min<int>(I.m, (int)cust.size());
            std::vector<double> cx(k), cy(k);
            std::vector<int> pick = cust; rng.shuffle(pick);
            for (int a = 0; a < k; ++a) { cx[a] = I.x[pick[a]]; cy[a] = I.y[pick[a]]; }
            std::vector<int> asg(cust.size(), 0);
            for (int it = 0; it < 8; ++it) {
                for (size_t a = 0; a < cust.size(); ++a) {
                    int u = cust[a], bc = 0; double bd = INF;
                    for (int c = 0; c < k; ++c) { double dd = (I.x[u] - cx[c]) * (I.x[u] - cx[c]) + (I.y[u] - cy[c]) * (I.y[u] - cy[c]); if (dd < bd) { bd = dd; bc = c; } }
                    asg[a] = bc;
                }
                std::vector<double> sx(k, 0), sy(k, 0); std::vector<int> cn(k, 0);
                for (size_t a = 0; a < cust.size(); ++a) { sx[asg[a]] += I.x[cust[a]]; sy[asg[a]] += I.y[cust[a]]; cn[asg[a]]++; }
                for (int c = 0; c < k; ++c) if (cn[c]) { cx[c] = sx[c] / cn[c]; cy[c] = sy[c] / cn[c]; }
            }
            std::vector<int> left;
            for (int c = 0; c < k; ++c) {
                std::vector<std::pair<double, int>> mem;
                for (size_t a = 0; a < cust.size(); ++a) if (asg[a] == c) mem.push_back({I.e[cust[a]], cust[a]});
                if (mem.empty()) continue;
                std::sort(mem.begin(), mem.end());
                int r = S.first_empty_slot(d);
                if (r < 0 || S.nonEmpty[d] >= I.m) { for (auto& m : mem) left.push_back(m.second); continue; }
                for (auto& m : mem) {
                    int u = m.second; RouteData& rd = S.R[d][r];
                    int bq = -1; double bv = INF; RouteVal bvv;
                    for (int q = -1; q < (int)rd.seq.size(); ++q) {
                        RouteVal v = S.insertion_val(u, d, r, q); ++evals;
                        double val = S.rphi(v, d) + extra(r, q, u);
                        if (val < bv) { bv = val; bq = q; bvv = v; }
                    }
                    if (bvv.load > I.Q[d] + EPS || bvv.late > EPS || bvv.durEx > EPS) { left.push_back(u); continue; }
                    S.insert_at(u, d, r, bq);
                }
            }
            rng.shuffle(left);
            for (int u : left) cheapest(u);
        }
    }

    void regret_insert(SearchState& S, int d, std::vector<int> cust, std::function<double(int, int, int)>& extra) {
        int nS = S.slots, nc = (int)cust.size();
        // cost[c][r]: best insertion value into route r (non-empty) ; emptyCost[c]: opening a new route
        std::vector<std::vector<double>> cost(nc, std::vector<double>(nS, INF));
        std::vector<std::vector<int>> bestQ(nc, std::vector<int>(nS, -1));
        std::vector<double> emptyCost(nc);
        auto routeCost = [&](int c, int r) {
            int u = cust[c]; const RouteData& rd = S.R[d][r];
            double base = S.rphi(RouteVal{rd.dist, rd.load, rd.late, rd.durEx, rd.seq.empty()}, d);
            double bv = INF; int bq = -1;
            for (int q = -1; q < (int)rd.seq.size(); ++q) {
                RouteVal v = S.insertion_val(u, d, r, q); ++evals;
                double val = S.rphi(v, d) - base + extra(r, q, u);
                if (val < bv) { bv = val; bq = q; }
            }
            cost[c][r] = bv; bestQ[c][r] = bq;
        };
        Penalty pen = S.pen;
        for (int c = 0; c < nc; ++c) {
            int u = cust[c];
            RouteData tmp; tmp.seq = {u}; tmp.build(I, d);
            emptyCost[c] = tmp.dist + pen.Q * std::max(0.0, tmp.load - I.Q[d]) + pen.T * tmp.late + pen.D * tmp.durEx;
        }
        std::vector<char> done(nc, 0);
        for (int c = 0; c < nc; ++c) for (int r = 0; r < nS; ++r) if (!S.R[d][r].seq.empty()) routeCost(c, r);
        for (int step = 0; step < nc; ++step) {
            int bc = -1, br = -1; double bReg = -INF, bBest = INF;
            for (int c = 0; c < nc; ++c) {
                if (done[c]) continue;
                double b1 = INF, b2 = INF; int r1 = -1;
                for (int r = 0; r < nS; ++r) {
                    if (S.R[d][r].seq.empty()) continue;
                    double v = cost[c][r];
                    if (v < b1) { b2 = b1; b1 = v; r1 = r; } else if (v < b2) b2 = v;
                }
                double ev = emptyCost[c] + (S.nonEmpty[d] >= I.m ? pen.K : 0.0);
                if (S.first_empty_slot(d) >= 0) { if (ev < b1) { b2 = b1; b1 = ev; r1 = -2; } else if (ev < b2) b2 = ev; }
                double reg = (std::isfinite(b2) ? b2 : 1e6) - b1 + 1e-6 * rng.uni();
                if (reg > bReg || (reg == bReg && b1 < bBest)) { bReg = reg; bc = c; br = r1; bBest = b1; }
            }
            if (bc < 0) break;
            int u = cust[bc]; done[bc] = 1;
            int r = br;
            if (r == -2 || r < 0) { r = S.first_empty_slot(d); if (r < 0) { auto ins = S.best_insertion(u, d, false, &evals); r = ins.r; S.insert_at(u, d, ins.r, ins.q); } else S.insert_at(u, d, r, -1); }
            else S.insert_at(u, d, r, bestQ[bc][r]);
            for (int c = 0; c < nc; ++c) if (!done[c]) routeCost(c, r);
        }
    }

    Sol build(PatternPolicy pp, RoutePolicy rp, const Penalty& pen, int extraRoutes) {
        auto pat = assign_patterns(pp);
        SearchState S;
        S.init(I, Sol(I.t), extraRoutes);
        S.pen = pen;
        std::vector<int> days(I.t); std::iota(days.begin(), days.end(), 0); rng.shuffle(days);
        for (int d : days) {
            std::vector<int> cust;
            for (int u = 1; u <= I.n; ++u) if (pat[u] >> d & 1) cust.push_back(u);
            route_day(S, d, cust, rp);
        }
        return S.to_sol();
    }
};

// ---------------------------------------------------------------- seed bank
struct Bank {
    std::string instanceSha;
    uint64_t seed = 0;
    double genTime = 0;            // seconds (single-threaded generation, includes light repair)
    std::vector<Sol> seeds;        // selected separated seeds (index 0 = best)
    std::vector<std::string> seedPolicy;
    std::string statsJson = "{}";

    std::string to_text() const {
        std::ostringstream o;
        o << "PVRPTW-BANK 1\nsha256 " << instanceSha << "\nseed " << seed << "\ngen_time " << std::setprecision(10) << genTime << "\ncount " << seeds.size() << "\n";
        for (size_t k = 0; k < seeds.size(); ++k) {
            o << "sol " << k << " " << seedPolicy[k] << "\n";
            for (int d = 0; d < seeds[k].days(); ++d)
                for (auto& rt : seeds[k].r[d]) { if (rt.empty()) continue; o << d; for (int u : rt) o << " " << u; o << "\n"; }
            o << "end\n";
        }
        return o.str();
    }
    static Bank from_text(const std::string& txt, int t) {
        Bank b; std::istringstream in(txt); std::string tag, line; size_t cnt = 0;
        in >> tag; if (tag != "PVRPTW-BANK") throw std::runtime_error("not a bank file");
        std::getline(in, line);
        in >> tag >> b.instanceSha >> tag >> b.seed >> tag >> b.genTime >> tag >> cnt;
        std::getline(in, line);
        for (size_t k = 0; k < cnt; ++k) {
            std::getline(in, line); std::istringstream h(line); std::string pol; size_t idx; h >> tag >> idx >> pol;
            Sol s(t);
            while (std::getline(in, line) && line != "end") {
                std::istringstream r(line); int d, u; r >> d; std::vector<int> rt; while (r >> u) rt.push_back(u);
                s.r[d].push_back(rt);
            }
            b.seeds.push_back(s); b.seedPolicy.push_back(pol);
        }
        return b;
    }
};

inline std::string pairwise_stats_json(const Instance& I, const std::vector<Sig>& sigs, const DistWeights& w) {
    if (sigs.size() < 2) return "null";
    double sp = 0, sg = 0, sa = 0, st = 0, mn = INF; int c = 0;
    for (size_t a = 0; a < sigs.size(); ++a)
        for (size_t b = a + 1; b < sigs.size(); ++b) {
            auto dp = sol_distance(I, sigs[a], sigs[b], w);
            sp += dp.pattern; sg += dp.group; sa += dp.arc; st += dp.total; mn = std::min(mn, dp.total); ++c;
        }
    return JObj().i("pairs", c).num("mean_pattern", sp / c, 6).num("mean_group", sg / c, 6).num("mean_arc", sa / c, 6)
        .num("mean_total", st / c, 6).num("min_total", mn, 6).done();
}

inline Bank build_bank(const Instance& I, const Config& C, uint64_t seed) {
    double t0 = mono_now();
    int B = (int)C.i("bank_size"), nSel = (int)C.i("n_seeds"), repairIters = (int)C.i("bank_repair_iters");
    TSParams tp = TSParams::from(C);
    DistWeights w{C.d("div.w_pattern"), C.d("div.w_group"), C.d("div.w_arc")};
    BankStats st; st.init(I);
    Penalty pen0 = Penalty::initial(I);
    struct Cand { Sol raw, sol; Eval ev; std::string pol; double score; };
    std::vector<Cand> cands;
    long long evals = 0;
    for (int k = 0; k < B; ++k) {
        Rng rng(mix_seed(seed, (uint64_t)k, 77));
        PatternPolicy pp = (PatternPolicy)(k % PP_COUNT);
        RoutePolicy rp = (RoutePolicy)((k / PP_COUNT) % RP_COUNT);
        Constructor con(I, rng, st, C.d("init.arc_penalty"), C.d("init.group_penalty"));
        Sol raw = con.build(pp, rp, pen0.scaled(5.0), tp.extraRoutes);
        evals += con.evals;
        st.add(I, raw);
        // light repair (identical short budget for every candidate)
        TabuSearch ts(I, tp, rng);
        ts.load(raw, pen0, pen0);
        ts.run(repairIters);
        evals += ts.stats.evals;
        Sol out = ts.hasBestFeas ? ts.bestFeas : ts.S.to_sol();
        out.normalize();
        Cand c{raw, out, evaluate(I, out), std::string(PP_NAMES[pp]) + "+" + RP_NAMES[rp], 0};
        c.score = c.ev.phi(pen0.scaled(10.0));
        cands.push_back(std::move(c));
    }
    // quality filter: keep the best fraction by reference-penalized score (feasible solutions first)
    std::vector<int> idx(cands.size()); std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        bool fa = cands[a].ev.feasible(), fb = cands[b].ev.feasible();
        if (fa != fb) return fa;
        return cands[a].score < cands[b].score;
    });
    int keep = std::max(nSel, (int)std::ceil(C.d("bank_quality_keep") * cands.size()));
    keep = std::min<int>(keep, (int)idx.size());
    idx.resize(keep);
    std::vector<Sig> sig; for (int a : idx) sig.push_back(make_sig(I, cands[a].sol));
    // farthest-first: start from the best, prefer feasible candidates while available
    std::vector<int> sel{0}; std::vector<double> minD(keep, INF); std::vector<char> used(keep, 0); used[0] = 1;
    while ((int)sel.size() < std::min(nSel, keep)) {
        int last = sel.back();
        for (int a = 0; a < keep; ++a) if (!used[a]) minD[a] = std::min(minD[a], sol_distance(I, sig[a], sig[last], w).total);
        int bi = -1; double bd = -1; bool bf = false;
        for (int a = 0; a < keep; ++a) {
            if (used[a]) continue;
            bool f = cands[idx[a]].ev.feasible();
            if ((f && !bf) || (f == bf && minD[a] > bd)) { bi = a; bd = minD[a]; bf = f; }
        }
        if (bi < 0) break;
        used[bi] = 1; sel.push_back(bi);
    }
    Bank bank; bank.instanceSha = I.sha256; bank.seed = seed;
    std::vector<Sig> selSig, selRawSig, allSig;
    int nFeasAll = 0, nFeasSel = 0;
    for (auto& c : cands) { allSig.push_back(make_sig(I, c.sol)); nFeasAll += c.ev.feasible(); }
    for (int a : sel) {
        bank.seeds.push_back(cands[idx[a]].sol); bank.seedPolicy.push_back(cands[idx[a]].pol);
        selSig.push_back(sig[a]); selRawSig.push_back(make_sig(I, cands[idx[a]].raw));
        nFeasSel += cands[idx[a]].ev.feasible();
    }
    bank.genTime = mono_now() - t0;
    std::vector<std::string> seedRows;
    for (int a : sel) {
        auto& c = cands[idx[a]];
        seedRows.push_back(JObj().str("policy", c.pol).num("cost", c.ev.cost, 10).b("feasible", c.ev.feasible()).raw("eval", c.ev.json()).done());
    }
    bank.statsJson = JObj().str("schema_version", "pvrptw-bank-stats/1").i("bank_size", B).i("kept_after_quality_filter", keep)
        .i("selected", (int)sel.size()).i("feasible_candidates", nFeasAll).i("feasible_selected", nFeasSel)
        .i("repair_iters", repairIters).i("evaluations", evals).num("generation_time_s", bank.genTime, 6)
        .raw("diversity_all_after_repair", pairwise_stats_json(I, allSig, w))
        .raw("diversity_selected_before_repair", pairwise_stats_json(I, selRawSig, w))
        .raw("diversity_selected_after_repair", pairwise_stats_json(I, selSig, w))
        .raw("seeds", jarr_raw(seedRows)).done();
    return bank;
}

}  // namespace pv
