// search.hpp - search state with incremental route evaluation, shared tabu-search engine, insertion helpers,
// adaptive penalties, and perturbation. Used identically by every method (A-E).
#pragma once
#include "config.hpp"
#include "solution.hpp"

namespace pv {

// ---------------------------------------------------------------- route data with prefix/suffix caches
struct RouteVal {
    double dist = 0, load = 0, late = 0, durEx = 0;
    bool empty = true;
};

struct RouteData {
    std::vector<int> seq;
    std::vector<double> S, cumW, prefLate, prefDist, prefLoad, prefF, sufF;  // sufF has size L+1 (index L = depot return)
    double dist = 0, load = 0, late = 0, W = 0, R = 0, durEx = 0, dur = 0;

    void build(const Instance& I, int day) {
        int L = (int)seq.size();
        S.resize(L); cumW.resize(L); prefLate.resize(L); prefDist.resize(L); prefLoad.resize(L); prefF.resize(L); sufF.resize(L + 1);
        if (L == 0) { dist = load = late = W = R = durEx = dur = 0; sufF[0] = 0; return; }
        double time = I.e[0], cw = 0, lt = 0, ds = 0, ld = 0, F = INF;
        int prev = 0;
        std::vector<double>& slack = sufF;  // temporarily store per-node slack in sufF
        for (int k = 0; k < L; ++k) {
            int u = seq[k];
            double arr = time + I.dist(prev, u), s = std::max(arr, I.e[u]);
            cw += s - arr;
            lt += std::max(0.0, s - I.l[u]);
            ds += I.dist(prev, u);
            ld += I.dem[u];
            double sl = cw + std::max(0.0, I.l[u] - s);
            F = std::min(F, sl);
            S[k] = s; cumW[k] = cw; prefLate[k] = lt; prefDist[k] = ds; prefLoad[k] = ld; prefF[k] = F; slack[k] = sl;
            time = s + I.svc[u]; prev = u;
        }
        R = time + I.dist(prev, 0);
        dist = ds + I.dist(prev, 0);
        load = ld;
        late = lt + std::max(0.0, R - I.l[0]);
        W = cw;
        slack[L] = cw + std::max(0.0, I.l[0] - R);
        for (int k = L - 1; k >= 0; --k) sufF[k] = std::min(slack[k], sufF[k + 1]);
        double delta = std::max(0.0, std::min(W, sufF[0]));
        dur = R - I.e[0] - delta;
        durEx = std::max(0.0, dur - I.D[day]);
    }
};

// Evaluate the route  A.seq[0..aLast] + mid[0..midLen) + B.seq[bFirst..]  using cached prefix data of A and
// suffix data of B (exact; suffix propagation stops as soon as the service start equals the cached one).
inline RouteVal eval_concat(const Instance& I, int day, const RouteData* A, int aLast, const int* mid, int midLen,
                            const RouteData* B, int bFirst) {
    RouteVal v;
    int bLen = B ? (int)B->seq.size() : 0;
    if (aLast < 0 && midLen == 0 && bFirst >= bLen) return v;  // empty route
    v.empty = false;
    double time, cw, F; int prev;
    if (aLast >= 0) {
        int u = A->seq[aLast];
        time = A->S[aLast] + I.svc[u]; v.dist = A->prefDist[aLast]; v.load = A->prefLoad[aLast]; v.late = A->prefLate[aLast];
        cw = A->cumW[aLast]; F = A->prefF[aLast]; prev = u;
    } else { time = I.e[0]; cw = 0; F = INF; prev = 0; }
    for (int k = 0; k < midLen; ++k) {
        int u = mid[k];
        double arr = time + I.dist(prev, u), s = std::max(arr, I.e[u]);
        cw += s - arr;
        v.late += std::max(0.0, s - I.l[u]);
        F = std::min(F, cw + std::max(0.0, I.l[u] - s));
        v.dist += I.dist(prev, u); v.load += I.dem[u];
        time = s + I.svc[u]; prev = u;
    }
    double R, Wtot;
    for (int k = bFirst; k < bLen; ++k) {
        int u = B->seq[k];
        double arr = time + I.dist(prev, u), s = std::max(arr, I.e[u]);
        if (s == B->S[k]) {  // remainder of B's schedule is unchanged
            double cwk = cw + (s - arr), off = cwk - B->cumW[k];
            v.late += B->late - (k > 0 ? B->prefLate[k - 1] : 0.0);
            F = std::min(F, off + B->sufF[k]);
            v.dist += I.dist(prev, u) + (B->dist - B->prefDist[k]);
            v.load += B->load - (k > 0 ? B->prefLoad[k - 1] : 0.0);
            Wtot = off + B->W; R = B->R;
            goto finish;
        }
        cw += s - arr;
        v.late += std::max(0.0, s - I.l[u]);
        F = std::min(F, cw + std::max(0.0, I.l[u] - s));
        v.dist += I.dist(prev, u); v.load += I.dem[u];
        time = s + I.svc[u]; prev = u;
    }
    R = time + I.dist(prev, 0);
    v.dist += I.dist(prev, 0);
    v.late += std::max(0.0, R - I.l[0]);
    F = std::min(F, cw + std::max(0.0, I.l[0] - R));
    Wtot = cw;
finish:
    double delta = std::max(0.0, std::min(Wtot, F));
    v.durEx = std::max(0.0, R - I.e[0] - delta - I.D[day]);
    return v;
}

// ---------------------------------------------------------------- moves
enum MoveType { MV_RELOCATE = 0, MV_SWAP, MV_2OPT, MV_2OPTSTAR, MV_SEGREL, MV_DAYREL, MV_ADD, MV_DEL, MV_PATTERN, MV_COUNT };
static const char* MOVE_NAMES[MV_COUNT] = {"relocate", "swap", "two_opt", "two_opt_star", "segment_relocate", "day_relocate", "visit_add", "visit_delete", "pattern_change"};

struct Delta {
    double dist = 0, Q = 0, T = 0, D = 0; int K = 0, P = 0;
    double phi(const Penalty& p) const { return dist + p.Q * Q + p.T * T + p.D * D + p.K * K + p.P * P; }
};

struct Move {
    int type = -1, u = 0, v = 0, d = 0, d2 = 0, r1 = 0, r2 = 0, q = 0, variant = 0;
    uint32_t newMask = 0;
    int au = -1, ad = 0, ar = 0;  // attribute added by the move (customer au enters route ar of day ad); -1 = none
    Delta delta; double dphi = INF;
    // pattern-change details
    std::vector<int> addDay, addR, addQ, delDay;
};

struct SearchStats {
    long long iterations = 0, evals = 0;
    long long attempted[MV_COUNT] = {0}, accepted[MV_COUNT] = {0};
    void add(const SearchStats& o) {
        iterations += o.iterations; evals += o.evals;
        for (int k = 0; k < MV_COUNT; ++k) { attempted[k] += o.attempted[k]; accepted[k] += o.accepted[k]; }
    }
    std::string json() const {
        JObj a, b;
        for (int k = 0; k < MV_COUNT; ++k) { a.i(MOVE_NAMES[k], attempted[k]); b.i(MOVE_NAMES[k], accepted[k]); }
        return JObj().i("iterations", iterations).i("evaluations", evals).raw("attempted", a.done()).raw("accepted", b.done()).done();
    }
};

// ---------------------------------------------------------------- search state
struct SearchState {
    const Instance* I = nullptr;
    int t = 0, slots = 0;
    std::vector<std::vector<RouteData>> R;  // [day][slot]
    std::vector<int> rIdx, pIdx;            // [u*t+d]
    std::vector<uint32_t> mask;
    std::vector<int> vp, nonEmpty;
    double tDist = 0, tQ = 0, tT = 0, tD = 0; int tK = 0, tP = 0;
    Penalty pen;

    int& RI(int u, int d) { return rIdx[(size_t)u * t + d]; }
    int& PI(int u, int d) { return pIdx[(size_t)u * t + d]; }
    int RIc(int u, int d) const { return rIdx[(size_t)u * t + d]; }
    int PIc(int u, int d) const { return pIdx[(size_t)u * t + d]; }

    void init(const Instance& inst, const Sol& s, int extraRoutes) {
        I = &inst; t = inst.t;
        int maxR = 0;
        for (auto& day : s.r) { int c = 0; for (auto& rt : day) if (!rt.empty()) ++c; maxR = std::max(maxR, c); }
        slots = std::max(inst.m + extraRoutes, maxR + 1);
        R.assign(t, std::vector<RouteData>(slots));
        rIdx.assign((size_t)(inst.n + 1) * t, -1); pIdx.assign((size_t)(inst.n + 1) * t, -1);
        mask.assign(inst.n + 1, 0); vp.assign(inst.n + 1, 0); nonEmpty.assign(t, 0);
        for (int d = 0; d < t; ++d) {
            int k = 0;
            for (auto& rt : s.r[d]) if (!rt.empty()) R[d][k++].seq = rt;
            for (int r = 0; r < slots; ++r) {
                R[d][r].build(inst, d);
                for (int p = 0; p < (int)R[d][r].seq.size(); ++p) {
                    int u = R[d][r].seq[p];
                    if (RI(u, d) >= 0) throw std::runtime_error("same-day duplicate in SearchState::init");
                    RI(u, d) = r; PI(u, d) = p;
                }
            }
        }
        for (int u = 1; u <= inst.n; ++u) refresh_customer(u);
        recompute_totals();
    }
    void refresh_customer(int u) {
        uint32_t m = 0;
        for (int d = 0; d < t; ++d) if (RIc(u, d) >= 0) m |= 1u << d;
        mask[u] = m; vp[u] = I->pattern_dist(u, m);
    }
    void recompute_totals() {
        tDist = tQ = tT = tD = 0; tK = 0; tP = 0;
        for (int d = 0; d < t; ++d) {
            int c = 0;
            for (auto& rd : R[d]) {
                if (rd.seq.empty()) continue;
                ++c; tDist += rd.dist; tQ += std::max(0.0, rd.load - I->Q[d]); tT += rd.late; tD += rd.durEx;
            }
            nonEmpty[d] = c; tK += std::max(0, c - I->m);
        }
        for (int u = 1; u <= I->n; ++u) tP += vp[u];
    }
    double phi() const { return tDist + pen.Q * tQ + pen.T * tT + pen.D * tD + pen.K * tK + pen.P * tP; }
    bool feasible() const { return tQ <= EPS && tT <= EPS && tD <= EPS && tK == 0 && tP == 0; }
    Sol to_sol() const {
        Sol s(t);
        for (int d = 0; d < t; ++d) for (auto& rd : R[d]) if (!rd.seq.empty()) s.r[d].push_back(rd.seq);
        return s;
    }
    int first_empty_slot(int d) const {
        for (int r = 0; r < slots; ++r) if (R[d][r].seq.empty()) return r;
        return -1;
    }

    // route-level penalized value differences
    double rphi(const RouteVal& v, int d) const { return v.empty ? 0.0 : v.dist + pen.Q * std::max(0.0, v.load - I->Q[d]) + pen.T * v.late + pen.D * v.durEx; }
    void add_route_delta(Delta& del, int d, const RouteData& old, const RouteVal& nv) const {
        del.dist += (nv.empty ? 0 : nv.dist) - old.dist;
        del.Q += (nv.empty ? 0 : std::max(0.0, nv.load - I->Q[d])) - std::max(0.0, old.load - I->Q[d]);
        del.T += (nv.empty ? 0 : nv.late) - old.late;
        del.D += (nv.empty ? 0 : nv.durEx) - old.durEx;
    }
    int k_delta(int d, int changeCount) const { int c = nonEmpty[d]; return std::max(0, c + changeCount - I->m) - std::max(0, c - I->m); }

    // replace a route; keeps indices consistent (see header comment in docs)
    void set_route(int d, int r, std::vector<int> seq) {
        RouteData& rd = R[d][r];
        bool wasEmpty = rd.seq.empty();
        for (int u : rd.seq) if (RI(u, d) == r) { RI(u, d) = -1; PI(u, d) = -1; }
        rd.seq = std::move(seq);
        rd.build(*I, d);
        for (int p = 0; p < (int)rd.seq.size(); ++p) { RI(rd.seq[p], d) = r; PI(rd.seq[p], d) = p; }
        nonEmpty[d] += (wasEmpty ? 1 : 0) - (rd.seq.empty() ? 1 : 0);  // keep route counts current for k_delta
    }

    RouteVal removal_val(int u, int d) const {
        int r = RIc(u, d), p = PIc(u, d);
        const RouteData& rd = R[d][r];
        return eval_concat(*I, d, &rd, p - 1, nullptr, 0, &rd, p + 1);
    }
    RouteVal insertion_val(int u, int d, int r, int q) const {  // insert after position q (-1 = first)
        const RouteData& rd = R[d][r];
        return eval_concat(*I, d, &rd, q, &u, 1, &rd, q + 1);
    }

    // Best insertion of u on day d (u must not be on d). granular: only positions next to neighbours of u
    // (plus one empty route and, if needed, route starts); otherwise all positions.
    struct Ins { int r = -1, q = -1; double dphi = INF; Delta del; };
    Ins best_insertion(int u, int d, bool granular, long long* evals = nullptr,
                       const std::function<double(int, int, int)>* extra = nullptr) const {
        Ins best;
        auto consider = [&](int r, int q) {
            RouteVal nv = insertion_val(u, d, r, q);
            if (evals) ++*evals;
            Delta del; add_route_delta(del, d, R[d][r], nv);
            if (R[d][r].seq.empty()) del.K = k_delta(d, +1);
            double v = del.phi(pen) + (extra ? (*extra)(r, q, u) : 0.0);
            if (v < best.dphi) { best.dphi = v; best.r = r; best.q = q; best.del = del; }
        };
        int er = first_empty_slot(d);
        if (er >= 0) consider(er, -1);
        if (granular) {
            int cnt = 0;
            for (int v : I->neigh[u]) {
                int r = RIc(v, d);
                if (r < 0) continue;
                int p = PIc(v, d);
                consider(r, p); consider(r, p - 1); cnt += 2;
            }
            if (cnt < 4)
                for (int r = 0; r < slots; ++r) if (!R[d][r].seq.empty()) { consider(r, -1); consider(r, (int)R[d][r].seq.size() - 1); }
        } else {
            for (int r = 0; r < slots; ++r) {
                if (R[d][r].seq.empty()) continue;
                for (int q = -1; q < (int)R[d][r].seq.size(); ++q) consider(r, q);
            }
        }
        return best;
    }
    void insert_at(int u, int d, int r, int q) {
        std::vector<int> s = R[d][r].seq;
        s.insert(s.begin() + (q + 1), u);
        set_route(d, r, std::move(s));
        refresh_customer(u);
    }
    void remove_visit(int u, int d) {
        int r = RIc(u, d), p = PIc(u, d);
        std::vector<int> s = R[d][r].seq;
        s.erase(s.begin() + p);
        set_route(d, r, std::move(s));
        refresh_customer(u);
    }
    // Ensure at least one empty slot per day (append when all are used and the instance allows it).
    void ensure_empty_slot() {
        for (int d = 0; d < t; ++d)
            if (first_empty_slot(d) < 0) {
                for (auto& day : R) { day.emplace_back(); day.back().build(*I, (int)(&day - &R[0])); }
                ++slots;
                // indices unaffected (new slot is empty)
                break;
            }
    }
};

// ---------------------------------------------------------------- tabu search engine
struct TSParams {
    int granularK = 12; double sampleFraction = 0.25; int minSample = 40;
    double tenureFactor = 7.5, tenureSpread = 0.5, patternMoveProb = 0.03;
    int adaptInterval = 50; double targetFeasible = 0.5, deadBand = 0.1, penInc = 1.25, penDec = 0.85, penMinF = 0.05, penMaxF = 200;
    int extraRoutes = 1; double divLambda = 0.015;
    static TSParams from(const Config& c) {
        TSParams p;
        p.granularK = (int)c.i("ts.granular_k"); p.sampleFraction = c.d("ts.sample_fraction"); p.minSample = (int)c.i("ts.min_sample");
        p.tenureFactor = c.d("ts.tenure_factor"); p.tenureSpread = c.d("ts.tenure_spread"); p.patternMoveProb = c.d("ts.pattern_move_prob");
        p.adaptInterval = (int)c.i("ts.adapt_interval"); p.targetFeasible = c.d("ts.target_feasible"); p.deadBand = c.d("ts.dead_band");
        p.penInc = c.d("ts.pen_inc"); p.penDec = c.d("ts.pen_dec"); p.penMinF = c.d("ts.pen_min_factor"); p.penMaxF = c.d("ts.pen_max_factor");
        p.extraRoutes = (int)c.i("ts.extra_routes"); p.divLambda = c.d("ts.div_lambda");
        return p;
    }
};

struct TabuSearch {
    const Instance& I;
    TSParams P;
    Rng& rng;
    SearchState S;
    Penalty pen0;  // initial coefficients (bounds are relative to these)
    std::vector<int> tabuIns, tabuDay, tabuDel;
    std::vector<int> freqAttr;  // [(u*t+d)*slots + r]: times customer u was inserted into route r of day d (diversification)
    long long iter = 0, itLoad = 0;
    SearchStats stats;
    // best feasible within this engine
    bool hasBestFeas = false; double bestFeasCost = INF; Sol bestFeas;
    // best penalized state (components, so its Phi can be recomputed after penalty changes)
    Delta bestPhiComp; bool hasBestPhi = false;
    long long lastImproveIter = 0;  // last iteration improving bestFeasCost (or bestPhi when none feasible)
    // feasibility counters for adaptation
    int satQ = 0, satT = 0, satD = 0, satK = 0, satP = 0, satCnt = 0;
    bool debugCheck = false; long long debugChecks = 0, debugMismatch = 0;  // verification mode (tests only)
    std::function<bool()> shouldStop;            // cooperative cancellation (checked every iteration and inside loops)
    std::function<void(TabuSearch&)> onIter;     // telemetry hook (called after each iteration)
    std::function<void(TabuSearch&)> onNewBest;  // called when bestFeas improves

    TabuSearch(const Instance& inst, const TSParams& p, Rng& r) : I(inst), P(p), rng(r) {}

    void load(const Sol& s, const Penalty& pen, const Penalty& initPen) {
        S.init(I, s, P.extraRoutes);
        S.pen = pen; pen0 = initPen;
        size_t sz = (size_t)(I.n + 1) * I.t;
        tabuIns.assign(sz * S.slots, 0); tabuDay.assign(sz, 0); tabuDel.assign(sz, 0); freqAttr.assign(sz * S.slots, 0); itLoad = iter;
        hasBestPhi = false; hasBestFeas = false; bestFeasCost = INF; lastImproveIter = iter;
        record_state();
    }
    void reset_best() { hasBestFeas = false; bestFeasCost = INF; hasBestPhi = false; record_state(); }

    int tenure() {
        double th = std::max(5.0, P.tenureFactor * std::log10((double)std::max(10, I.n)));
        int lo = std::max(1, (int)std::lround(th * (1 - P.tenureSpread))), hi = std::max(lo, (int)std::lround(th * (1 + P.tenureSpread)));
        return rng.range(lo, hi);
    }
    int& TI(int u, int d, int r) { return tabuIns[((size_t)u * I.t + d) * S.slots + r]; }
    int& FA(int u, int d, int r) { return freqAttr[((size_t)u * I.t + d) * S.slots + r]; }
    int& TDay(int u, int d) { return tabuDay[(size_t)u * I.t + d]; }
    int& TDel(int u, int d) { return tabuDel[(size_t)u * I.t + d]; }
    bool tabuInsert(int u, int d, int r) { return r < S.slots && TI(u, d, r) > iter; }

    Delta cur_comp() const { Delta c; c.dist = S.tDist; c.Q = S.tQ; c.T = S.tT; c.D = S.tD; c.K = S.tK; c.P = S.tP; return c; }
    void record_state() {
        Delta c = cur_comp();
        if (S.feasible() && S.tDist < bestFeasCost - 1e-9) {
            bestFeasCost = S.tDist; bestFeas = S.to_sol(); hasBestFeas = true; lastImproveIter = iter;
            if (onNewBest) onNewBest(*this);
        }
        if (!hasBestPhi || c.phi(S.pen) < bestPhiComp.phi(S.pen) - 1e-9) {
            bestPhiComp = c; hasBestPhi = true;
            if (!hasBestFeas) lastImproveIter = iter;
        }
    }

    // ---- move candidate handling
    Move best; bool haveBest = false; Move bestTabu; bool haveBestTabu = false;
    void offer(Move& m, bool isTabu) {
        stats.evals++; stats.attempted[m.type]++;
        m.dphi = m.delta.phi(S.pen);
        if (isTabu) {
            // aspiration: new feasible best, or new best penalized value
            Delta nc = cur_comp();
            nc.dist += m.delta.dist; nc.Q += m.delta.Q; nc.T += m.delta.T; nc.D += m.delta.D; nc.K += m.delta.K; nc.P += m.delta.P;
            bool feas = nc.Q <= EPS && nc.T <= EPS && nc.D <= EPS && nc.K == 0 && nc.P == 0;
            bool asp = (feas && nc.dist < bestFeasCost - 1e-9) || (hasBestPhi && nc.phi(S.pen) < bestPhiComp.phi(S.pen) - 1e-9);
            if (!asp) {
                if (!haveBestTabu || m.dphi < bestTabu.dphi) { bestTabu = m; haveBestTabu = true; }
                return;
            }
        }
        // Cordeau et al. (2001) long-term diversification: non-improving moves are ranked with an added penalty
        // lambda_div * c(s) * sqrt(n*m*t) * rho_attr / it, rho_attr = past insertions of the added attribute.
        if (P.divLambda > 0 && m.dphi > 1e-9 && m.au > 0 && m.ar < S.slots) {
            double itn = (double)std::max<long long>(1, iter - itLoad);
            m.dphi += P.divLambda * (S.tDist + m.delta.dist) * std::sqrt((double)I.n * I.m * I.t) * FA(m.au, m.ad, m.ar) / itn;
        }
        if (!haveBest || m.dphi < best.dphi - 1e-12 || (std::fabs(m.dphi - best.dphi) <= 1e-12 && rng.uni() < 0.5)) { best = m; haveBest = true; }
    }

    void eval_same_day(int u, int d, const RouteVal& remU) {
        int ru = S.RIc(u, d), pu = S.PIc(u, d);
        const RouteData& Ru = S.R[d][ru];
        int Lu = (int)Ru.seq.size();
        thread_local std::vector<int> buf;
        for (int v : I.neigh[u]) {
            int rv = S.RIc(v, d);
            if (rv < 0) continue;
            int pv = S.PIc(v, d);
            const RouteData& Rv = S.R[d][rv];
            if (rv != ru) {
                // relocate u after v / before v
                for (int var = 0; var < 2; ++var) {
                    int q = var == 0 ? pv : pv - 1;
                    Move m; m.type = MV_RELOCATE; m.u = u; m.v = v; m.d = d; m.r1 = ru; m.r2 = rv; m.q = q; m.au = u; m.ad = d; m.ar = rv;
                    RouteVal nv = S.insertion_val(u, d, rv, q);
                    S.add_route_delta(m.delta, d, Ru, remU); S.add_route_delta(m.delta, d, Rv, nv);
                    m.delta.K = S.k_delta(d, remU.empty ? -1 : 0);
                    offer(m, tabuInsert(u, d, rv));
                }
                // swap
                {
                    Move m; m.type = MV_SWAP; m.u = u; m.v = v; m.d = d; m.r1 = ru; m.r2 = rv; m.au = u; m.ad = d; m.ar = rv;
                    RouteVal a = eval_concat(I, d, &Ru, pu - 1, &v, 1, &Ru, pu + 1);
                    RouteVal b = eval_concat(I, d, &Rv, pv - 1, &u, 1, &Rv, pv + 1);
                    S.add_route_delta(m.delta, d, Ru, a); S.add_route_delta(m.delta, d, Rv, b);
                    offer(m, tabuInsert(u, d, rv) || tabuInsert(v, d, ru));
                }
                // 2-opt* (two variants)
                for (int var = 0; var < 2; ++var) {
                    if (var == 1 && pu + 1 >= Lu && pv + 1 >= (int)Rv.seq.size()) continue;  // both tails empty: null move
                    Move m; m.type = MV_2OPTSTAR; m.u = u; m.v = v; m.d = d; m.r1 = ru; m.r2 = rv; m.variant = var;
                    if (pu + 1 < Lu) { m.au = Ru.seq[pu + 1]; m.ad = d; m.ar = rv; }
                    int bStart = var == 0 ? pv : pv + 1, aEnd2 = var == 0 ? pv - 1 : pv;
                    RouteVal a = eval_concat(I, d, &Ru, pu, nullptr, 0, &Rv, bStart);
                    RouteVal b = eval_concat(I, d, &Rv, aEnd2, nullptr, 0, &Ru, pu + 1);
                    S.add_route_delta(m.delta, d, Ru, a); S.add_route_delta(m.delta, d, Rv, b);
                    m.delta.K = S.k_delta(d, (a.empty ? -1 : 0) + (b.empty ? -1 : 0));
                    bool tb = (bStart < (int)Rv.seq.size() && tabuInsert(Rv.seq[bStart], d, ru)) ||
                              (pu + 1 < Lu && tabuInsert(Ru.seq[pu + 1], d, rv));
                    offer(m, tb);
                }
                // segment (u, succ(u)) relocate after / before v
                if (pu + 1 < Lu) {
                    int seg[2] = {u, Ru.seq[pu + 1]};
                    RouteVal rem2 = eval_concat(I, d, &Ru, pu - 1, nullptr, 0, &Ru, pu + 2);
                    for (int var = 0; var < 2; ++var) {
                        int q = var == 0 ? pv : pv - 1;
                        Move m; m.type = MV_SEGREL; m.u = u; m.v = v; m.d = d; m.r1 = ru; m.r2 = rv; m.q = q; m.au = u; m.ad = d; m.ar = rv;
                        RouteVal nv = eval_concat(I, d, &Rv, q, seg, 2, &Rv, q + 1);
                        S.add_route_delta(m.delta, d, Ru, rem2); S.add_route_delta(m.delta, d, Rv, nv);
                        m.delta.K = S.k_delta(d, rem2.empty ? -1 : 0);
                        offer(m, tabuInsert(u, d, rv) || tabuInsert(seg[1], d, rv));
                    }
                }
            } else {
                bool tb = tabuInsert(u, d, ru);
                // intra-route relocate: after v (q=pv) and before v (q=pv-1)
                for (int var = 0; var < 2; ++var) {
                    int q = var == 0 ? pv : pv - 1;
                    if (q == pu || q == pu - 1) continue;
                    buf.clear();
                    int aLast, bFirst;
                    if (q < pu) { aLast = q; buf.push_back(u); for (int k = q + 1; k < pu; ++k) buf.push_back(Ru.seq[k]); bFirst = pu + 1; }
                    else { aLast = pu - 1; for (int k = pu + 1; k <= q; ++k) buf.push_back(Ru.seq[k]); buf.push_back(u); bFirst = q + 1; }
                    Move m; m.type = MV_RELOCATE; m.u = u; m.v = v; m.d = d; m.r1 = ru; m.r2 = ru; m.q = q;
                    RouteVal nv = eval_concat(I, d, &Ru, aLast, buf.data(), (int)buf.size(), &Ru, bFirst);
                    S.add_route_delta(m.delta, d, Ru, nv);
                    offer(m, tb);
                }
                // intra swap
                {
                    int i = std::min(pu, pv), j = std::max(pu, pv);
                    buf.clear(); buf.push_back(Ru.seq[j]); for (int k = i + 1; k < j; ++k) buf.push_back(Ru.seq[k]); buf.push_back(Ru.seq[i]);
                    Move m; m.type = MV_SWAP; m.u = u; m.v = v; m.d = d; m.r1 = ru; m.r2 = ru;
                    RouteVal nv = eval_concat(I, d, &Ru, i - 1, buf.data(), (int)buf.size(), &Ru, j + 1);
                    S.add_route_delta(m.delta, d, Ru, nv);
                    offer(m, tb || tabuInsert(v, d, ru));
                }
                // 2-opt (reverse seq[i+1..j])
                {
                    int i = std::min(pu, pv), j = std::max(pu, pv);
                    if (j > i + 1) {
                        buf.clear(); for (int k = j; k > i; --k) buf.push_back(Ru.seq[k]);
                        Move m; m.type = MV_2OPT; m.u = u; m.v = v; m.d = d; m.r1 = ru; m.r2 = ru; m.q = i; m.variant = j;
                        RouteVal nv = eval_concat(I, d, &Ru, i, buf.data(), (int)buf.size(), &Ru, j + 1);
                        S.add_route_delta(m.delta, d, Ru, nv);
                        offer(m, tb);
                    }
                }
            }
        }
        // relocate u into an empty route (open a new route)
        if (Lu > 1) {
            int er = S.first_empty_slot(d);
            if (er >= 0) {
                Move m; m.type = MV_RELOCATE; m.u = u; m.v = 0; m.d = d; m.r1 = ru; m.r2 = er; m.q = -1; m.au = u; m.ad = d; m.ar = er;
                RouteVal nv = S.insertion_val(u, d, er, -1);
                S.add_route_delta(m.delta, d, Ru, remU); S.add_route_delta(m.delta, d, S.R[d][er], nv);
                m.delta.K = S.k_delta(d, +1);
                offer(m, tabuInsert(u, d, er));
            }
        }
    }

    // candidate insertion positions of u on day d (granular)
    void positions(int u, int d, std::vector<std::pair<int, int>>& out) const {
        out.clear();
        int er = S.first_empty_slot(d);
        if (er >= 0) out.push_back({er, -1});
        for (int v : I.neigh[u]) {
            int r = S.RIc(v, d);
            if (r < 0) continue;
            int p = S.PIc(v, d);
            out.push_back({r, p}); out.push_back({r, p - 1});
        }
        if (out.size() < 4)
            for (int r = 0; r < S.slots; ++r) if (!S.R[d][r].seq.empty()) { out.push_back({r, -1}); out.push_back({r, (int)S.R[d][r].seq.size() - 1}); }
    }

    void eval_cross_day(int u, int d, const RouteVal& remU) {
        int ru = S.RIc(u, d);
        thread_local std::vector<std::pair<int, int>> pos;
        int curVp = S.vp[u];
        uint32_t m0 = S.mask[u];
        for (int d2 = 0; d2 < I.t; ++d2) {
            if (d2 == d || (m0 >> d2 & 1) || !I.allowedDay[(size_t)u * I.t + d2]) continue;
            uint32_t nm = (m0 & ~(1u << d)) | (1u << d2);
            int nvp = I.pattern_dist(u, nm);
            positions(u, d2, pos);
            bool dayTabu = TDay(u, d2) > iter || TDel(u, d) > iter;
            for (auto [r2, q] : pos) {
                Move m; m.type = MV_DAYREL; m.u = u; m.d = d; m.d2 = d2; m.r1 = ru; m.r2 = r2; m.q = q; m.newMask = nm; m.au = u; m.ad = d2; m.ar = r2;
                RouteVal nv = S.insertion_val(u, d2, r2, q);
                S.add_route_delta(m.delta, d, S.R[d][ru], remU); S.add_route_delta(m.delta, d2, S.R[d2][r2], nv);
                m.delta.K = S.k_delta(d, remU.empty ? -1 : 0) + S.k_delta(d2, S.R[d2][r2].seq.empty() ? +1 : 0);
                m.delta.P = nvp - curVp;
                offer(m, dayTabu || tabuInsert(u, d2, r2));
            }
        }
        if (curVp > 0) {
            // deletion if it reduces the pattern distance
            uint32_t nm = m0 & ~(1u << d);
            int nvp = I.pattern_dist(u, nm);
            if (nvp < curVp) {
                Move m; m.type = MV_DEL; m.u = u; m.d = d; m.r1 = ru; m.newMask = nm;
                S.add_route_delta(m.delta, d, S.R[d][ru], remU);
                m.delta.K = S.k_delta(d, remU.empty ? -1 : 0); m.delta.P = nvp - curVp;
                offer(m, TDel(u, d) > iter);
            }
        }
    }

    void eval_add(int u) {  // visit additions for a customer with pattern violation
        thread_local std::vector<std::pair<int, int>> pos;
        uint32_t m0 = S.mask[u];
        for (int d2 = 0; d2 < I.t; ++d2) {
            if ((m0 >> d2 & 1) || !I.allowedDay[(size_t)u * I.t + d2]) continue;
            uint32_t nm = m0 | (1u << d2);
            int nvp = I.pattern_dist(u, nm);
            if (nvp >= S.vp[u]) continue;
            positions(u, d2, pos);
            for (auto [r2, q] : pos) {
                Move m; m.type = MV_ADD; m.u = u; m.d2 = d2; m.r2 = r2; m.q = q; m.newMask = nm; m.au = u; m.ad = d2; m.ar = r2;
                RouteVal nv = S.insertion_val(u, d2, r2, q);
                S.add_route_delta(m.delta, d2, S.R[d2][r2], nv);
                m.delta.K = S.k_delta(d2, S.R[d2][r2].seq.empty() ? +1 : 0); m.delta.P = nvp - S.vp[u];
                offer(m, TDay(u, d2) > iter || tabuInsert(u, d2, r2));
            }
        }
    }

    // Coordinated schedule repair: switch customer u to another allowed pattern in one compound move.
    void eval_pattern(int u) {
        uint32_t m0 = S.mask[u];
        for (uint32_t p : I.patterns[u]) {
            if (p == m0) continue;
            Move m; m.type = MV_PATTERN; m.u = u; m.newMask = p;
            bool tb = false;
            for (int d = 0; d < I.t; ++d) {
                bool has = m0 >> d & 1, want = p >> d & 1;
                if (has && !want) {
                    RouteVal rv = S.removal_val(u, d);
                    S.add_route_delta(m.delta, d, S.R[d][S.RIc(u, d)], rv);
                    m.delta.K += S.k_delta(d, rv.empty ? -1 : 0);
                    m.delDay.push_back(d);
                    tb = tb || TDel(u, d) > iter;
                } else if (!has && want) {
                    auto ins = S.best_insertion(u, d, true, &stats.evals);
                    if (ins.r < 0) { m.delta.dist = INF; break; }
                    S.add_route_delta(m.delta, d, S.R[d][ins.r], S.insertion_val(u, d, ins.r, ins.q));
                    m.delta.K += S.k_delta(d, S.R[d][ins.r].seq.empty() ? +1 : 0);
                    m.addDay.push_back(d); m.addR.push_back(ins.r); m.addQ.push_back(ins.q);
                    if (m.au < 0) { m.au = u; m.ad = d; m.ar = ins.r; }
                    tb = tb || TDay(u, d) > iter;
                }
            }
            if (!std::isfinite(m.delta.dist)) continue;
            m.delta.P = I.pattern_dist(u, p) - S.vp[u];
            offer(m, tb);
        }
    }

    void apply(const Move& m) {
        int u = m.u, d = m.d;
        int ten = tenure();
        switch (m.type) {
            case MV_RELOCATE: {
                if (m.r1 != m.r2) {
                    std::vector<int> a = S.R[d][m.r1].seq; a.erase(a.begin() + S.PIc(u, d));
                    std::vector<int> b = S.R[d][m.r2].seq; b.insert(b.begin() + (m.q + 1), u);
                    S.set_route(d, m.r1, std::move(a)); S.set_route(d, m.r2, std::move(b));
                } else {
                    std::vector<int> a = S.R[d][m.r1].seq; int pu = S.PIc(u, d);
                    a.erase(a.begin() + pu);
                    int q = m.q < pu ? m.q : m.q - 1;  // position index after removal
                    a.insert(a.begin() + (q + 1), u);
                    S.set_route(d, m.r1, std::move(a));
                }
                TI(u, d, m.r1) = (int)iter + ten;
                break;
            }
            case MV_SWAP: {
                int v = m.v, pu = S.PIc(u, d), pv = S.PIc(v, d);
                if (m.r1 != m.r2) {
                    std::vector<int> a = S.R[d][m.r1].seq, b = S.R[d][m.r2].seq;
                    a[pu] = v; b[pv] = u;
                    S.set_route(d, m.r1, std::move(a)); S.set_route(d, m.r2, std::move(b));
                    TI(u, d, m.r1) = (int)iter + ten; TI(v, d, m.r2) = (int)iter + ten;
                } else {
                    std::vector<int> a = S.R[d][m.r1].seq; std::swap(a[pu], a[pv]);
                    S.set_route(d, m.r1, std::move(a));
                    TI(u, d, m.r1) = (int)iter + ten; TI(v, d, m.r1) = (int)iter + ten;
                }
                break;
            }
            case MV_2OPT: {
                std::vector<int> a = S.R[d][m.r1].seq;
                std::reverse(a.begin() + m.q + 1, a.begin() + m.variant + 1);
                S.set_route(d, m.r1, std::move(a));
                TI(u, d, m.r1) = (int)iter + ten; TI(m.v, d, m.r1) = (int)iter + ten;
                break;
            }
            case MV_2OPTSTAR: {
                int pu = S.PIc(u, d), pv = S.PIc(m.v, d);
                const auto& A = S.R[d][m.r1].seq; const auto& B = S.R[d][m.r2].seq;
                int bStart = m.variant == 0 ? pv : pv + 1, aEnd2 = m.variant == 0 ? pv - 1 : pv;
                std::vector<int> n1(A.begin(), A.begin() + pu + 1); n1.insert(n1.end(), B.begin() + bStart, B.end());
                std::vector<int> n2(B.begin(), B.begin() + aEnd2 + 1); n2.insert(n2.end(), A.begin() + pu + 1, A.end());
                int tailA = pu + 1 < (int)A.size() ? A[pu + 1] : -1, tailB = bStart < (int)B.size() ? B[bStart] : -1;
                S.set_route(d, m.r1, std::move(n1)); S.set_route(d, m.r2, std::move(n2));
                if (tailA > 0) TI(tailA, d, m.r1) = (int)iter + ten;
                if (tailB > 0) TI(tailB, d, m.r2) = (int)iter + ten;
                break;
            }
            case MV_SEGREL: {
                int pu = S.PIc(u, d);
                std::vector<int> a = S.R[d][m.r1].seq; int u2 = a[pu + 1];
                a.erase(a.begin() + pu, a.begin() + pu + 2);
                std::vector<int> b = S.R[d][m.r2].seq; b.insert(b.begin() + (m.q + 1), {u, u2});
                S.set_route(d, m.r1, std::move(a)); S.set_route(d, m.r2, std::move(b));
                TI(u, d, m.r1) = (int)iter + ten; TI(u2, d, m.r1) = (int)iter + ten;
                break;
            }
            case MV_DAYREL: {
                S.remove_visit(u, d);
                S.insert_at(u, m.d2, m.r2, m.q);
                TDay(u, d) = (int)iter + ten; TDel(u, m.d2) = (int)iter + ten;
                break;
            }
            case MV_ADD: {
                S.insert_at(u, m.d2, m.r2, m.q);
                TDel(u, m.d2) = (int)iter + ten;
                break;
            }
            case MV_DEL: {
                S.remove_visit(u, d);
                TDay(u, d) = (int)iter + ten;
                break;
            }
            case MV_PATTERN: {
                for (int dd : m.delDay) { S.remove_visit(u, dd); TDay(u, dd) = (int)iter + ten; }
                for (size_t k = 0; k < m.addDay.size(); ++k) { S.insert_at(u, m.addDay[k], m.addR[k], m.addQ[k]); TDel(u, m.addDay[k]) = (int)iter + ten; }
                break;
            }
        }
        if (m.au > 0 && m.ar < S.slots) FA(m.au, m.ad, m.ar)++;
        if (m.type == MV_PATTERN) for (size_t k = 1; k < m.addDay.size(); ++k) if (m.addR[k] < S.slots) FA(u, m.addDay[k], m.addR[k])++;
        S.refresh_customer(u);
        if (m.type == MV_SWAP || m.type == MV_2OPT) S.refresh_customer(m.v);
        S.recompute_totals();
        stats.accepted[m.type]++;
    }

    // Returns false if no move could be evaluated.
    bool step() {
        haveBest = haveBestTabu = false;
        thread_local std::vector<std::pair<int, int>> visits;
        visits.clear();
        for (int u = 1; u <= I.n; ++u)
            for (int d = 0; d < I.t; ++d) if (S.RIc(u, d) >= 0) visits.push_back({u, d});
        int V = (int)visits.size();
        int ns = std::min(V, std::max(P.minSample, (int)std::ceil(P.sampleFraction * V)));
        for (int k = 0; k < ns; ++k) std::swap(visits[k], visits[k + rng.below(V - k)]);
        thread_local std::vector<int> patternDone; patternDone.assign(I.n + 1, 0);
        for (int k = 0; k < ns; ++k) {
            if ((k & 15) == 15 && shouldStop && shouldStop()) break;  // cancellation inside the neighbourhood loop
            auto [u, d] = visits[k];
            RouteVal remU = S.removal_val(u, d);
            eval_same_day(u, d, remU);
            eval_cross_day(u, d, remU);
            if (!patternDone[u]) {
                patternDone[u] = 1;
                if (S.vp[u] > 0) eval_add(u);
                if (I.patterns[u].size() > 1 && (S.vp[u] > 0 || rng.uni() < P.patternMoveProb)) eval_pattern(u);
            }
        }
        // customers that currently have no visit at all can only be repaired by additions / pattern moves
        for (int u = 1; u <= I.n; ++u)
            if (S.mask[u] == 0) { eval_add(u); if (!patternDone[u]) eval_pattern(u); }
        if (!haveBest && haveBestTabu) { best = bestTabu; haveBest = true; }  // all moves tabu: take best tabu move
        if (!haveBest) return false;
        if (debugCheck) {
            // verification mode: predicted move delta vs. state after apply vs. complete recomputation
            Delta before = cur_comp();
            Move mv = best;
            apply(best);
            Delta after = cur_comp();
            Eval full = evaluate(I, S.to_sol());
            auto bad = [](double a, double b) { return std::fabs(a - b) > 1e-6 * std::max(1.0, std::fabs(a) + std::fabs(b)); };
            ++debugChecks;
            if (bad(after.dist - before.dist, mv.delta.dist) || bad(after.Q - before.Q, mv.delta.Q) || bad(after.T - before.T, mv.delta.T) ||
                bad(after.D - before.D, mv.delta.D) || after.K - before.K != mv.delta.K || after.P - before.P != mv.delta.P ||
                bad(full.cost, S.tDist) || bad(full.VQ, S.tQ) || bad(full.VT, S.tT) || bad(full.VD, S.tD) || full.VK != S.tK || full.VP != S.tP ||
                !full.invariantsOk) {
                ++debugMismatch;
                if (debugMismatch <= 5)
                    fprintf(stderr, "delta mismatch type=%s pred(dist=%.6f Q=%.3f T=%.3f D=%.3f K=%d P=%d) act(dist=%.6f Q=%.3f T=%.3f D=%.3f K=%d P=%d) full(cost=%.6f vs %.6f)\n",
                            MOVE_NAMES[mv.type], mv.delta.dist, mv.delta.Q, mv.delta.T, mv.delta.D, mv.delta.K, mv.delta.P, after.dist - before.dist,
                            after.Q - before.Q, after.T - before.T, after.D - before.D, after.K - before.K, after.P - before.P, full.cost, S.tDist);
            }
        } else apply(best);
        ++iter; stats.iterations++;
        // feasibility statistics and adaptive penalties
        satQ += S.tQ <= EPS; satT += S.tT <= EPS; satD += S.tD <= EPS; satK += S.tK == 0; satP += S.tP == 0; ++satCnt;
        if (satCnt >= P.adaptInterval) adapt();
        record_state();
        if (S.slots > 0) maybe_grow_slots();
        return true;
    }
    void maybe_grow_slots() {
        for (int d = 0; d < I.t; ++d)
            if (S.first_empty_slot(d) < 0) {
                int old = S.slots;
                S.ensure_empty_slot();
                // re-layout tabuIns for the new slot count
                std::vector<int> nt((size_t)(I.n + 1) * I.t * S.slots, 0);
                for (size_t a = 0; a < (size_t)(I.n + 1) * I.t; ++a)
                    for (int r = 0; r < old; ++r) nt[a * S.slots + r] = tabuIns[a * old + r];
                tabuIns.swap(nt);
                std::vector<int> nf((size_t)(I.n + 1) * I.t * S.slots, 0);
                for (size_t a = 0; a < (size_t)(I.n + 1) * I.t; ++a)
                    for (int r = 0; r < old; ++r) nf[a * S.slots + r] = freqAttr[a * old + r];
                freqAttr.swap(nf);
                return;
            }
    }
    void adapt() {
        auto upd = [&](double& lam, double lam0, int sat) {
            double frac = (double)sat / satCnt;
            if (frac < P.targetFeasible - P.deadBand) lam *= P.penInc;
            else if (frac > P.targetFeasible + P.deadBand) lam *= P.penDec;
            lam = std::min(std::max(lam, lam0 * P.penMinF), lam0 * P.penMaxF);
        };
        upd(S.pen.Q, pen0.Q, satQ); upd(S.pen.T, pen0.T, satT); upd(S.pen.D, pen0.D, satD);
        upd(S.pen.K, pen0.K, satK); upd(S.pen.P, pen0.P, satP);
        satQ = satT = satD = satK = satP = satCnt = 0;
    }

    // Run up to maxIters iterations (or until shouldStop()). Returns iterations performed.
    long long run(long long maxIters) {
        long long done = 0;
        while (done < maxIters) {
            if (shouldStop && shouldStop()) break;
            if (!step()) break;
            ++done;
            if (onIter) onIter(*this);
        }
        return done;
    }
};

// ---------------------------------------------------------------- perturbation (shared by methods B and C)
// (1) pattern changes for a fraction of flexible customers, (2) spatial ruin-and-recreate on random days.
inline void perturb_state(SearchState& S, Rng& rng, double strength, long long* evals = nullptr) {
    const Instance& I = *S.I;
    std::vector<int> flex;
    for (int u = 1; u <= I.n; ++u) if (I.patterns[u].size() > 1) flex.push_back(u);
    rng.shuffle(flex);
    int k1 = (int)std::ceil(strength * flex.size() * 0.5);
    for (int a = 0; a < k1 && a < (int)flex.size(); ++a) {
        int u = flex[a];
        uint32_t p = I.patterns[u][rng.below((int)I.patterns[u].size())];
        if (p == S.mask[u]) continue;
        for (int d = 0; d < I.t; ++d) if ((S.mask[u] >> d & 1) && !(p >> d & 1)) S.remove_visit(u, d);
        for (int d = 0; d < I.t; ++d)
            if (!(S.mask[u] >> d & 1) && (p >> d & 1)) { auto ins = S.best_insertion(u, d, true, evals); if (ins.r >= 0) S.insert_at(u, d, ins.r, ins.q); }
    }
    // ruin-and-recreate on ceil(t/2) random days
    std::vector<int> days(I.t); std::iota(days.begin(), days.end(), 0); rng.shuffle(days);
    for (int a = 0; a < (I.t + 1) / 2; ++a) {
        int d = days[a];
        std::vector<int> onDay;
        for (int u = 1; u <= I.n; ++u) if (S.RIc(u, d) >= 0) onDay.push_back(u);
        if (onDay.empty()) continue;
        int c = onDay[rng.below((int)onDay.size())];
        std::sort(onDay.begin(), onDay.end(), [&](int x, int y) { return I.dist(c, x) < I.dist(c, y); });
        int k2 = std::max(1, (int)std::ceil(strength * onDay.size()));
        std::vector<int> removed(onDay.begin(), onDay.begin() + std::min(k2, (int)onDay.size()));
        for (int u : removed) S.remove_visit(u, d);
        rng.shuffle(removed);
        for (int u : removed) { auto ins = S.best_insertion(u, d, false, evals); if (ins.r >= 0) S.insert_at(u, d, ins.r, ins.q); }
    }
    S.recompute_totals();
}

}  // namespace pv
