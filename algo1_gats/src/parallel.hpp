// parallel.hpp - asynchronous coordinator + CPU-bound worker PROCESSES (fork + pipes).
// Methods:  A = independent TS, B = independent restart TS, C = async population without crossover,
//           D = full async route-block GA-TS, E = ablation: crossover only at initialization then independent TS.
// All methods share the same TS engine, penalty logic, seed bank, logging and diversity protocol.
#pragma once
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include "construct.hpp"
#include "crossover.hpp"

#ifndef PV_SOURCE_REV
#define PV_SOURCE_REV "unknown"
#endif
#ifndef PV_BUILD_FLAGS
#define PV_BUILD_FLAGS "unknown"
#endif

namespace pv {

// ------------------------------------------------------------------ IPC framing
enum MsgType : uint32_t { M_TASK = 1, M_QUIT = 2, M_IMPROVE = 10, M_SNAPSHOT = 11, M_PENALTY = 12, M_RESULT = 13 };

inline bool write_all(int fd, const char* p, size_t n) {
    while (n) { ssize_t k = ::write(fd, p, n); if (k < 0) { if (errno == EINTR) continue; return false; } p += k; n -= (size_t)k; }
    return true;
}
inline bool read_all(int fd, char* p, size_t n) {
    while (n) { ssize_t k = ::read(fd, p, n); if (k == 0) return false; if (k < 0) { if (errno == EINTR) continue; return false; } p += k; n -= (size_t)k; }
    return true;
}
inline bool send_msg(int fd, uint32_t type, const std::string& payload) {
    uint32_t h[2] = {type, (uint32_t)payload.size()};
    return write_all(fd, (const char*)h, sizeof h) && write_all(fd, payload.data(), payload.size());
}
inline bool recv_msg(int fd, uint32_t& type, std::string& payload) {
    uint32_t h[2];
    if (!read_all(fd, (char*)h, sizeof h)) return false;
    type = h[0]; payload.resize(h[1]);
    return h[1] == 0 || read_all(fd, &payload[0], h[1]);
}

struct Shared {  // mmap(MAP_SHARED|MAP_ANON) before fork; read by workers inside their loops
    std::atomic<int> stop;
    double runStart;  // mono time of search start
};

enum TaskKind { K_LONG = 0, K_OFFSPRING = 1 };
enum TaskOp { OP_IMPROVE = 0, OP_MUTATE = 1, OP_XO = 2 };

struct Task {
    uint64_t id = 0; int kind = K_LONG, op = OP_IMPROVE; long long iters = 0; int restart = 0;
    double endTime = 0; uint64_t seed = 0; uint64_t p1id = 0, p2id = 0;
    Sol p1, p2; std::vector<Sol> pool;
    std::string encode() const {
        WBuf b; b.put(id); b.put(kind); b.put(op); b.put(iters); b.put(restart); b.put(endTime); b.put(seed); b.put(p1id); b.put(p2id);
        p1.write(b); p2.write(b); b.put<int32_t>((int32_t)pool.size()); for (auto& s : pool) s.write(b);
        return b.d;
    }
    static Task decode(const std::string& s) {
        RBuf r(s); Task t;
        t.id = r.get<uint64_t>(); t.kind = r.get<int>(); t.op = r.get<int>(); t.iters = r.get<long long>(); t.restart = r.get<int>();
        t.endTime = r.get<double>(); t.seed = r.get<uint64_t>(); t.p1id = r.get<uint64_t>(); t.p2id = r.get<uint64_t>();
        t.p1 = Sol::read(r); t.p2 = Sol::read(r); int np = r.get<int32_t>(); for (int k = 0; k < np; ++k) t.pool.push_back(Sol::read(r));
        return t;
    }
};

struct RunParams {
    std::string method; int W = 1; double timeLimit = 60; uint64_t seed = 1;
    double snapshotInterval = 10, penaltyInterval = 2, fullSolRate = 0.25, grace = 3;
    long long taskIters = 1500, restartNoImp = 2000; double perturbProb = 0.7, perturbStrength = 0.15;
    int slowWorkerMs = 0; double crashAt = -1; bool ignoreCancel = false;
};

// ------------------------------------------------------------------ worker process
struct Worker {
    const Instance& I; const Config& C; RunParams RP; int wid; int rfd, wfd; Shared* sh;
    Rng rng; TSParams tp; XoParams xp; Penalty pen0, pen;
    bool hasBest = false; double bestCost = INF; Sol best;
    double lastFullSend = -1e9, lastPenSample = -1e9; int nextCheckpoint = 1;
    uint64_t curTask = 0;
    SearchStats total;

    Worker(const Instance& inst, const Config& c, const RunParams& rp, int id, int r, int w, Shared* s)
        : I(inst), C(c), RP(rp), wid(id), rfd(r), wfd(w), sh(s), rng(mix_seed(rp.seed, (uint64_t)id, 991)) {
        tp = TSParams::from(C); xp = XoParams::from(C); pen0 = Penalty::initial(I); pen = pen0;
    }
    double st() const { return mono_now() - sh->runStart; }  // search time
    bool stopNow(double endTime) const {
        if (RP.ignoreCancel) return false;
        return sh->stop.load(std::memory_order_relaxed) || mono_now() >= endTime;
    }

    void report_best(const Sol& s, double cost) {
        if (hasBest && cost >= bestCost - 1e-9) return;
        hasBest = true; bestCost = cost; best = s;
        double now = mono_now();
        WBuf b; b.put(wid); b.put(curTask); b.put(now - sh->runStart); b.put(cost);
        bool full = now - lastFullSend >= RP.fullSolRate;
        b.put<int32_t>(full ? 1 : 0);
        if (full) { s.write(b); lastFullSend = now; }
        send_msg(wfd, M_IMPROVE, b.d);
    }
    void hooks(TabuSearch& ts, double endTime) {
        ts.shouldStop = [this, endTime]() { return stopNow(endTime); };
        ts.onNewBest = [this](TabuSearch& T) { report_best(T.bestFeas, T.bestFeasCost); };
        ts.onIter = [this](TabuSearch& T) {
            double s = st();
            if (RP.crashAt >= 0 && wid == 1 && s >= RP.crashAt) { fprintf(stderr, "[worker %d] simulated crash\n", wid); abort(); }
            if (s >= nextCheckpoint * RP.snapshotInterval) {
                int k = (int)std::floor(s / RP.snapshotInterval);
                WBuf b; b.put(wid); b.put<int32_t>(k); b.put(s); b.put(curTask);
                Sol cur = T.S.to_sol(); cur.write(b);
                b.put<int32_t>(T.S.feasible() ? 1 : 0); b.put(T.S.tDist);
                b.put<int32_t>(hasBest ? 1 : 0); if (hasBest) best.write(b);
                send_msg(wfd, M_SNAPSHOT, b.d);
                nextCheckpoint = k + 1;
            }
            if (s - lastPenSample >= RP.penaltyInterval) {
                lastPenSample = s;
                WBuf b; b.put(wid); b.put(s); b.put(curTask); b.put(T.iter);
                double v[11] = {T.S.pen.P, T.S.pen.Q, T.S.pen.T, T.S.pen.D, T.S.pen.K, (double)T.S.tP, T.S.tQ, T.S.tT, T.S.tD, (double)T.S.tK, T.S.tDist};
                for (double x : v) b.put(x);
                send_msg(wfd, M_PENALTY, b.d);
            }
        };
    }

    Sol build_child(const Task& tk, SearchState& Sx, XoInfo& xi, double& tCons, double& tRec, long long& evals) {
        double a = mono_now();
        Sol child;
        if (tk.op == OP_XO) {
            if (rng.uni() < xp.pDay) child = day_crossover(I, tk.p1, tk.p2, rng, xp, xi);
            else child = neighbourhood_crossover(I, tk.p1, tk.p2, rng, xp, pen0, xi);
        } else child = tk.p1;
        double b = mono_now(); tCons = b - a;
        Sx.init(I, child, tp.extraRoutes); Sx.pen = pen0;
        if (tk.op == OP_XO) reconcile(Sx, rng, xp, xi, &evals);
        else if (tk.op == OP_MUTATE) { xi.type = "mutation"; perturb_state(Sx, rng, RP.perturbStrength, &evals); }
        else xi.type = "improve";
        tRec = mono_now() - b;
        Sol out = Sx.to_sol(); out.normalize();
        return out;
    }

    void run_task(const Task& tk) {
        curTask = tk.id;
        double tStart = mono_now();
        if (RP.slowWorkerMs > 0 && wid == 0) {  // debug: unequal task durations
            double until = mono_now() + RP.slowWorkerMs / 1000.0;
            while (mono_now() < until && !stopNow(tk.endTime)) usleep(1000);
        }
        XoInfo xi; double tCons = 0, tRec = 0; long long extraEvals = 0;
        SearchState Sx;
        Sol pre = build_child(tk, Sx, xi, tCons, tRec, extraEvals);
        Eval preEv = evaluate(I, pre);
        TabuSearch ts(I, tp, rng);
        hooks(ts, tk.endTime);
        ts.load(pre, pen, pen0);
        double tTs0 = mono_now();
        long long restarts = 0, perturbs = 0;
        // best penalized solution of the task (returned when no feasible solution was found)
        Sol bestPen = pre; double bestPenVal = preEv.phi(pen0.scaled(10.0));
        if (tk.kind == K_OFFSPRING) {
            ts.run(tk.iters);
        } else {
            while (!stopNow(tk.endTime)) {
                long long lim = tk.restart ? std::max<long long>(1, RP.restartNoImp - (ts.iter - ts.lastImproveIter)) : (1LL << 40);
                ts.run(lim);
                if (stopNow(tk.endTime)) break;
                if (!tk.restart) {  // TS returned without stop: no admissible move (should not happen); perturb lightly
                    perturb_state(ts.S, rng, 0.05, &extraEvals); continue;
                }
                if (ts.iter - ts.lastImproveIter >= RP.restartNoImp) {
                    total.add(ts.stats); ts.stats = SearchStats();
                    Sol start;
                    if (rng.uni() < RP.perturbProb && (hasBest || ts.hasBestFeas)) {
                        SearchState P; P.init(I, hasBest ? best : ts.bestFeas, tp.extraRoutes); P.pen = ts.S.pen;
                        perturb_state(P, rng, RP.perturbStrength, &extraEvals);
                        start = P.to_sol(); ++perturbs;
                    } else {
                        start = tk.pool.empty() ? tk.p1 : tk.pool[rng.below((int)tk.pool.size())]; ++restarts;
                    }
                    Penalty keep = ts.S.pen;
                    long long it = ts.iter;
                    ts.load(start, keep, pen0); ts.iter = it; ts.lastImproveIter = it;
                }
            }
        }
        double tTs = mono_now() - tTs0;
        pen = ts.S.pen;  // worker-private penalty state persists across tasks
        total.add(ts.stats);
        Sol fin; bool finFeas = ts.hasBestFeas;
        if (finFeas) fin = ts.bestFeas;
        else {
            Sol cur = ts.S.to_sol(); double v = evaluate(I, cur).phi(pen0.scaled(10.0));
            fin = v < bestPenVal ? cur : bestPen;
        }
        fin.normalize();
        Eval finEv = evaluate(I, fin);
        double ret = std::numeric_limits<double>::quiet_NaN();
        if (!xi.inheritedArcs.empty()) ret = arc_retention(xi.inheritedArcs, make_sig(I, fin));
        WBuf b; b.put(wid); b.put(tk.id);
        b.put(tCons); b.put(tRec); b.put(tTs); b.put(mono_now() - tStart); b.put(st());
        pre.write(b); fin.write(b);
        b.str(xi.json()); b.str(ts.stats.json()); b.put(ret); b.put(restarts); b.put(perturbs); b.put(extraEvals);
        b.str(pen.json());
        if (tk.kind == K_LONG) b.str(total.json()); else b.str("null");
        if (hasBest && (!finFeas || bestCost < finEv.cost - 1e-9)) { b.put<int32_t>(1); best.write(b); } else b.put<int32_t>(0);
        const SearchStats& sst = tk.kind == K_LONG ? total : ts.stats;  // binary counters for aggregation
        b.put(sst.iterations); b.put(sst.evals + extraEvals);
        for (int k = 0; k < MV_COUNT; ++k) { b.put(sst.attempted[k]); b.put(sst.accepted[k]); }
        send_msg(wfd, M_RESULT, b.d);
    }

    void main_loop() {
        uint32_t type; std::string payload;
        while (recv_msg(rfd, type, payload)) {
            if (type == M_QUIT) break;
            if (type == M_TASK) run_task(Task::decode(payload));
        }
    }
};

// ------------------------------------------------------------------ coordinator
struct Indiv {
    uint64_t id; Sol sol; Eval ev; std::shared_ptr<Sig> sig; double score;  // score = reference-penalized value
};

struct WorkerSlot {
    pid_t pid = -1; int toW = -1, fromW = -1; bool alive = true, busy = false, finished = false;
    uint64_t task = 0; double dispatchT = 0, lastResultT = 0; long long tasksDone = 0;
    std::vector<std::shared_ptr<Sig>> archive; uint64_t p1 = 0, p2 = 0; double p1cost = INF, p2cost = INF; bool p1f = false, p2f = false;
    std::shared_ptr<Sig> snapCur, snapBest; bool snapCurFeas = false; int snapK = -1;
    struct rusage ru {}; bool reaped = false; int exitStatus = 0;
};

static std::atomic<int>* g_sigStop = nullptr;
inline void on_sigterm(int) { if (g_sigStop) g_sigStop->store(1); }

struct Coordinator {
    const Instance& I; const Config& C; const Bank& bank; RunParams RP;
    std::string outDir, runId;
    FILE* ev = nullptr; double lastFlush = 0;
    Shared* sh = nullptr;
    std::vector<WorkerSlot> ws;
    Rng rng;
    DistWeights dw; Penalty penRef;
    double procStart, searchStart = 0, endTime = 0;
    // incumbent
    bool hasBest = false; double bestCost = INF, bestDisc = NAN, bestRecv = NAN; Sol best; int bestWorker = -1;
    double bestReportedCost = INF;  // includes cost-only improvement events
    std::vector<double> targets; std::vector<double> targetHit; double firstFeasT = NAN;
    // population
    std::vector<Indiv> feas, infeas; uint64_t nextId = 1, nextTask = 1;
    std::map<std::pair<uint64_t, uint64_t>, double> dcache;
    long long nDispatched = 0, nResults = 0, nDup = 0, nNovel = 0, nAccepted = 0, nFeasReturns = 0, nImprovedOverParent = 0, nLateResults = 0;
    double sumCons = 0, sumRec = 0, sumTs = 0, sumWorkerTask = 0, sumComm = 0, sumIdle = 0, sumIntegrate = 0; long long nIdle = 0;
    SearchStats agg; long long extraEvalsTotal = 0, restartsTotal = 0, perturbsTotal = 0;
    std::vector<std::string> failures;
    std::map<int, int> snapCount; int lastDivK = 0;
    std::string lastDiversity = "null", status = "completed", termination = "time_limit";
    std::atomic<int> sigStop{0}; std::atomic<int> mainDone{0};

    Coordinator(const Instance& inst, const Config& c, const Bank& b, const RunParams& rp, double ps)
        : I(inst), C(c), bank(b), RP(rp), rng(mix_seed(rp.seed, 4242, 7)), procStart(ps) {
        outDir = C.s("out_dir"); runId = C.s("run_id");
        dw = DistWeights{C.d("div.w_pattern"), C.d("div.w_group"), C.d("div.w_arc")};
        penRef = Penalty::initial(I).scaled(10.0);
        targets = C.dlist("targets_rel");
        targetHit.assign(targets.size(), NAN);
    }

    double T() const { return mono_now() - searchStart; }
    void log(const std::string& type, const std::string& fieldsIn) {
        if (!ev) return;
        // callers pass a JSON object; its members are merged into the event line
        std::string fields = (!fieldsIn.empty() && fieldsIn.front() == '{') ? fieldsIn.substr(1, fieldsIn.size() - 2) : fieldsIn;
        fprintf(ev, "{\"ev\":%s,\"t\":%s,\"wall\":%s%s%s}\n", jstr(type).c_str(), jnum(searchStart > 0 ? T() : -1.0).c_str(),
                jnum(wall_now(), 15).c_str(), fields.empty() ? "" : ",", fields.c_str());
        double now = mono_now();
        if (now - lastFlush > 1.0) { fflush(ev); lastFlush = now; }
    }

    double dist(const Indiv& a, const Indiv& b) {
        auto key = std::make_pair(std::min(a.id, b.id), std::max(a.id, b.id));
        auto it = dcache.find(key);
        if (it != dcache.end()) return it->second;
        double d = sol_distance(I, *a.sig, *b.sig, dw).total;
        dcache[key] = d; return d;
    }

    // ---------------------------------------------------- incumbent tracking
    void consider_best(const Sol& s, double cost, double disc, int w, const std::string& via) {
        Eval e = evaluate(I, s);
        if (!e.feasible()) { log("warning", JObj().str("msg", "worker reported infeasible best").i("worker", w).done()); return; }
        if (std::fabs(e.cost - cost) > 1e-6 * std::max(1.0, cost)) log("warning", JObj().str("msg", "cost mismatch").num("reported", cost).num("recomputed", e.cost).done());
        note_cost(e.cost, disc);
        if (!hasBest || e.cost < bestCost - 1e-9) {
            hasBest = true; bestCost = e.cost; best = s; bestDisc = disc; bestRecv = T(); bestWorker = w;
            log("incumbent", JObj().num("cost", e.cost, 12).num("discovery_t", disc).num("receipt_t", bestRecv).i("worker", w).str("via", via).done());
        }
    }
    void note_cost(double cost, double disc) {
        if (cost < bestReportedCost - 1e-9) bestReportedCost = cost;
        if (std::isnan(firstFeasT) || disc < firstFeasT) firstFeasT = disc;
        double ref = C.d("reference_value");
        if (std::isfinite(ref))
            for (size_t k = 0; k < targets.size(); ++k)
                if (cost <= ref * (1 + targets[k]) + 1e-9 && (std::isnan(targetHit[k]) || disc < targetHit[k])) targetHit[k] = disc;
    }

    // ---------------------------------------------------- population (C/D)
    void biased_remove() {
        int N = (int)feas.size();
        std::vector<int> byCost(N); std::iota(byCost.begin(), byCost.end(), 0);
        std::sort(byCost.begin(), byCost.end(), [&](int a, int b) { return feas[a].ev.cost < feas[b].ev.cost; });
        std::vector<double> fitRank(N), dc(N);
        for (int r = 0; r < N; ++r) fitRank[byCost[r]] = N > 1 ? (double)r / (N - 1) : 0;
        int nClose = (int)C.i("pop.n_close");
        for (int a = 0; a < N; ++a) {
            std::vector<double> ds;
            for (int b = 0; b < N; ++b) if (a != b) ds.push_back(dist(feas[a], feas[b]));
            std::sort(ds.begin(), ds.end());
            int k = std::min<int>(nClose, (int)ds.size()); double s = 0; for (int x = 0; x < k; ++x) s += ds[x];
            dc[a] = k ? s / k : 0;
        }
        std::vector<int> byDiv(N); std::iota(byDiv.begin(), byDiv.end(), 0);
        std::sort(byDiv.begin(), byDiv.end(), [&](int a, int b) { return dc[a] > dc[b]; });
        std::vector<double> divRank(N);
        for (int r = 0; r < N; ++r) divRank[byDiv[r]] = N > 1 ? (double)r / (N - 1) : 0;
        int nElite = (int)C.i("pop.n_elite");
        double wdiv = 1.0 - (double)nElite / N;
        int worst = -1; double wv = -INF;
        for (int r = nElite; r < N; ++r) {  // elite protection: the nElite best by cost are never removed
            int a = byCost[r]; double bf = fitRank[a] + wdiv * divRank[a];
            if (bf > wv) { wv = bf; worst = a; }
        }
        if (worst >= 0) feas.erase(feas.begin() + worst);
    }
    // returns: 0 discarded duplicate, 1 replaced similar, 2 added
    int insert(Indiv ind) {
        auto& pool = ind.ev.feasible() ? feas : infeas;
        double eps = C.d("pop.dup_eps");
        for (auto& m : pool) {
            if (dist(m, ind) < eps) {
                bool better = ind.ev.feasible() ? ind.ev.cost < m.ev.cost - 1e-9 : ind.score < m.score - 1e-9;
                if (better) { m = std::move(ind); return 1; }
                return 0;
            }
        }
        pool.push_back(std::move(ind));
        if (pool.size() > 0 && &pool == &feas && (int)feas.size() > (int)C.i("pop.size")) biased_remove();
        if (&pool == &infeas && (int)infeas.size() > (int)C.i("pop.infeasible_cap")) {
            int w = 0; for (int a = 1; a < (int)infeas.size(); ++a) if (infeas[a].score > infeas[w].score) w = a;
            infeas.erase(infeas.begin() + w);
        }
        return 2;
    }
    Indiv make_indiv(const Sol& s) {
        Indiv ind; ind.id = nextId++; ind.sol = s; ind.sol.normalize(); ind.ev = evaluate(I, ind.sol);
        ind.sig = std::make_shared<Sig>(make_sig(I, ind.sol)); ind.score = ind.ev.phi(penRef);
        return ind;
    }
    bool busy_parent(uint64_t id) const { for (auto& w : ws) if (w.busy && w.p1 == id) return true; return false; }
    const Indiv* select_p1() {
        std::vector<const Indiv*> cand;
        if (feas.size() >= 2) for (auto& f : feas) cand.push_back(&f);
        else { for (auto& f : feas) cand.push_back(&f); for (auto& f : infeas) cand.push_back(&f); }
        if (cand.empty()) return nullptr;
        auto qual = [](const Indiv* a) { return a->ev.feasible() ? a->ev.cost : a->score; };
        bool sep = C.b("pop.active_separation");
        const Indiv* bestc = nullptr;
        for (int attempt = 0; attempt < 4; ++attempt) {  // never leave a worker idle: at most 4 attempts
            const Indiv* a = cand[rng.below((int)cand.size())]; const Indiv* b = cand[rng.below((int)cand.size())];
            const Indiv* w = (qual(a) <= qual(b) && (a->ev.feasible() || !b->ev.feasible())) ? a : b;
            bestc = w;
            if (!sep || !busy_parent(w->id)) break;
        }
        return bestc;
    }
    const Indiv* select_p2(const Indiv* p1) {
        std::vector<const Indiv*> cand;
        for (auto& f : feas) if (f.id != p1->id) cand.push_back(&f);
        if (cand.size() < 2) for (auto& f : infeas) if (f.id != p1->id) cand.push_back(&f);
        if (cand.empty()) return nullptr;
        std::vector<double> q; for (auto* c : cand) q.push_back(c->ev.feasible() ? c->ev.cost : c->score);
        double qmin = *std::min_element(q.begin(), q.end()), qmax = *std::max_element(q.begin(), q.end());
        int k = std::min<int>((int)C.i("pop.p2_candidates"), (int)cand.size());
        const Indiv* bestc = nullptr; double bv = -INF; double wgt = C.d("pop.p2_dist_weight");
        for (int a = 0; a < k; ++a) {
            int i = rng.below((int)cand.size());
            double qn = qmax > qmin ? 1.0 - (q[i] - qmin) / (qmax - qmin) : 1.0;
            double v = qn + wgt * dist(*p1, *cand[i]);
            if (v > bv) { bv = v; bestc = cand[i]; }
        }
        return bestc;
    }

    // ---------------------------------------------------- dispatch
    void dispatch(int w, Task& tk) {
        tk.id = nextTask++; tk.endTime = endTime;
        tk.seed = mix_seed(RP.seed, tk.id, 31);
        double a = mono_now();
        std::string enc = tk.encode();
        bool ok = send_msg(ws[w].toW, M_TASK, enc);
        sumComm += mono_now() - a;
        if (!ok) { mark_dead(w, "dispatch write failed"); return; }
        if (ws[w].lastResultT > 0) { sumIdle += T() - ws[w].lastResultT; ++nIdle; }
        ws[w].busy = true; ws[w].task = tk.id; ws[w].dispatchT = T(); ++nDispatched;
        ws[w].p1 = tk.p1id; ws[w].p2 = tk.p2id;
        log("task_dispatch", JObj().i("worker", w).i("task", (long long)tk.id).i("kind", tk.kind).i("op", tk.op)
                                 .i("p1", (long long)tk.p1id).i("p2", (long long)tk.p2id).i("bytes", (long long)enc.size()).done());
    }
    void dispatch_offspring(int w) {
        if (mono_now() >= endTime || sh->stop.load()) return;
        Task tk; tk.kind = K_OFFSPRING; tk.iters = RP.taskIters;
        const Indiv* p1 = select_p1();
        if (!p1) return;
        tk.p1 = p1->sol; tk.p1id = p1->id;
        ws[w].p1cost = p1->ev.feasible() ? p1->ev.cost : INF; ws[w].p1f = p1->ev.feasible();
        ws[w].p2cost = INF; ws[w].p2f = false;
        if (RP.method == "D") {
            const Indiv* p2 = select_p2(p1);
            if (p2) { tk.op = OP_XO; tk.p2 = p2->sol; tk.p2id = p2->id; ws[w].p2cost = p2->ev.feasible() ? p2->ev.cost : INF; ws[w].p2f = p2->ev.feasible(); }
            else tk.op = OP_MUTATE;
        } else tk.op = OP_MUTATE;
        ws[w].archive.clear();  // fixed reference archive for novelty = population at dispatch time
        for (auto& f : feas) ws[w].archive.push_back(f.sig);
        for (auto& f : infeas) ws[w].archive.push_back(f.sig);
        dispatch(w, tk);
    }

    void mark_dead(int w, const std::string& why) {
        if (!ws[w].alive) return;
        ws[w].alive = false; ws[w].busy = false;
        failures.push_back(JObj().i("worker", w).str("reason", why).num("t", T()).done());
        log("worker_failure", JObj().i("worker", w).str("reason", why).done());
    }

    // ---------------------------------------------------- message handling
    void handle(int w, uint32_t type, const std::string& payload) {
        RBuf r(payload);
        if (type == M_IMPROVE) {
            int wid = r.get<int>(); uint64_t task = r.get<uint64_t>(); double disc = r.get<double>(), cost = r.get<double>(); int full = r.get<int32_t>();
            log("improvement", JObj().i("worker", wid).i("task", (long long)task).num("cost", cost, 12).num("discovery_t", disc).num("receipt_t", T()).b("full_solution", full).done());
            if (full) consider_best(Sol::read(r), cost, disc, wid, "improvement");
            else note_cost(cost, disc);
        } else if (type == M_SNAPSHOT) {
            int wid = r.get<int>(); int k = r.get<int32_t>(); double s = r.get<double>(); uint64_t task = r.get<uint64_t>();
            Sol cur = Sol::read(r); int feasCur = r.get<int32_t>(); double curCost = r.get<double>(); int hb = r.get<int32_t>();
            ws[wid].snapCur = std::make_shared<Sig>(make_sig(I, cur)); ws[wid].snapCurFeas = feasCur; ws[wid].snapK = k;
            ws[wid].snapBest = hb ? std::make_shared<Sig>(make_sig(I, Sol::read(r))) : nullptr;
            log("snapshot", JObj().i("worker", wid).i("checkpoint", k).num("sample_t", s).i("task", (long long)task).b("current_feasible", feasCur)
                                .num("current_cost", curCost, 10).b("has_worker_best", hb).done());
            snapCount[k]++;
            int alive = 0; for (auto& x : ws) alive += x.alive;
            if (snapCount[k] >= alive) diversity_checkpoint(k);
        } else if (type == M_PENALTY) {
            int wid = r.get<int>(); double s = r.get<double>(); uint64_t task = r.get<uint64_t>(); long long it = r.get<long long>();
            double v[11]; for (double& x : v) x = r.get<double>();
            log("penalty", JObj().i("worker", wid).num("sample_t", s).i("task", (long long)task).i("iter", it)
                               .raw("lambda", JObj().num("P", v[0]).num("Q", v[1]).num("T", v[2]).num("D", v[3]).num("K", v[4]).done())
                               .raw("violation", JObj().num("VP", v[5]).num("VQ", v[6]).num("VT", v[7]).num("VD", v[8]).num("VK", v[9]).done())
                               .num("distance", v[10], 10).done());
        } else if (type == M_RESULT) {
            double a = mono_now();
            handle_result(w, r);
            sumIntegrate += mono_now() - a;
        }
    }

    void handle_result(int w, RBuf& r) {
        int wid = r.get<int>(); uint64_t task = r.get<uint64_t>();
        double tCons = r.get<double>(), tRec = r.get<double>(), tTs = r.get<double>(), tTask = r.get<double>(), sEnd = r.get<double>();
        Sol pre = Sol::read(r), fin = Sol::read(r);
        std::string xo = r.str(), stj = r.str(); double ret = r.get<double>();
        long long restarts = r.get<long long>(), perturbs = r.get<long long>(), extraEv = r.get<long long>();
        std::string penj = r.str(), totj = r.str(); int hb = r.get<int32_t>();
        Sol wbest; if (hb) wbest = Sol::read(r);
        { SearchStats ss; ss.iterations = r.get<long long>(); ss.evals = r.get<long long>();
          for (int k = 0; k < MV_COUNT; ++k) { ss.attempted[k] = r.get<long long>(); ss.accepted[k] = r.get<long long>(); }
          agg.add(ss); }
        (void)wid;
        ++nResults; ws[w].busy = false; ws[w].lastResultT = T(); ws[w].tasksDone++;
        sumCons += tCons; sumRec += tRec; sumTs += tTs; sumWorkerTask += tTask;
        restartsTotal += restarts; perturbsTotal += perturbs; extraEvalsTotal += extraEv;
        bool late = mono_now() >= endTime;
        if (late) ++nLateResults;
        Eval preEv = evaluate(I, pre), finEv = evaluate(I, fin);
        if (finEv.feasible()) { ++nFeasReturns; consider_best(fin, finEv.cost, sEnd, w, "result"); }
        if (hb) { Eval e = evaluate(I, wbest); if (e.feasible()) consider_best(wbest, e.cost, sEnd, w, "result_worker_best"); }
        JObj o;
        o.i("worker", w).i("task", (long long)task).num("t_construct", tCons, 6).num("t_reconcile", tRec, 6).num("t_ts", tTs, 6)
            .num("t_task_worker", tTask, 6).num("t_round_trip", T() - ws[w].dispatchT, 6).raw("pre_ts", preEv.json()).raw("final", finEv.json())
            .raw("xo", xo).raw("search", stj).raw("inherited_arc_retention", jnum(ret, 6)).raw("worker_lambda", penj)
            .i("restarts", restarts).i("perturbations", perturbs).b("after_deadline", late);
        bool population = (RP.method == "C" || RP.method == "D");
        if (population) {
            Indiv preI = make_indiv(pre), finI = make_indiv(fin);
            double novPre = INF, novPost = INF;
            for (auto& s : ws[w].archive) {
                novPre = std::min(novPre, sol_distance(I, *preI.sig, *s, dw).total);
                novPost = std::min(novPost, sol_distance(I, *finI.sig, *s, dw).total);
            }
            double bp = std::min(ws[w].p1f ? ws[w].p1cost : INF, ws[w].p2f ? ws[w].p2cost : INF);
            double impr = (finEv.feasible() && std::isfinite(bp)) ? bp - finEv.cost : NAN;
            if (std::isfinite(impr) && impr > 1e-9) ++nImprovedOverParent;
            bool novel = std::isfinite(novPost) && novPost >= C.d("div.novel_threshold");
            if (novel) ++nNovel;
            int res = late ? -1 : insert(std::move(finI));
            if (res == 0) ++nDup; else if (res > 0) ++nAccepted;
            o.raw("novelty_pre", jnum(novPre, 6)).raw("novelty_post", jnum(novPost, 6)).b("novel", novel)
                .raw("improvement_over_better_feasible_parent", jnum(impr, 10)).i("population_insert", res)
                .i("feasible_pop", (long long)feas.size()).i("infeasible_pop", (long long)infeas.size())
                .i("p1", (long long)ws[w].p1).i("p2", (long long)ws[w].p2);
        }
        if (totj != "null") o.raw("search_total", totj);
        log("task_result", o.done());
        if (population && !late) dispatch_offspring(w);
        if (!population) ws[w].finished = true;
    }

    void diversity_checkpoint(int k) {
        if (k <= lastDivK) return;
        lastDivK = k;
        std::vector<std::shared_ptr<Sig>> cur, bst; int curFeas = 0, alive = 0;
        for (auto& x : ws) {
            if (!x.alive || x.snapK != k) continue;
            ++alive;
            if (x.snapCur) { cur.push_back(x.snapCur); curFeas += x.snapCurFeas; }
            if (x.snapBest) bst.push_back(x.snapBest);
        }
        auto pw = [&](const std::vector<std::shared_ptr<Sig>>& v) {
            std::vector<Sig> s; for (auto& p : v) s.push_back(*p);
            return pairwise_stats_json(I, s, dw);
        };
        std::string popDiv = "null";
        if (RP.method == "C" || RP.method == "D") { std::vector<Sig> s; for (auto& f : feas) s.push_back(*f.sig); popDiv = pairwise_stats_json(I, s, dw); }
        lastDiversity = JObj().i("checkpoint", k).num("nominal_t", k * RP.snapshotInterval).i("workers_sampled", alive)
                            .i("current_feasible", curFeas).raw("current_state", pw(cur)).i("workers_with_best", (long long)bst.size())
                            .raw("worker_best_feasible", pw(bst)).raw("population_feasible", popDiv)
                            .i("population_size", (long long)feas.size()).done();
        log("diversity", lastDiversity);
    }

    // ---------------------------------------------------- run
    int run() {
        signal(SIGPIPE, SIG_IGN);
        std::string evPath = outDir + "/events.jsonl";
        ev = fopen(evPath.c_str(), "a");
        if (!ev) { fprintf(stderr, "cannot open %s\n", evPath.c_str()); return 2; }
        atomic_write(outDir + "/run_status.json", JObj().str("status", "running").str("run_id", runId).num("start_wall", wall_now(), 15).done());
        sh = (Shared*)mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
        new (&sh->stop) std::atomic<int>(0);
        int W = RP.W;
        ws.assign(W, WorkerSlot());
        // ---- fork workers (no threads exist yet)
        for (int w = 0; w < W; ++w) {
            int a[2], b[2];
            if (pipe(a) || pipe(b)) { perror("pipe"); return 2; }
            fflush(nullptr);
            pid_t pid = fork();
            if (pid < 0) { perror("fork"); return 2; }
            if (pid == 0) {
                close(a[1]); close(b[0]);
                for (int k = 0; k < w; ++k) { close(ws[k].toW); close(ws[k].fromW); }
                if (ev) { fclose(ev); ev = nullptr; }
                signal(SIGTERM, SIG_DFL);
                Worker wk(I, C, RP, w, a[0], b[1], sh);
                wk.main_loop();
                _exit(0);
            }
            close(a[0]); close(b[1]);
            ws[w].pid = pid; ws[w].toW = a[1]; ws[w].fromW = b[0];
        }
        g_sigStop = &sigStop;
        signal(SIGTERM, on_sigterm); signal(SIGINT, on_sigterm);
        searchStart = mono_now(); sh->runStart = searchStart;
        endTime = searchStart + RP.timeLimit;
        double dl = C.d("deadline_unix");
        if (dl > 0) {  // global campaign deadline (wall clock) -> monotonic end time, keeping time for shutdown
            double lim = mono_now() + (dl - wall_now()) - RP.grace - 2.0;
            if (lim < endTime) { endTime = lim; termination = "campaign_deadline"; }
        }
        log("run_start", JObj().str("run_id", runId).str("method", RP.method).i("workers", W).num("time_limit", RP.timeLimit)
                             .num("init_s", searchStart - procStart, 6).num("end_t", endTime - searchStart).done());
        // ---- watchdog thread: hard kill if the cooperative shutdown does not complete
        double hardKill = endTime + RP.grace + 5.0;
        std::thread wd([this, hardKill]() {
            while (!mainDone.load()) {
                if (mono_now() > hardKill) {
                    for (auto& x : ws) if (x.pid > 0) kill(x.pid, SIGKILL);
                    fprintf(stderr, "[watchdog] hard deadline exceeded, workers killed\n");
                    return;
                }
                usleep(100000);
            }
        });
        // ---- initial tasks
        int S = (int)bank.seeds.size();
        if (RP.method == "A" || RP.method == "B" || RP.method == "E") {
            for (int w = 0; w < W; ++w) {
                Task tk; tk.kind = K_LONG; tk.restart = RP.method == "B";
                tk.p1 = bank.seeds[w % S]; tk.p1id = 1000000 + (w % S);
                if (RP.method == "B") tk.pool = bank.seeds;
                if (RP.method == "E") { tk.op = OP_XO; tk.p2 = bank.seeds[(w + W) % S == w % S ? (w + 1) % S : (w + W) % S]; tk.p2id = 1000000 + ((w + W) % S); }
                dispatch(w, tk);
            }
        } else {
            for (int k = 0; k < S; ++k) {
                Indiv ind = make_indiv(bank.seeds[k]);
                if (ind.ev.feasible()) consider_best(ind.sol, ind.ev.cost, 0.0, -1, "seed");
                insert(std::move(ind));
            }
            log("population_init", JObj().i("feasible", (long long)feas.size()).i("infeasible", (long long)infeas.size()).done());
            for (int w = 0; w < W; ++w) dispatch_offspring(w);
        }
        // ---- event loop
        auto pump = [&](int timeoutMs) {
            std::vector<pollfd> pf; std::vector<int> map;
            for (int w = 0; w < W; ++w) if (ws[w].alive) { pf.push_back({ws[w].fromW, POLLIN, 0}); map.push_back(w); }
            if (pf.empty()) return false;
            int rc = poll(pf.data(), pf.size(), timeoutMs);
            if (rc <= 0) return true;
            for (size_t k = 0; k < pf.size(); ++k) {
                if (!(pf[k].revents & (POLLIN | POLLHUP | POLLERR))) continue;
                int w = map[k]; uint32_t type; std::string payload;
                if (!recv_msg(ws[w].fromW, type, payload)) { mark_dead(w, "pipe closed (worker exited or crashed)"); continue; }
                try { handle(w, type, payload); } catch (std::exception& e) { log("error", JObj().str("msg", e.what()).i("worker", w).done()); }
            }
            return true;
        };
        while (mono_now() < endTime) {
            if (sigStop.load()) { termination = "signal"; status = "interrupted"; break; }
            int ms = (int)std::max(1.0, std::min(50.0, (endTime - mono_now()) * 1000));
            if (!pump(ms)) { status = "failed"; termination = "all_workers_dead"; break; }
            // population methods: refill any idle live worker (e.g. if a dispatch was skipped)
            if (RP.method == "C" || RP.method == "D")
                for (int w = 0; w < W; ++w) if (ws[w].alive && !ws[w].busy) dispatch_offspring(w);
        }
        // ---- cooperative shutdown
        double shutdownStart = mono_now();
        sh->stop.store(1);
        log("shutdown_begin", JObj().num("deadline_t", endTime - searchStart).done());
        double graceEnd = mono_now() + RP.grace;
        while (mono_now() < graceEnd) {
            bool waiting = false;
            for (auto& x : ws) if (x.alive && (x.busy)) waiting = true;
            if (!waiting) break;
            pump(20);
        }
        for (int w = 0; w < W; ++w) if (ws[w].alive) send_msg(ws[w].toW, M_QUIT, "");
        // reap
        double reapEnd = mono_now() + 1.0;
        int killed = 0;
        while (true) {
            bool all = true;
            for (auto& x : ws) {
                if (x.reaped) continue;
                int stt; struct rusage ru;
                pid_t p = wait4(x.pid, &stt, WNOHANG, &ru);
                if (p == x.pid) { x.reaped = true; x.ru = ru; x.exitStatus = stt; if (WIFSIGNALED(stt) && x.alive) mark_dead((int)(&x - &ws[0]), "terminated by signal " + std::to_string(WTERMSIG(stt))); }
                else all = false;
            }
            if (all) break;
            if (mono_now() > reapEnd) {
                for (auto& x : ws) if (!x.reaped) { kill(x.pid, SIGKILL); ++killed; int stt; struct rusage ru; wait4(x.pid, &stt, 0, &ru); x.reaped = true; x.ru = ru; x.exitStatus = stt; }
                break;
            }
            usleep(2000);
        }
        mainDone.store(1); wd.join();
        for (auto& x : ws) { close(x.toW); close(x.fromW); }
        double shutdownT = mono_now() - shutdownStart;
        if (killed) log("forced_kill", JObj().i("workers_killed", killed).done());
        return finalize(shutdownT, killed);
    }

    int finalize(double shutdownT, int killed) {
        double procEnd = mono_now();
        struct rusage self; getrusage(RUSAGE_SELF, &self);
        double cu = self.ru_utime.tv_sec + self.ru_utime.tv_usec * 1e-6, cs = self.ru_stime.tv_sec + self.ru_stime.tv_usec * 1e-6;
        double wu = 0, wsy = 0; long long wmax = 0;
        std::vector<std::string> perW;
        for (size_t k = 0; k < ws.size(); ++k) {
            auto& x = ws[k];
            double u = x.ru.ru_utime.tv_sec + x.ru.ru_utime.tv_usec * 1e-6, s = x.ru.ru_stime.tv_sec + x.ru.ru_stime.tv_usec * 1e-6;
            wu += u; wsy += s; wmax = std::max<long long>(wmax, x.ru.ru_maxrss);
            perW.push_back(JObj().i("worker", (long long)k).num("user_s", u, 6).num("sys_s", s, 6).i("maxrss_bytes", x.ru.ru_maxrss)
                               .i("tasks", x.tasksDone).b("alive", x.alive).i("exit_status", x.exitStatus).done());
        }
        if (!failures.empty() && status == "completed") status = "completed_with_worker_failures";
        // final validation of the incumbent
        std::string solFile = "null", valid = "null";
        if (hasBest) {
            Eval e = evaluate(I, best);
            valid = e.json();
            std::string path = outDir + "/best_solution.json";
            std::string extra = JObj().str("run_id", runId).str("method", RP.method).num("discovery_t", bestDisc).done();
            atomic_write(path, solution_json(I, best, extra.substr(1, extra.size() - 2)));
            solFile = jstr("best_solution.json");
        }
        double ref = C.d("reference_value");
        std::vector<std::string> tg;
        for (size_t k = 0; k < targets.size(); ++k) {
            bool hit = !std::isnan(targetHit[k]);
            tg.push_back(JObj().num("rel", targets[k]).raw("target", std::isfinite(ref) ? jnum(ref * (1 + targets[k]), 12) : "null")
                             .raw("hit_t", hit ? jnum(targetHit[k]) : "null").b("censored", !hit)
                             .raw("censor_t", hit ? "null" : jnum(endTime - searchStart)).done());
        }
        double nT = std::max<long long>(1, nResults);
        std::string summary = JObj()
            .str("schema_version", "pvrptw-run-summary/1").str("run_id", runId).str("campaign_id", C.s("campaign_id"))
            .str("instance", I.name).str("instance_sha256", I.sha256).str("method", RP.method).i("workers", RP.W)
            .str("seed", std::to_string(RP.seed)).str("bank_seed", std::to_string(bank.seed)).str("bank_file", C.s("bank_file"))
            .str("config_hash", C.hash()).str("source_revision", PV_SOURCE_REV).str("build_flags", PV_BUILD_FLAGS)
            .str("compiler", __VERSION__).raw("config", C.dump())
            .raw("reference_value", jnum(ref, 12)).str("reference_category", C.s("reference_category"))
            .str("status", status).str("termination_reason", termination)
            .raw("best_feasible", JObj().b("found", hasBest).raw("cost", hasBest ? jnum(bestCost, 12) : "null")
                                      .raw("gap_pct", hasBest && std::isfinite(ref) ? jnum(100 * (bestCost - ref) / ref, 8) : "null")
                                      .raw("discovery_t", hasBest ? jnum(bestDisc) : "null").raw("receipt_t", hasBest ? jnum(bestRecv) : "null")
                                      .i("worker", bestWorker).raw("internal_validation", valid).raw("solution_file", solFile).done())
            .raw("best_reported_cost", std::isfinite(bestReportedCost) ? jnum(bestReportedCost, 12) : "null")
            .raw("time_to_first_feasible", JObj().raw("t", std::isnan(firstFeasT) ? "null" : jnum(firstFeasT)).b("censored", std::isnan(firstFeasT)).done())
            .raw("targets", jarr_raw(tg))
            .raw("timing", JObj().str("clock", "steady_clock (monotonic, system-wide); t=0 at search start").str("units", "seconds")
                               .num("bank_generation_s_charged", bank.genTime, 6).num("init_s", searchStart - procStart, 6)
                               .num("search_wall_s", endTime - searchStart, 6).num("shutdown_s", shutdownT, 6)
                               .num("process_wall_s", procEnd - procStart, 6).num("end_to_end_charged_s", procEnd - procStart + bank.genTime, 6).done())
            .raw("cpu", JObj().num("coordinator_user_s", cu, 6).num("coordinator_sys_s", cs, 6).num("workers_user_s", wu, 6).num("workers_sys_s", wsy, 6)
                            .num("aggregate_cpu_s", cu + cs + wu + wsy, 6).raw("per_worker", jarr_raw(perW)).done())
            .raw("memory", JObj().i("coordinator_maxrss_bytes", self.ru_maxrss).i("worker_maxrss_max_bytes", wmax)
                               .str("semantics", "getrusage ru_maxrss (macOS: bytes), peak resident set per process; workers via wait4").done())
            .raw("tasks", JObj().i("dispatched", nDispatched).i("results", nResults).i("late_results", nLateResults)
                              .num("mean_t_construct", sumCons / nT, 6).num("mean_t_reconcile", sumRec / nT, 6).num("mean_t_ts", sumTs / nT, 6)
                              .num("mean_t_task_worker", sumWorkerTask / nT, 6).num("total_t_dispatch_comm", sumComm, 6)
                              .num("mean_worker_idle_between_tasks", nIdle ? sumIdle / nIdle : 0.0, 6).num("total_t_integrate", sumIntegrate, 6)
                              .i("restarts", restartsTotal).i("perturbations", perturbsTotal).i("extra_evaluations", extraEvalsTotal).done())
            .raw("population", JObj().i("feasible", (long long)feas.size()).i("infeasible", (long long)infeas.size()).i("accepted", nAccepted)
                                   .i("duplicates", nDup).i("novel_returns", nNovel).i("feasible_returns", nFeasReturns)
                                   .i("improved_over_better_parent", nImprovedOverParent).done())
            .raw("search_aggregate", agg.json())
            .raw("last_diversity", lastDiversity)
            .raw("worker_failures", jarr_raw(failures)).i("workers_force_killed", killed).done();
        atomic_write(outDir + "/run_summary.json", summary);
        log("run_end", JObj().str("status", status).raw("best_cost", hasBest ? jnum(bestCost, 12) : "null").done());
        fflush(ev); fsync(fileno(ev)); fclose(ev); ev = nullptr;
        atomic_write(outDir + "/run_status.json", JObj().str("status", status).str("run_id", runId).num("end_wall", wall_now(), 15).done());
        return 0;
    }
};

}  // namespace pv
