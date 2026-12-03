// unit_tests.cpp - unit / property tests for the solver core (algorithms/solver). Usage: pvtests <path-to-a-real-instance>
#include <unistd.h>
#include "parallel.hpp"

using namespace pv;

static int fails = 0, checks = 0;
#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        ++checks;                                                                 \
        if (!(cond)) { ++fails; fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, msg); } \
    } while (0)
static bool near(double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(a) + std::fabs(b)); }

static std::string tmpfile_with(const std::string& content) {
    char path[] = "/tmp/pvtest_XXXXXX";
    int fd = mkstemp(path);
    write(fd, content.data(), content.size()); close(fd);
    return path;
}

// tiny instance: depot (0,0) [0,1000]; c1 (3,4) svc 2 q 3 TW [10,20]; c2 (6,8) svc 1 q 4 TW [0,15]; c3 (0,5) svc 0 q 1 TW [0,1000]
// t=4 days; c1 allowed {day1+day3, day2+day4}; c2 allowed {day1},{day2},{day3},{day4}; c3 every day.
static Instance tiny(double D = 20, double Q = 5) {
    std::ostringstream o;
    o << "5 2 3 4\n";
    for (int d = 0; d < 4; ++d) o << D << " " << Q << "\n";
    o << "0 0 0 0 0 0 0 0 1000\n";
    o << "1 3 4 2 3 2 2 10 5 10 20\n";   // codes 10=1010 (days1,3) 5=0101 (days2,4)
    o << "2 6 8 1 4 1 4 8 4 2 1 0 15\n"; // codes 8,4,2,1 = day1..day4
    o << "3 0 5 0 1 4 1 15 0 1000\n";
    Instance I; I.load(tmpfile_with(o.str())); I.build_neighbours(12);
    return I;
}

static Sol random_sol(const Instance& I, Rng& rng, double dropProb = 0.05) {
    Sol s(I.t);
    for (int d = 0; d < I.t; ++d) s.r[d].resize(I.m + 1);
    for (int u = 1; u <= I.n; ++u) {
        uint32_t p = I.patterns[u][rng.below((int)I.patterns[u].size())];
        for (int d = 0; d < I.t; ++d) {
            bool v = p >> d & 1;
            if (rng.uni() < dropProb) v = !v;  // deliberately create pattern violations
            if (v) s.r[d][rng.below(I.m + 1)].push_back(u);
        }
    }
    for (auto& day : s.r) for (auto& rt : day) rng.shuffle(rt);
    return s;
}

int main(int argc, char** argv) {
    // ---------------- sha256 known vector
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256(abc)");
    // ---------------- pattern code parsing (day 1 = left-most bit)
    CHECK(Instance::code_to_mask(10, 5) == ((1u << 1) | (1u << 3)), "code 10 in 5 days -> days 2,4");
    CHECK(Instance::code_to_mask(8, 4) == 1u, "code 8 in 4 days -> day 1");
    CHECK(Instance::code_to_mask(1, 4) == 8u, "code 1 in 4 days -> day 4");
    CHECK(Instance::code_to_mask(15, 4) == 15u, "code 15 -> all days");
    {
        Instance I = tiny();
        CHECK(I.patterns[1].size() == 2 && I.patterns[1][0] == ((1u << 0) | (1u << 2)) && I.patterns[1][1] == ((1u << 1) | (1u << 3)), "tiny patterns c1");
        // ---------------- schedule propagation, waiting, lateness, depot return, duration with delayed departure
        RouteStats st = eval_route(I, 0, {1, 2});
        CHECK(near(st.dist, 5 + 5 + 10), "dist");
        CHECK(near(st.W, 5), "waiting at c1 = 5");
        CHECK(near(st.lateCust, 2), "lateness at c2 = 17-15");
        CHECK(near(st.R, 28), "return time");
        CHECK(near(st.depart, 5) && near(st.duration, 23), "departure delayed by min(W,F)=5 -> duration 23");
        CHECK(near(st.durExcess, 3), "duration excess vs D=20");
        RouteStats st2 = eval_route(I, 0, {2, 1});  // c2 at 10 (ok), c1 arrive 16 -> ok, return 18+5=23
        CHECK(near(st2.late(), 0) && near(st2.R, 23) && near(st2.duration, 23) && near(st2.durExcess, 3), "route 2,1");
        Instance I2 = tiny(1000, 5);
        RouteStats st3 = eval_route(I2, 0, {1, 2, 3});
        CHECK(near(st3.load, 8), "load");
        Sol s(4); s.r[0] = {{1, 2, 3}}; s.r[2] = {{1}, {3}}; s.r[1] = {{3}}; s.r[3] = {{3}};
        Eval e = evaluate(I2, s);
        CHECK(near(e.VQ, 3), "capacity excess 8-5");
        CHECK(e.VP == 0 && e.VK == 0, "patterns ok, fleet ok (2 routes on day 3 = m)");
        // ---------------- pattern distance: missing, excess, illegal combination
        CHECK(I.pattern_dist(1, 1u) == 1, "missing visit");
        CHECK(I.pattern_dist(1, (1u << 0) | (1u << 1)) == 2, "illegal combination days 1+2");
        CHECK(I.pattern_dist(1, (1u << 0) | (1u << 2) | (1u << 3)) == 1, "excess visit");
        CHECK(I.pattern_dist(2, 0) == 1 && I.pattern_dist(2, 3u) == 1, "single-visit customer");
        // ---------------- fleet excess and same-day duplicates
        Sol s2 = s; s2.r[1] = {{3}, {2}, {1}};
        Eval e2 = evaluate(I2, s2);
        CHECK(e2.VK == 1, "3 routes on a day with m=2");
        Sol s3 = s; s3.r[0].push_back({3});
        CHECK(!evaluate(I2, s3).invariantsOk, "same-day duplicate detected");
        // ---------------- serialization
        WBuf b; s.write(b); RBuf r(b.d); Sol s4 = Sol::read(r);
        CHECK(s4.r == s.r, "Sol serialization roundtrip");
        Task tk; tk.id = 7; tk.p1 = s; tk.p2 = s2; tk.pool = {s, s2}; tk.iters = 99; tk.endTime = 1.5;
        Task tk2 = Task::decode(tk.encode());
        CHECK(tk2.id == 7 && tk2.iters == 99 && tk2.p2.r == s2.r && tk2.pool.size() == 2 && tk2.endTime == 1.5, "Task roundtrip");
        // ---------------- distance measure
        Sig g1 = make_sig(I2, s), g2 = make_sig(I2, s2);
        DistParts dp = sol_distance(I2, g1, g1, DistWeights());
        CHECK(dp.total == 0, "self distance 0");
        DistParts dq = sol_distance(I2, g1, g2, DistWeights());
        CHECK(dq.total > 0 && dq.total <= 1, "distance in (0,1]");
        Sol e0(4), e1(4);
        CHECK(jaccard_dist({}, {}) == 0, "empty Jaccard = 0");
        // relabelling routes does not change the distance (identical vehicles)
        Sol s5 = s; std::swap(s5.r[2][0], s5.r[2][1]);
        CHECK(sol_distance(I2, make_sig(I2, s), make_sig(I2, s5), DistWeights()).total == 0, "route numbering ignored");
        // ---------------- config parsing
        Config C; C.load_json("{\"workers\": 3, \"ts\": {\"granular_k\": 7}, \"_comment\": \"x\", \"targets_rel\": [0, 0.05]}");
        CHECK(C.i("workers") == 3 && C.i("ts.granular_k") == 7 && C.dlist("targets_rel").size() == 2, "config json");
    }
    if (argc < 2) { fprintf(stderr, "skipping real-instance tests (no instance path)\n"); }
    else {
        Instance I; I.load(argv[1]); I.build_neighbours(12);
        Rng rng(12345);
        // ---------------- incremental evaluation vs complete recomputation (random concatenations)
        int bad = 0, n = 0;
        for (int trial = 0; trial < 20000; ++trial) {
            int d = rng.below(I.t);
            std::vector<int> pool(I.n); std::iota(pool.begin(), pool.end(), 1); rng.shuffle(pool);
            int la = rng.below(15), lb = rng.below(15), lm = rng.below(4);
            RouteData A, B;
            A.seq.assign(pool.begin(), pool.begin() + la); B.seq.assign(pool.begin() + la, pool.begin() + la + lb);
            std::vector<int> mid(pool.begin() + la + lb, pool.begin() + la + lb + lm);
            bool same = rng.uni() < 0.3;
            A.build(I, d); B.build(I, d);
            const RouteData* Bp = same ? &A : &B;
            int aLast = rng.below((int)A.seq.size() + 1) - 1;
            int bFirst = same ? aLast + 1 + rng.below((int)A.seq.size() - aLast) : rng.below((int)B.seq.size() + 1);
            std::vector<int> seq(A.seq.begin(), A.seq.begin() + aLast + 1);
            seq.insert(seq.end(), mid.begin(), mid.end());
            seq.insert(seq.end(), Bp->seq.begin() + bFirst, Bp->seq.end());
            RouteVal v = eval_concat(I, d, &A, aLast, mid.data(), (int)mid.size(), Bp, bFirst);
            RouteStats ref = eval_route(I, d, seq);
            ++n;
            if (!near(v.dist, ref.dist) || !near(v.load, ref.load) || !near(v.late, ref.late()) || !near(v.durEx, ref.durExcess) || v.empty != seq.empty()) ++bad;
            RouteData C2; C2.seq = seq; C2.build(I, d);
            if (!near(C2.dist, ref.dist) || !near(C2.late, ref.late()) || !near(C2.durEx, ref.durExcess)) ++bad;
        }
        char msg[128]; snprintf(msg, sizeof msg, "eval_concat vs eval_route: %d mismatches / %d", bad, n);
        CHECK(bad == 0, msg);
        fprintf(stderr, "%s\n", msg);
        // ---------------- TS move deltas vs state vs full recomputation
        TSParams tp; Penalty p0 = Penalty::initial(I);
        long long mism = 0, chk = 0;
        for (int rep = 0; rep < 3; ++rep) {
            Rng r2(100 + rep);
            TabuSearch ts(I, tp, r2);
            ts.debugCheck = true;
            ts.load(random_sol(I, r2, 0.1), p0, p0);
            ts.run(300);
            mism += ts.debugMismatch; chk += ts.debugChecks;
            // move-type coverage
            if (rep == 0) {
                std::string cov; for (int k = 0; k < MV_COUNT; ++k) cov += std::string(MOVE_NAMES[k]) + "=" + std::to_string(ts.stats.accepted[k]) + " ";
                fprintf(stderr, "accepted move mix: %s\n", cov.c_str());
            }
        }
        snprintf(msg, sizeof msg, "TS deltas: %lld mismatches / %lld applied moves", mism, chk);
        CHECK(mism == 0 && chk > 0, msg);
        fprintf(stderr, "%s\n", msg);
        // ---------------- crossover: no same-day duplicates, inherited arcs exist in a parent, reconciliation
        Config C;
        XoParams xp = XoParams::from(C);
        int dupBad = 0, arcBad = 0, xoN = 0; long long vpB = 0, vpA = 0;
        for (int rep = 0; rep < 40; ++rep) {
            Rng r3(500 + rep);
            TabuSearch t1(I, tp, r3), t2(I, tp, r3);
            t1.load(random_sol(I, r3, 0.0), p0, p0); t1.run(60);
            t2.load(random_sol(I, r3, 0.0), p0, p0); t2.run(60);
            Sol P1 = t1.S.to_sol(), P2 = t2.S.to_sol();
            Sig g1 = make_sig(I, P1), g2 = make_sig(I, P2);
            XoInfo xi;
            Sol ch = (rep % 2) ? day_crossover(I, P1, P2, r3, xp, xi) : neighbourhood_crossover(I, P1, P2, r3, xp, p0, xi);
            ++xoN;
            if (!evaluate(I, ch).invariantsOk) ++dupBad;
            for (auto a : xi.inheritedArcs)
                if (!std::binary_search(g1.arcs.begin(), g1.arcs.end(), a) && !std::binary_search(g2.arcs.begin(), g2.arcs.end(), a)) ++arcBad;
            SearchState S; S.init(I, ch, 1); S.pen = p0;
            reconcile(S, r3, xp, xi, nullptr);
            vpB += xi.vpBefore; vpA += xi.vpAfter;
            if (!evaluate(I, S.to_sol()).invariantsOk) ++dupBad;
        }
        snprintf(msg, sizeof msg, "crossover: %d duplicate violations, %d fake inherited arcs over %d children; VP %lld -> %lld after reconciliation",
                 dupBad, arcBad, xoN, vpB, vpA);
        CHECK(dupBad == 0 && arcBad == 0 && vpA <= vpB, msg);
        fprintf(stderr, "%s\n", msg);
        // ---------------- construction policies produce valid solutions
        BankStats bs; bs.init(I);
        for (int pp = 0; pp < PP_COUNT; ++pp)
            for (int rp = 0; rp < RP_COUNT; ++rp) {
                Rng r4(7 + pp * 10 + rp);
                Constructor con(I, r4, bs, 0.3, 0.1);
                Sol s = con.build((PatternPolicy)pp, (RoutePolicy)rp, p0.scaled(5), 1);
                Eval e = evaluate(I, s);
                snprintf(msg, sizeof msg, "construct %s+%s: invariants ok and VP=0 (VP=%d, cost=%.1f, VQ=%.1f VT=%.1f VD=%.1f VK=%d)", PP_NAMES[pp], RP_NAMES[rp], e.VP, e.cost, e.VQ, e.VT, e.VD, e.VK);
                CHECK(e.invariantsOk && e.VP == 0, msg);
                bs.add(I, s);
            }
    }
    fprintf(stderr, "%d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
