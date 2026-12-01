// main.cpp - command-line interface of the PVRPTW asynchronous GA-TS solver.
//
//   pvsolve solve --instance FILE [--config CFG.json] [--set key=value ...]
//   pvsolve bank  --instance FILE [--config CFG.json] [--set ...] --out BANKFILE
//   pvsolve eval  --instance FILE --routes ROUTES.txt     (lines: "<day0based> c1 c2 ...")
//   pvsolve info  --instance FILE
//   pvsolve env
#include <sys/stat.h>
#include "parallel.hpp"

using namespace pv;

static void usage() {
    fprintf(stderr,
            "usage:\n  pvsolve solve --instance F [--config C] [--set k=v]...\n"
            "  pvsolve bank --instance F [--config C] [--set k=v]... --out BANK\n"
            "  pvsolve eval --instance F --routes R\n  pvsolve info --instance F\n  pvsolve env\n");
}

static std::string env_json() {
    char host[256] = {0}; gethostname(host, sizeof host - 1);
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    return JObj().str("compiler", __VERSION__).str("cplusplus", std::to_string(__cplusplus)).str("build_flags", PV_BUILD_FLAGS)
        .str("source_revision", PV_SOURCE_REV).i("online_cpus", ncpu).str("host", host).done();
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    std::string cmd = argv[1], instPath, cfgPath, outPath, routesPath;
    std::vector<std::string> sets;
    for (int k = 2; k < argc; ++k) {
        std::string a = argv[k];
        auto next = [&]() { if (k + 1 >= argc) throw std::runtime_error("missing value for " + a); return std::string(argv[++k]); };
        if (a == "--instance") instPath = next();
        else if (a == "--config") cfgPath = next();
        else if (a == "--set") sets.push_back(next());
        else if (a == "--out") outPath = next();
        else if (a == "--routes") routesPath = next();
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(); return 1; }
    }
    try {
        double procStart = mono_now();
        if (cmd == "env") { printf("%s\n", env_json().c_str()); return 0; }
        Config C;
        if (!cfgPath.empty()) C.load_json_file(cfgPath);
        for (auto& s : sets) C.set_kv(s);
        Instance I;
        if (instPath.empty()) throw std::runtime_error("--instance required");
        I.load(instPath);
        I.build_neighbours((int)C.i("ts.granular_k"));
        if (cmd == "info") {
            printf("%s\n", JObj().str("instance", I.name).str("sha256", I.sha256).i("n", I.n).i("m", I.m).i("t", I.t).num("D", I.D[0]).num("Q", I.Q[0])
                                .i("total_visits", I.totalVisitsLB).num("avg_depot_dist", I.avgDepotDist).done().c_str());
            return 0;
        }
        if (cmd == "eval") {
            Sol s(I.t);
            std::ifstream in(routesPath); std::string line;
            while (std::getline(in, line)) { std::istringstream r(line); int d, u; if (!(r >> d)) continue; std::vector<int> rt; while (r >> u) rt.push_back(u); s.r[d].push_back(rt); }
            printf("%s\n", evaluate(I, s).json().c_str());
            return 0;
        }
        if (cmd == "bank") {
            uint64_t seed = std::stoull(C.s("bank_seed"));
            Bank b = build_bank(I, C, seed);
            if (outPath.empty()) throw std::runtime_error("--out required");
            atomic_write(outPath, b.to_text());
            atomic_write(outPath + ".json", JObj().str("instance", I.name).str("instance_sha256", I.sha256).str("bank_seed", std::to_string(seed))
                                                .str("config_hash", C.hash()).raw("config", C.dump()).raw("environment", env_json())
                                                .raw("stats", b.statsJson).done());
            printf("%s\n", b.statsJson.c_str());
            return 0;
        }
        if (cmd != "solve") { usage(); return 1; }
        RunParams RP;
        RP.method = C.s("method"); RP.W = (int)C.i("workers"); RP.timeLimit = C.d("time_limit"); RP.seed = std::stoull(C.s("seed"));
        RP.snapshotInterval = C.d("snapshot_interval"); RP.penaltyInterval = C.d("penalty_sample_interval"); RP.fullSolRate = C.d("full_solution_rate");
        RP.grace = C.d("shutdown_grace"); RP.taskIters = C.i("ts.task_iters"); RP.restartNoImp = C.i("restart.noimp_iters");
        RP.perturbProb = C.d("restart.perturb_prob"); RP.perturbStrength = C.d("perturb.strength");
        RP.slowWorkerMs = (int)C.i("debug.slow_worker_ms"); RP.crashAt = C.d("debug.crash_worker_at"); RP.ignoreCancel = C.b("debug.ignore_cancel");
        if (RP.method != "A" && RP.method != "B" && RP.method != "C" && RP.method != "D" && RP.method != "E") throw std::runtime_error("method must be A..E");
        std::string out = C.s("out_dir");
        mkdir(out.c_str(), 0755);
        Bank bank;
        std::string bf = C.s("bank_file");
        if (!bf.empty()) {
            bank = Bank::from_text(read_file(bf), I.t);
            if (bank.instanceSha != I.sha256) throw std::runtime_error("bank file belongs to another instance");
        } else {
            bank = build_bank(I, C, std::stoull(C.s("bank_seed")));
            atomic_write(out + "/bank.txt", bank.to_text());
        }
        atomic_write(out + "/run_config.json", JObj().str("schema_version", "pvrptw-run-config/1").str("config_hash", C.hash()).raw("config", C.dump())
                                                    .raw("environment", env_json()).str("instance_path", I.path).str("instance_sha256", I.sha256)
                                                    .num("bank_generation_s", bank.genTime, 6).i("bank_seeds", (long long)bank.seeds.size()).done());
        Coordinator co(I, C, bank, RP, procStart);
        return co.run();
    } catch (std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
