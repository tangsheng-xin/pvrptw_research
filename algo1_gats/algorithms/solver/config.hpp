// config.hpp - flat key/value configuration loaded from JSON (nested objects flattened with '.').
#pragma once
#include "common.hpp"

namespace pv {

class Config {
   public:
    std::map<std::string, std::string> kv;  // canonical string values

    // ---------------- built-in defaults; experiments pass every value explicitly (configs/shared/a1_solver_base.json)
    Config() {
        const char* defaults[][2] = {
            {"method", "D"}, {"workers", "4"}, {"time_limit", "60"}, {"seed", "1"},
            {"bank_seed", "1"}, {"bank_size", "48"}, {"n_seeds", "20"}, {"bank_quality_keep", "0.75"},
            {"bank_repair_iters", "150"}, {"bank_file", ""}, {"out_dir", "out"}, {"run_id", "run"},
            {"campaign_id", "none"}, {"deadline_unix", "0"}, {"shutdown_grace", "3"},
            {"snapshot_interval", "10"}, {"penalty_sample_interval", "2"}, {"full_solution_rate", "0.25"},
            {"targets_rel", "0,0.01,0.02,0.05,0.10"}, {"reference_value", "nan"}, {"reference_category", "none"},
            {"ts.granular_k", "12"}, {"ts.sample_fraction", "0.25"}, {"ts.min_sample", "40"},
            {"ts.tenure_factor", "7.5"}, {"ts.tenure_spread", "0.5"}, {"ts.pattern_move_prob", "0.03"},
            {"ts.adapt_interval", "50"}, {"ts.target_feasible", "0.5"}, {"ts.dead_band", "0.1"},
            {"ts.pen_inc", "1.25"}, {"ts.pen_dec", "0.85"}, {"ts.pen_min_factor", "0.05"}, {"ts.pen_max_factor", "10000"},
            {"ts.extra_routes", "1"}, {"ts.task_iters", "1500"}, {"ts.div_lambda", "0.015"},
            {"restart.noimp_iters", "2000"}, {"restart.perturb_prob", "0.7"}, {"perturb.strength", "0.15"},
            {"pop.size", "20"}, {"pop.n_elite", "4"}, {"pop.n_close", "3"}, {"pop.dup_eps", "0.02"},
            {"pop.infeasible_cap", "10"}, {"pop.p2_candidates", "4"}, {"pop.p2_dist_weight", "1.0"},
            {"pop.active_separation", "false"},
            {"xo.p_day", "0.5"}, {"xo.region_min_frac", "0.2"}, {"xo.region_max_frac", "0.5"}, {"xo.day_bias", "2.0"},
            {"xo.whole_route_frac", "0.7"}, {"xo.arc_break_penalty", "0.1"}, {"xo.reconcile_ops_factor", "4"},
            {"div.w_pattern", "0.3333333333"}, {"div.w_group", "0.3333333333"}, {"div.w_arc", "0.3333333333"},
            {"div.novel_threshold", "0.1"},
            {"init.arc_penalty", "0.3"}, {"init.group_penalty", "0.1"},
            {"debug.slow_worker_ms", "0"}, {"debug.crash_worker_at", "-1"}, {"debug.ignore_cancel", "false"},
        };
        for (auto& d : defaults) kv[d[0]] = d[1];
    }

    bool has(const std::string& k) const { return kv.count(k) > 0; }
    std::string s(const std::string& k) const {
        auto it = kv.find(k);
        if (it == kv.end()) throw std::runtime_error("unknown config key: " + k);
        return it->second;
    }
    double d(const std::string& k) const {
        std::string v = s(k);
        if (v == "nan" || v == "null" || v.empty()) return std::numeric_limits<double>::quiet_NaN();
        return std::stod(v);
    }
    long long i(const std::string& k) const { return (long long)std::llround(d(k)); }
    bool b(const std::string& k) const { std::string v = s(k); return v == "true" || v == "1"; }
    std::vector<double> dlist(const std::string& k) const {
        std::vector<double> o; std::stringstream ss(s(k)); std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) o.push_back(std::stod(tok));
        return o;
    }
    void set(const std::string& k, const std::string& v, bool strict = true) {
        if (strict && !kv.count(k)) throw std::runtime_error("unknown config key: " + k);
        kv[k] = v;
    }
    void set_kv(const std::string& assignment) {
        auto p = assignment.find('=');
        if (p == std::string::npos) throw std::runtime_error("bad --set " + assignment);
        set(assignment.substr(0, p), assignment.substr(p + 1));
    }

    // Canonical JSON dump of resolved configuration (sorted keys). Hash of this string = config hash.
    std::string dump() const {
        std::string o = "{";
        bool first = true;
        for (auto& [k, v] : kv) {
            o += (first ? "" : ",") + jstr(k) + ":" + jstr(v);
            first = false;
        }
        return o + "}";
    }
    // Hash of the algorithm-relevant configuration (excluding run identity / output fields).
    std::string hash() const {
        Config c = *this;
        for (auto k : {"out_dir", "run_id", "campaign_id", "deadline_unix", "seed", "bank_file"}) c.kv.erase(k);
        return sha256_hex(c.dump()).substr(0, 16);
    }

    // ------------------------------------------------ minimal JSON reader (objects/arrays/strings/numbers/bools/null)
    void load_json_file(const std::string& path) { load_json(read_file(path)); }
    void load_json(const std::string& text) {
        size_t p = 0;
        parse_value(text, p, "");
    }

   private:
    static void ws(const std::string& t, size_t& p) { while (p < t.size() && isspace((unsigned char)t[p])) ++p; }
    static std::string parse_string(const std::string& t, size_t& p) {
        if (t[p] != '"') throw std::runtime_error("json: expected string");
        ++p; std::string o;
        while (p < t.size() && t[p] != '"') {
            if (t[p] == '\\') { ++p; char c = t[p]; o += (c == 'n' ? '\n' : c == 't' ? '\t' : c); }
            else o += t[p];
            ++p;
        }
        ++p; return o;
    }
    void parse_value(const std::string& t, size_t& p, const std::string& key) {
        ws(t, p);
        if (p >= t.size()) throw std::runtime_error("json: unexpected end");
        char c = t[p];
        if (c == '{') {
            ++p; ws(t, p);
            if (t[p] == '}') { ++p; return; }
            while (true) {
                ws(t, p);
                std::string k = parse_string(t, p);
                ws(t, p);
                if (t[p] != ':') throw std::runtime_error("json: expected ':'");
                ++p;
                std::string full = key.empty() ? k : key + "." + k;
                if (!k.empty() && k[0] == '_') { skip_value(t, p); }  // keys starting with '_' are comments
                else parse_value(t, p, full);
                ws(t, p);
                if (t[p] == ',') { ++p; continue; }
                if (t[p] == '}') { ++p; return; }
                throw std::runtime_error("json: expected , or }");
            }
        } else if (c == '[') {
            size_t s0 = p; skip_value(t, p);
            std::string inner = t.substr(s0 + 1, p - s0 - 2), o;
            for (char ch : inner) if (!isspace((unsigned char)ch) && ch != '"') o += ch;
            set(key, o);
        } else if (c == '"') {
            set(key, parse_string(t, p));
        } else {
            size_t s0 = p;
            while (p < t.size() && t[p] != ',' && t[p] != '}' && t[p] != ']' && !isspace((unsigned char)t[p])) ++p;
            set(key, t.substr(s0, p - s0));
        }
    }
    static void skip_value(const std::string& t, size_t& p) {
        ws(t, p);
        if (t[p] == '"') { parse_string(t, p); return; }
        if (t[p] == '{' || t[p] == '[') {
            int depth = 0;
            do {
                if (t[p] == '"') { parse_string(t, p); continue; }
                if (t[p] == '{' || t[p] == '[') ++depth;
                if (t[p] == '}' || t[p] == ']') --depth;
                ++p;
            } while (depth > 0 && p < t.size());
            return;
        }
        while (p < t.size() && t[p] != ',' && t[p] != '}' && t[p] != ']') ++p;
    }
};

}  // namespace pv
