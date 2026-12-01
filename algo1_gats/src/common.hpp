// common.hpp - shared utilities: RNG, clocks, JSON emission, SHA-256, binary buffers.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace pv {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double EPS = 1e-9;

// ---------------------------------------------------------------- clocks
// Monotonic clock: std::chrono::steady_clock. On macOS (libc++) this is a system-wide monotonic clock
// (CLOCK_MONOTONIC_RAW / mach time), so timestamps are comparable across forked worker processes.
inline double mono_now() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}
inline double wall_now() {  // UNIX epoch seconds (system_clock), used only for provenance / campaign deadlines
    using namespace std::chrono;
    return duration_cast<duration<double>>(system_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- RNG (splitmix64 seeding + xoshiro256**)
struct Rng {
    uint64_t s[4];
    static uint64_t splitmix(uint64_t& x) {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    explicit Rng(uint64_t seed = 1) { reseed(seed); }
    void reseed(uint64_t seed) {
        uint64_t x = seed;
        for (auto& v : s) v = splitmix(x);
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() {
        uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    double uni() { return (next() >> 11) * 0x1.0p-53; }
    int below(int n) { return n <= 1 ? 0 : (int)(next() % (uint64_t)n); }
    int range(int lo, int hi) { return lo + below(hi - lo + 1); }  // inclusive
    template <class T> void shuffle(std::vector<T>& v) {
        for (int i = (int)v.size() - 1; i > 0; --i) std::swap(v[i], v[below(i + 1)]);
    }
};
inline uint64_t mix_seed(uint64_t a, uint64_t b, uint64_t c = 0) {
    uint64_t x = a * 0x9E3779B97F4A7C15ULL ^ (b + 0x632BE59BD9B4E019ULL) ^ (c * 0xD6E8FEB86659FD93ULL);
    return Rng::splitmix(x);
}

// ---------------------------------------------------------------- JSON emission helpers
inline std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': o += "\\r"; break;
            default:
                if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += c;
        }
    }
    return o + "\"";
}
// Numbers: non-finite values are emitted as null (never invalid JSON).
inline std::string jnum(double v, int prec = 10) {
    if (!std::isfinite(v)) return "null";
    char b[64]; snprintf(b, sizeof b, "%.*g", prec, v); return b;
}
inline std::string jint(long long v) { return std::to_string(v); }
inline std::string jbool(bool b) { return b ? "true" : "false"; }

struct JObj {  // tiny ordered JSON object builder
    std::string s; bool first = true;
    JObj& raw(const std::string& k, const std::string& v) { s += (first ? "" : ",") + jstr(k) + ":" + v; first = false; return *this; }
    JObj& num(const std::string& k, double v, int p = 10) { return raw(k, jnum(v, p)); }
    JObj& i(const std::string& k, long long v) { return raw(k, jint(v)); }
    JObj& str(const std::string& k, const std::string& v) { return raw(k, jstr(v)); }
    JObj& b(const std::string& k, bool v) { return raw(k, jbool(v)); }
    JObj& null(const std::string& k) { return raw(k, "null"); }
    std::string done() const { return "{" + s + "}"; }
};
template <class T> std::string jarr_num(const std::vector<T>& v, int p = 10) {
    std::string o = "[";
    for (size_t k = 0; k < v.size(); ++k) { if (k) o += ","; o += jnum((double)v[k], p); }
    return o + "]";
}
inline std::string jarr_raw(const std::vector<std::string>& v) {
    std::string o = "[";
    for (size_t k = 0; k < v.size(); ++k) { if (k) o += ","; o += v[k]; }
    return o + "]";
}

// Atomic file write: write tmp then rename (POSIX rename is atomic within a filesystem).
inline bool atomic_write(const std::string& path, const std::string& content) {
    std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    fwrite(content.data(), 1, content.size(), f);
    fflush(f);
    fclose(f);
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

// ---------------------------------------------------------------- SHA-256 (FIPS 180-4), for checksums
struct Sha256 {
    uint32_t h[8]; uint64_t len = 0; unsigned char buf[64]; size_t bl = 0;
    Sha256() { const uint32_t i[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}; memcpy(h, i, 32); }
    static uint32_t r(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const unsigned char* p) {
        static const uint32_t K[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
            0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
            0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
            0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = r(w[i-15], 7) ^ r(w[i-15], 18) ^ (w[i-15] >> 3), s1 = r(w[i-2], 17) ^ r(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = r(e,6)^r(e,11)^r(e,25), ch = (e&f)^(~e&g), t1 = hh+S1+ch+K[i]+w[i];
            uint32_t S0 = r(a,2)^r(a,13)^r(a,22), mj = (a&b)^(a&c)^(b&c), t2 = S0+mj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
    }
    void update(const void* data, size_t n) {
        const unsigned char* p = (const unsigned char*)data; len += n;
        while (n) { size_t k = std::min(n, 64 - bl); memcpy(buf + bl, p, k); bl += k; p += k; n -= k; if (bl == 64) { block(buf); bl = 0; } }
    }
    std::string hex() {
        uint64_t bits = len * 8; unsigned char pad = 0x80; update(&pad, 1);
        unsigned char z = 0; while (bl != 56) update(&z, 1);
        unsigned char lb[8]; for (int i = 0; i < 8; ++i) lb[i] = (unsigned char)(bits >> (56 - 8*i));
        update(lb, 8);
        char o[65]; for (int i = 0; i < 8; ++i) snprintf(o + 8*i, 9, "%08x", h[i]); return std::string(o, 64);
    }
};
inline std::string sha256_hex(const std::string& s) { Sha256 h; h.update(s.data(), s.size()); return h.hex(); }
inline std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

// ---------------------------------------------------------------- binary buffers (IPC framing payloads)
struct WBuf {
    std::string d;
    template <class T> void put(const T& v) { d.append((const char*)&v, sizeof(T)); }
    void str(const std::string& s) { put<uint32_t>((uint32_t)s.size()); d += s; }
    template <class T> void vec(const std::vector<T>& v) { put<uint32_t>((uint32_t)v.size()); if (!v.empty()) d.append((const char*)v.data(), sizeof(T) * v.size()); }
};
struct RBuf {
    const char* p; const char* e;
    RBuf(const std::string& s) : p(s.data()), e(s.data() + s.size()) {}
    template <class T> T get() { if (p + sizeof(T) > e) throw std::runtime_error("RBuf underflow"); T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
    std::string str() { uint32_t n = get<uint32_t>(); if (p + n > e) throw std::runtime_error("RBuf underflow"); std::string s(p, n); p += n; return s; }
    template <class T> std::vector<T> vec() { uint32_t n = get<uint32_t>(); if (p + sizeof(T) * n > e) throw std::runtime_error("RBuf underflow"); std::vector<T> v(n); if (n) memcpy(v.data(), p, sizeof(T) * n); p += sizeof(T) * n; return v; }
};

}  // namespace pv
