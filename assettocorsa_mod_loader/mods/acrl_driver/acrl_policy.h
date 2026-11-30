// ACRL policy core: exact C++ port of vulkan-game/src/acrl/obs.py + spline.py queries + the
// SAC actor's deterministic action tanh(mean). No Windows/game dependencies (also built into
// the verification tool). Data comes from acrl_actor.bin (vulkan-game/tools/export_actor.py).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "../../loader/acrl_protocol.h"

namespace acrl {

constexpr int kObsDim = 43, kActDim = 3;
constexpr double kLookahead[5] = { 0.0, 5.0, 15.0, 30.0, 60.0 };

struct Layer { int in = 0, out = 0, relu = 0; std::vector<float> w, b; };

struct Policy {
    int obsDim = 0, actDim = 0;
    float steerLockDeg = 450, maxSteerRate = 6, controlHz = 60, finishPoint = 0.995f;
    std::vector<Layer> layers;
    // spline, 12 doubles per point: pos xyz, tangent xyz, right xyz, left_w, right_w, curvature
    int n = 0; double length = 1;
    std::vector<double> sp;

    const double* P(int i) const { return &sp[(size_t)i * 12]; }

    bool Load(const wchar_t* path, std::string& err) {
        FILE* f = _wfopen(path, L"rb");
        if (!f) { err = "can't open model file"; return false; }
        auto rd = [&](void* p, size_t sz) { return fread(p, 1, sz, f) == sz; };
        char magic[8]; int32_t h[3]; float cfg[4];
        bool ok = rd(magic, 8) && !memcmp(magic, "ACRLACT1", 8) && rd(h, 12) && rd(cfg, 16);
        if (ok) {
            obsDim = h[0]; actDim = h[1];
            steerLockDeg = cfg[0]; maxSteerRate = cfg[1]; controlHz = cfg[2]; finishPoint = cfg[3];
            layers.assign(h[2], {});
            for (auto& L : layers) {
                int32_t lh[3];
                if (!(ok = rd(lh, 12))) break;
                L.in = lh[0]; L.out = lh[1]; L.relu = lh[2];
                L.w.resize((size_t)L.in * L.out); L.b.resize(L.out);
                if (!(ok = rd(L.w.data(), L.w.size() * 4) && rd(L.b.data(), L.b.size() * 4))) break;
            }
        }
        int32_t sn = 0;
        if (ok) ok = rd(&sn, 4) && sn > 3 && rd(&length, 8);
        if (ok) { n = sn; sp.resize((size_t)n * 12); ok = rd(sp.data(), sp.size() * 8); }
        fclose(f);
        if (!ok) { err = "bad/truncated model file"; return false; }
        if (obsDim != kObsDim || actDim != kActDim || layers.empty() || layers[0].in != obsDim || layers.back().out != actDim) {
            err = "unexpected network shape"; return false;
        }
        return true;
    }

    // spline.py Spline._index: int(round(sp * N)) % N (Python round = half-to-even)
    int Index(double s) const {
        double r = std::nearbyint(s * n);
        long long i = (long long)r % n; if (i < 0) i += n;
        return (int)i;
    }

    // Nearest spline sample to a world position (local search around `hint`), returned as
    // continuous progress in [0,1). Replaces CSP's spline_position, which the cmod doesn't have.
    double Progress(const float pos[3], int& hint) const {
        auto d2 = [&](int i) { const double* q = P(i); double dx = pos[0] - q[0], dy = pos[1] - q[1], dz = pos[2] - q[2]; return dx * dx + dy * dy + dz * dz; };
        int best = 0; double bd = 1e300;
        if (hint >= 0) for (int j = -30; j <= 120; j++) { int i = ((hint + j) % n + n) % n; double d = d2(i); if (d < bd) { bd = d; best = i; } }
        if (hint < 0 || bd > 40.0 * 40.0) { bd = 1e300; for (int i = 0; i < n; i++) { double d = d2(i); if (d < bd) { bd = d; best = i; } } }
        hint = best;
        // refine along the segment best -> best+1 (or best-1 -> best)
        int i0 = best, i1 = std::min(best + 1, n - 1);
        const double* a = P(i0); const double* b = P(i1);
        double sx = b[0] - a[0], sy = b[1] - a[1], sz = b[2] - a[2], L2 = sx * sx + sy * sy + sz * sz;
        double t = L2 > 1e-9 ? ((pos[0] - a[0]) * sx + (pos[1] - a[1]) * sy + (pos[2] - a[2]) * sz) / L2 : 0;
        if (t < 0 && best > 0) {
            const double* c = P(best - 1);
            sx = a[0] - c[0]; sy = a[1] - c[1]; sz = a[2] - c[2]; L2 = sx * sx + sy * sy + sz * sz;
            double t2 = L2 > 1e-9 ? ((pos[0] - c[0]) * sx + (pos[1] - c[1]) * sy + (pos[2] - c[2]) * sz) / L2 : 1;
            return (best - 1 + std::clamp(t2, 0.0, 1.0)) / n;
        }
        return (best + std::clamp(t, 0.0, 1.0)) / n;
    }

    // obs.py extract(); `spl` is the car's spline position as the trainer saw it.
    void Obs(const CaiCarData& car, double spl, const float prev[3], float out[kObsDim]) const {
        const double s = spl * length;
        const double finishS = (double)finishPoint * length;
        // Spline.project
        int i = Index(spl);
        const double* q = P(i);
        double lateral = (car.position.x - q[0]) * q[6] + (car.position.y - q[1]) * q[7] + (car.position.z - q[2]) * q[8];
        double fx = car.look.x, fy = car.look.y, fz = car.look.z, nn = std::sqrt(fx * fx + fy * fy + fz * fz), heading = 0;
        if (nn >= 1e-6) { fx /= nn; fy /= nn; fz /= nn; heading = std::atan2(q[5] * fx - q[3] * fz, q[3] * fx + q[4] * fy + q[5] * fz); }
        double wl = q[9], wr = q[10];

        int k = 0;
        out[k++] = (float)((double)car.speed_kmh / 3.6 / 30.0);
        out[k++] = (float)(car.local_velocity.x / 8.0);
        out[k++] = (float)(car.local_velocity.y / 4.0);
        out[k++] = (float)(car.local_velocity.z / 30.0);
        out[k++] = (float)(car.local_angular_velocity.y / 2.0);
        out[k++] = (float)(car.acc_g.x / 10.0);
        out[k++] = (float)(car.acc_g.z / 10.0);
        out[k++] = (float)std::clamp((double)car.steer / std::max((double)steerLockDeg, 1.0), -2.0, 2.0);
        out[k++] = car.gas;
        out[k++] = car.brake;
        out[k++] = (float)(car.gear / 6.0);
        out[k++] = (float)(car.rpm / 9000.0);
        out[k++] = (float)spl;
        out[k++] = (float)(lateral / 5.0);
        out[k++] = (float)(heading / 0.5);
        out[k++] = (float)(wl / 5.0);
        out[k++] = (float)(wr / 5.0);
        out[k++] = (float)((finishS - s) / 1000.0);
        for (double d : kLookahead) out[k++] = (float)(P(Index(spl + d / std::max(length, 1e-6)))[11] / 0.02);
        for (int w = 0; w < 4; w++) out[k++] = (float)(car.wheels[w].slip_angle_deg / 15.0);
        for (int w = 0; w < 4; w++) out[k++] = (float)(car.wheels[w].slip_ratio / 1.0);
        for (int w = 0; w < 4; w++) out[k++] = (float)(car.wheels[w].load / 6000.0);
        for (int w = 0; w < 4; w++) out[k++] = (float)(car.wheels[w].nd_slip / 2.0);
        out[k++] = (float)((double)car.wheels_valid_surface / 15.0);
        out[k++] = prev[0]; out[k++] = prev[1]; out[k++] = prev[2];
        for (int j = 0; j < kObsDim; j++) if (!std::isfinite(out[j])) out[j] = 0;
    }

    // deterministic action tanh(mean), in [-1,1]^3 (env then clips pedals to [0,1])
    void Act(const float obs[kObsDim], float act[kActDim]) const {
        std::vector<float> x(obs, obs + obsDim), y;
        for (const auto& L : layers) {
            y.assign(L.out, 0.f);
            for (int o = 0; o < L.out; o++) {
                const float* w = &L.w[(size_t)o * L.in];
                float acc = L.b[o];
                for (int j = 0; j < L.in; j++) acc += w[j] * x[j];
                y[o] = L.relu ? std::max(acc, 0.f) : acc;
            }
            x.swap(y);
        }
        for (int a = 0; a < actDim; a++) act[a] = std::tanh(x[a]);
    }
};

}  // namespace acrl
