// Checks for the lunar TRN filter and guidance. Exit code 0 if all pass.
#include <trn/lunar_trn.hpp>

#include <cstdio>

using namespace trn;
static int n_fail = 0, n_pass = 0;
static void check(bool ok, const char* what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
  ok ? ++n_pass : ++n_fail;
}

int main() {
  const Terrain T;

  // 1. Terrain gradient matches finite differences
  {
    double worst = 0;
    for (double x = -15000; x < 3000; x += 777)
      for (double y = -3000; y < 3000; y += 555) {
        const double e = 1e-3;
        const double gx = (T.height(x + e, y) - T.height(x - e, y)) / (2 * e);
        const double gy = (T.height(x, y + e) - T.height(x, y - e)) / (2 * e);
        worst = std::max(worst, (T.grad(x, y) - Eigen::Vector2d(gx, gy)).norm());
      }
    check(worst < 1e-6, "terrain gradient equals finite differences");
  }

  // 2. Crater measurement Jacobian matches finite differences
  {
    const Vec3 r(-3000, 400, 3500), c(-2500, 900, 20);
    Ekf f;
    f.x.segment<3>(0) = r;
    const double d = r.z() - c.z();
    const Eigen::Vector2d p = h_crater(r, c);
    Eigen::Matrix<double, 2, 3> H;
    H << -1.0 / d, 0, -p.x() / d, 0, -1.0 / d, -p.y() / d;
    Eigen::Matrix<double, 2, 3> Hn;
    for (int j = 0; j < 3; ++j) {
      Vec3 dr = Vec3::Zero();
      dr(j) = 1e-3;
      Hn.col(j) = (h_crater(r + dr, c) - h_crater(r - dr, c)) / 2e-3;
    }
    check((H - Hn).norm() < 1e-9, "crater bearing Jacobian equals finite differences");
  }

  // 3. Guidance with perfect knowledge reaches the end-of-descent point
  {
    Config cfg;
    const Vec3 g(0, 0, -kGMoon);
    const Vec3 rf(0, 0, T.height(0, 0) + cfg.hover_alt);
    Vec3 r = cfg.r0, v = cfg.v0, a = Vec3::Zero();
    const double dt = 0.01;
    const int n = static_cast<int>(std::round(cfg.t_final / dt));
    for (int k = 0; k < n; ++k) {  // 10 Hz commands, last command held for the final second
      const double tgo = cfg.t_final - k * dt;
      if (k % 10 == 0 && tgo > 1.0) a = zem_zev(r, v, rf, cfg.vf, tgo);
      r += v * dt + 0.5 * (a + g) * dt * dt;
      v += (a + g) * dt;
    }
    check((r - rf).norm() < 0.1 && (v - cfg.vf).norm() < 0.05, "ZEM/ZEV guidance reaches the target within 0.1 m, 0.05 m/s");
  }

  // 4. Noise-free sensors and zero initial error: the filter stays on the truth
  {
    Config cfg;
    cfg.sig_r0 = Vec3(1e-6, 1e-6, 1e-6);
    cfg.sig_v0 = 1e-6;
    cfg.sig_b0 = 1e-9;
    cfg.sig_acc = 1e-9;
    cfg.q_bias = 1e-12;
    cfg.thrust_err = 0;
    cfg.sig_alt = 1e-3;
    cfg.sig_dem = 1e-3;
    cfg.sig_pix = 1e-7;
    cfg.sig_map = 1e-3;
    cfg.sig_att = 1e-9;
    const CraterMap map = CraterMap::generate(T, 1500, 2026u);
    const Result res = run_descent(cfg, T, map, 7u);
    double worst = 0;
    for (auto& s : res.log) worst = std::max(worst, s.err.head<3>().norm());
    check(worst < 0.05, "noise-free run: position error stays below 5 cm");
  }

  // 5. Small Monte Carlo: crater TRN is consistent and lands within 25 m
  {
    Config cfg;
    const CraterMap map = CraterMap::generate(T, 1500, 2026u);
    const int runs = 40;
    double nees = 0, land2 = 0;
    int n = 0;
    for (int k = 0; k < runs; ++k) {
      const Result res = run_descent(cfg, T, map, 5000u + k);
      for (size_t i = 30; i < 130; ++i) { nees += res.log[i].nees; ++n; }
      const Vec3 d = res.r_true_final - res.r_target;
      land2 += d.head<2>().squaredNorm();
    }
    const double anees = nees / n, land_rms = std::sqrt(land2 / runs);
    std::printf("       average NEES %.2f (9 expected), horizontal landing RMS %.2f m\n", anees, land_rms);
    check(anees > 4.0 && anees < 14.0, "crater-aided filter NEES is consistent (4 < ANEES < 14)");
    check(land_rms < 25.0, "crater-aided landing error RMS below 25 m");
  }

  // 6. Without craters the horizontal landing error is set by the initial knowledge (hundreds of m)
  {
    Config cfg;
    cfg.use_craters = false;
    const CraterMap map = CraterMap::generate(T, 1500, 2026u);
    double land2 = 0;
    for (int k = 0; k < 40; ++k) {
      const Result res = run_descent(cfg, T, map, 6000u + k);
      land2 += (res.r_true_final - res.r_target).head<2>().squaredNorm();
    }
    check(std::sqrt(land2 / 40) > 150.0, "altimeter alone does not fix horizontal error (RMS > 150 m)");
  }

  std::printf("\n%d passed, %d failed\n", n_pass, n_fail);
  return n_fail == 0 ? 0 : 1;
}
