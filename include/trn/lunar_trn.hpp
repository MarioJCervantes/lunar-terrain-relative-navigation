// lunar_trn.hpp
// Lunar powered-descent navigation: an Extended Kalman Filter that fuses an IMU, a laser altimeter
// and bearings to mapped craters (terrain-relative navigation, TRN), closed-loop with ZEM/ZEV guidance.
//
// Simulation study. Simplifying assumptions (all stated in README.md):
//   * flat Moon, local landing-site frame (x downrange/east, y crossrange/north, z up), no rotation;
//   * attitude is known from a star tracker / IMU attitude solution; its residual error enters the
//     crater measurement covariance, not the state;
//   * translational state only: position, velocity and accelerometer bias (9 states).
//
// Header-only, C++17 + Eigen 3.3. Mario J. Cervantes, 2026. MIT license.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace trn {

using Vec3 = Eigen::Vector3d;
using Vec9 = Eigen::Matrix<double, 9, 1>;
using Mat9 = Eigen::Matrix<double, 9, 9>;
using MatX = Eigen::MatrixXd;
using VecX = Eigen::VectorXd;

constexpr double kGMoon = 1.62;  // m/s^2

// ---------------------------------------------------------------------------------------------
// Terrain: smooth analytic height field, used as the onboard digital elevation model (DEM).
struct Terrain {
  double height(double x, double y) const {
    const double tp = 2.0 * M_PI;
    return 40.0 * std::sin(tp * x / 3500.0) * std::cos(tp * y / 2700.0) +
           25.0 * std::sin(tp * (x + y) / 1800.0) + 15.0 * std::cos(tp * x / 900.0);
  }
  // gradient (dh/dx, dh/dy)
  Eigen::Vector2d grad(double x, double y) const {
    const double tp = 2.0 * M_PI;
    const double gx = 40.0 * tp / 3500.0 * std::cos(tp * x / 3500.0) * std::cos(tp * y / 2700.0) +
                      25.0 * tp / 1800.0 * std::cos(tp * (x + y) / 1800.0) -
                      15.0 * tp / 900.0 * std::sin(tp * x / 900.0);
    const double gy = -40.0 * tp / 2700.0 * std::sin(tp * x / 3500.0) * std::sin(tp * y / 2700.0) +
                      25.0 * tp / 1800.0 * std::cos(tp * (x + y) / 1800.0);
    return {gx, gy};
  }
};

// ---------------------------------------------------------------------------------------------
// Configuration of one descent. Defaults are the values used for the figures in the README.
struct Config {
  // descent
  Vec3 r0{-14000.0, 0.0, 6000.0};  // initial position [m]
  Vec3 v0{110.0, 0.0, -25.0};      // initial velocity [m/s]
  double hover_alt = 60.0;         // end-of-descent point: 60 m above the landing site
  Vec3 vf{0.0, 0.0, -1.0};         // end-of-descent velocity [m/s]
  double t_final = 190.0;          // descent duration [s]
  double a_max = 4.0;              // thrust acceleration limit [m/s^2]

  // rates
  double dt_imu = 0.01;     // 100 Hz IMU and propagation
  double dt_guid = 0.1;     // 10 Hz guidance
  double dt_alt = 0.1;      // 10 Hz altimeter
  double dt_cam = 1.0;      // 1 Hz crater camera

  // initial knowledge (1 sigma) from orbit determination before powered descent
  Vec3 sig_r0{400.0, 400.0, 150.0};  // [m]
  double sig_v0 = 0.5;               // [m/s] per axis
  double sig_b0 = 5e-4;              // accelerometer bias [m/s^2] (about 50 micro-g)

  // IMU
  double sig_acc = 3e-3;     // accelerometer white noise per 100 Hz sample [m/s^2]
  double q_bias = 1e-6;      // bias random walk density [m/s^2/sqrt(s)]
  double thrust_err = 0.003; // thrust execution error (fraction, 1 sigma per axis)

  // laser altimeter (nadir, along local vertical)
  double alt_max = 10000.0;  // operating range [m]
  double sig_alt = 1.0;      // range noise [m]
  double sig_dem = 3.0;      // DEM height error, modelled as white [m]
  double alt_corr_time = 60.0; // correlation time of the slope-induced altimeter error [s], tuned so
                              // the altimeter-only filter stays near its NEES bounds (hover phase included)

  // crater camera (nadir-pointing pinhole)
  double fov_half = 20.0 * M_PI / 180.0;  // half field of view [rad]
  double cam_h_min = 600.0;   // craters matched between these heights above them [m]
  double cam_h_max = 9000.0;
  int max_craters = 12;       // craters used per image
  double sig_pix = 1e-3;      // centroid noise, 1 px at f = 1000 px [rad]
  double sig_map = 8.0;       // crater catalog horizontal error [m]
  double sig_att = 1e-4;      // attitude knowledge error per image [rad]
  double map_inflation = 1.5; // filter-side inflation of sig_map: a crater's catalog error is the
                              // same every time it is seen, so repeated views are not independent

  // sensors in use
  bool use_altimeter = true;
  bool use_craters = true;
};

// ---------------------------------------------------------------------------------------------
// Crater catalog: map positions (what the lander carries) on the terrain surface.
struct CraterMap {
  std::vector<Vec3> pos;
  static CraterMap generate(const Terrain& terrain, int n, unsigned seed) {
    CraterMap m;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> ux(-20000.0, 4000.0), uy(-4000.0, 4000.0);
    m.pos.reserve(n);
    for (int i = 0; i < n; ++i) {
      const double x = ux(rng), y = uy(rng);
      m.pos.emplace_back(x, y, terrain.height(x, y));
    }
    return m;
  }
};

// ---------------------------------------------------------------------------------------------
// ZEM/ZEV guidance (zero-effort miss / zero-effort velocity): commanded thrust acceleration.
inline Vec3 zem_zev(const Vec3& r, const Vec3& v, const Vec3& rf, const Vec3& vf, double tgo) {
  const Vec3 g(0, 0, -kGMoon);
  const Vec3 zem = rf - (r + v * tgo + 0.5 * g * tgo * tgo);
  const Vec3 zev = vf - (v + g * tgo);
  return 6.0 * zem / (tgo * tgo) - 2.0 * zev / tgo;
}

// ---------------------------------------------------------------------------------------------
// Measurement models (shared by truth generation and the filter).
// Altimeter: height above the terrain directly below.
inline double h_alt(const Terrain& T, const Vec3& r) { return r.z() - T.height(r.x(), r.y()); }

// Crater: normalized image coordinates of crater c seen from position r by a nadir camera.
inline Eigen::Vector2d h_crater(const Vec3& r, const Vec3& c) {
  const double d = r.z() - c.z();
  return {(c.x() - r.x()) / d, (c.y() - r.y()) / d};
}

// ---------------------------------------------------------------------------------------------
// Extended Kalman Filter, state x = [r (3); v (3); b (3)], b = accelerometer bias.
class Ekf {
 public:
  Vec9 x = Vec9::Zero();
  Mat9 P = Mat9::Identity();

  void propagate(const Vec3& f_meas, double dt, double sig_acc, double q_bias) {
    const Vec3 g(0, 0, -kGMoon);
    const Vec3 a = f_meas - x.segment<3>(6) + g;
    x.segment<3>(0) += x.segment<3>(3) * dt + 0.5 * a * dt * dt;
    x.segment<3>(3) += a * dt;

    Mat9 F = Mat9::Identity();
    F.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * dt;
    F.block<3, 3>(0, 6) = -0.5 * Eigen::Matrix3d::Identity() * dt * dt;
    F.block<3, 3>(3, 6) = -Eigen::Matrix3d::Identity() * dt;

    Mat9 Q = Mat9::Zero();
    const double qa = sig_acc * sig_acc;  // per-sample acceleration variance
    Q.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * qa * dt * dt * dt * dt / 4.0;
    Q.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * qa * dt * dt * dt / 2.0;
    Q.block<3, 3>(3, 0) = Q.block<3, 3>(0, 3);
    Q.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * qa * dt * dt;
    Q.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * q_bias * q_bias * dt;
    P = F * P * F.transpose() + Q;
  }

  // Generic batch update with Joseph form. Returns the normalized innovation squared.
  double update(const VecX& innov, const MatX& H, const MatX& R) {
    const MatX S = H * P * H.transpose() + R;
    const Eigen::LDLT<MatX> ldlt(S);
    const MatX K = P * H.transpose() * ldlt.solve(MatX::Identity(S.rows(), S.cols()));
    x += K * innov;
    const MatX IKH = Mat9::Identity() - K * H;
    P = IKH * P * IKH.transpose() + K * R * K.transpose();
    return innov.dot(ldlt.solve(innov));
  }

  // Altimeter as a vertical measurement. Its sensitivity to horizontal position (the local terrain
  // slope) is not used to update x and y: with hundreds of metres of horizontal error the terrain
  // correlation is multimodal and an EKF diverges. Instead the horizontal uncertainty projected
  // through the slope is added to the measurement variance (a "consider" treatment).
  // corr_factor: the slope error changes only as the lander moves over the terrain, so consecutive
  // readings share it; the consider term is inflated by (correlation time / sample interval).
  void update_altimeter(const Terrain& T, double z_meas, double sigma, double corr_factor) {
    const Vec3 r = x.segment<3>(0);
    const Eigen::Vector2d gr = T.grad(r.x(), r.y());
    MatX H = MatX::Zero(1, 9);
    H(0, 2) = 1.0;
    VecX innov(1);
    innov(0) = z_meas - h_alt(T, r);
    MatX R(1, 1);
    R(0, 0) = sigma * sigma + corr_factor * gr.dot(P.block<2, 2>(0, 0) * gr);
    update(innov, H, R);
  }

  // All craters of one image in a single update. The attitude error is common to every crater in
  // the image, so it appears as a fully correlated block in R.
  void update_craters(const std::vector<Vec3>& c_map, const std::vector<Eigen::Vector2d>& meas,
                      const std::vector<int>& uses, double sig_pix, double sig_map, double sig_att) {
    const int n = static_cast<int>(c_map.size());
    if (n == 0) return;
    const Vec3 r = x.segment<3>(0);
    VecX innov(2 * n);
    MatX H = MatX::Zero(2 * n, 9);
    MatX R = MatX::Zero(2 * n, 2 * n);
    for (int i = 0; i < n; ++i) {
      const double d = r.z() - c_map[i].z();
      const Eigen::Vector2d pred = h_crater(r, c_map[i]);
      innov.segment<2>(2 * i) = meas[i] - pred;
      H(2 * i, 0) = -1.0 / d;
      H(2 * i, 2) = -pred.x() / d;
      H(2 * i + 1, 1) = -1.0 / d;
      H(2 * i + 1, 2) = -pred.y() / d;
      // catalog error: variance grows with the number of times this crater was already used
      const double var = sig_pix * sig_pix + (1.0 + uses[i]) * (sig_map / d) * (sig_map / d);
      R(2 * i, 2 * i) += var;
      R(2 * i + 1, 2 * i + 1) += var;
    }
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        R(2 * i, 2 * j) += sig_att * sig_att;
        R(2 * i + 1, 2 * j + 1) += sig_att * sig_att;
      }
    update(innov, H, R);
  }
};

// ---------------------------------------------------------------------------------------------
// One closed-loop descent: truth, sensors, filter, guidance on the estimate.
struct Sample {
  double t;
  Vec9 err;     // x_true - x_hat
  Vec9 sigma;   // sqrt(diag P)
  double nees;  // err' P^-1 err
  int n_craters;
};

struct Result {
  std::vector<Sample> log;  // 1 Hz
  Vec3 r_true_final, v_true_final;
  Vec3 r_target;
  std::vector<Vec3> traj_true;  // 1 Hz, for plotting
};

inline Result run_descent(const Config& cfg, const Terrain& T, const CraterMap& map, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  auto randn3 = [&](double s) { return Vec3(s * N(rng), s * N(rng), s * N(rng)); };

  const Vec3 g(0, 0, -kGMoon);
  const Vec3 rf(0.0, 0.0, T.height(0.0, 0.0) + cfg.hover_alt);

  // truth
  Vec3 r = cfg.r0, v = cfg.v0;
  Vec3 bias = randn3(cfg.sig_b0);
  std::vector<Vec3> craters_true(map.pos.size());
  for (size_t i = 0; i < map.pos.size(); ++i)
    craters_true[i] = map.pos[i] + Vec3(cfg.sig_map * N(rng), cfg.sig_map * N(rng), 0.0);

  // filter initialised with the orbit-determination estimate
  Ekf ekf;
  ekf.x.segment<3>(0) = r + Vec3(cfg.sig_r0.x() * N(rng), cfg.sig_r0.y() * N(rng), cfg.sig_r0.z() * N(rng));
  ekf.x.segment<3>(3) = v + randn3(cfg.sig_v0);
  ekf.x.segment<3>(6).setZero();
  ekf.P.setZero();
  for (int i = 0; i < 3; ++i) {
    ekf.P(i, i) = cfg.sig_r0(i) * cfg.sig_r0(i);
    ekf.P(3 + i, 3 + i) = cfg.sig_v0 * cfg.sig_v0;
    ekf.P(6 + i, 6 + i) = cfg.sig_b0 * cfg.sig_b0;
  }

  Result res;
  res.r_target = rf;
  Vec3 a_cmd = Vec3::Zero();
  const int n_steps = static_cast<int>(std::round(cfg.t_final / cfg.dt_imu));
  const int k_guid = static_cast<int>(std::round(cfg.dt_guid / cfg.dt_imu));
  const int k_alt = static_cast<int>(std::round(cfg.dt_alt / cfg.dt_imu));
  const int k_cam = static_cast<int>(std::round(cfg.dt_cam / cfg.dt_imu));
  const int k_log = static_cast<int>(std::round(1.0 / cfg.dt_imu));
  int last_n_craters = 0;
  std::vector<int> crater_uses(map.pos.size(), 0);

  for (int k = 0; k <= n_steps; ++k) {
    const double t = k * cfg.dt_imu;

    // ---- sensors and updates at their rates
    if (cfg.use_altimeter && k % k_alt == 0 && h_alt(T, r) < cfg.alt_max) {
      const double sigma = std::hypot(cfg.sig_alt, cfg.sig_dem);
      ekf.update_altimeter(T, h_alt(T, r) + sigma * N(rng), sigma, cfg.alt_corr_time / cfg.dt_alt);
    }
    if (cfg.use_craters && k % k_cam == 0) {
      // craters in the field of view and the detectable height band; least-used craters first, so
      // the filter keeps drawing fresh, independent catalog errors
      std::vector<std::pair<std::pair<int, double>, size_t>> vis;
      for (size_t i = 0; i < craters_true.size(); ++i) {
        const double d = r.z() - craters_true[i].z();
        if (d < cfg.cam_h_min || d > cfg.cam_h_max) continue;
        const Eigen::Vector2d uv = h_crater(r, craters_true[i]);
        const double off = std::atan(uv.norm());
        if (off < cfg.fov_half) vis.push_back({{crater_uses[i], off}, i});
      }
      std::sort(vis.begin(), vis.end());
      if (static_cast<int>(vis.size()) > cfg.max_craters) vis.resize(cfg.max_craters);
      const double att_u = cfg.sig_att * N(rng), att_v = cfg.sig_att * N(rng);  // common to the image
      std::vector<Vec3> cm;
      std::vector<Eigen::Vector2d> z;
      std::vector<int> uses;
      for (auto& p : vis) {
        Eigen::Vector2d uv = h_crater(r, craters_true[p.second]);
        uv += Eigen::Vector2d(att_u + cfg.sig_pix * N(rng), att_v + cfg.sig_pix * N(rng));
        cm.push_back(map.pos[p.second]);
        z.push_back(uv);
        uses.push_back(crater_uses[p.second]);
        ++crater_uses[p.second];
      }
      ekf.update_craters(cm, z, uses, cfg.sig_pix, cfg.sig_map * cfg.map_inflation, cfg.sig_att);
      last_n_craters = static_cast<int>(vis.size());
    } else if (!cfg.use_craters) {
      last_n_craters = 0;
    }

    // ---- log at 1 Hz
    if (k % k_log == 0) {
      Vec9 xt;
      xt << r, v, bias;
      Sample s;
      s.t = t;
      s.err = xt - ekf.x;
      s.sigma = ekf.P.diagonal().cwiseSqrt();
      s.nees = s.err.dot(ekf.P.ldlt().solve(s.err));
      s.n_craters = last_n_craters;
      res.log.push_back(s);
      res.traj_true.push_back(r);
    }
    if (k == n_steps) break;

    // ---- guidance on the estimated state
    const double tgo = cfg.t_final - t;
    if (k % k_guid == 0 && tgo > 1.0) {
      a_cmd = zem_zev(ekf.x.segment<3>(0), ekf.x.segment<3>(3), rf, cfg.vf, tgo);
      const double n = a_cmd.norm();
      if (n > cfg.a_max) a_cmd *= cfg.a_max / n;
    }

    // ---- truth propagation (constant acceleration over the step)
    const Vec3 f_true = a_cmd + Vec3(a_cmd.x() * cfg.thrust_err * N(rng), a_cmd.y() * cfg.thrust_err * N(rng),
                                     a_cmd.z() * cfg.thrust_err * N(rng));
    const Vec3 acc = f_true + g;
    r += v * cfg.dt_imu + 0.5 * acc * cfg.dt_imu * cfg.dt_imu;
    v += acc * cfg.dt_imu;
    bias += randn3(cfg.q_bias * std::sqrt(cfg.dt_imu));

    // ---- IMU and filter propagation
    const Vec3 f_meas = f_true + bias + randn3(cfg.sig_acc);
    ekf.propagate(f_meas, cfg.dt_imu, cfg.sig_acc, cfg.q_bias);
  }
  res.r_true_final = r;
  res.v_true_final = v;
  return res;
}

}  // namespace trn
