// Monte Carlo study of lunar powered-descent navigation.
// Runs three sensor configurations (IMU only; IMU + altimeter; IMU + altimeter + crater TRN),
// N dispersed runs each, and writes CSV files for tools/plots.py.
//
// usage: monte_carlo [runs=500] [out_dir=results]
#include <trn/lunar_trn.hpp>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>

using namespace trn;

int main(int argc, char** argv) {
  const int runs = argc > 1 ? std::atoi(argv[1]) : 500;
  const std::string out = argc > 2 ? argv[2] : "results";
  mkdir(out.c_str(), 0755);
  struct stat st{};
  if (stat(out.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
    std::fprintf(stderr, "cannot use output folder '%s'\n", out.c_str());
    return 1;
  }

  const Terrain terrain;
  const CraterMap map = CraterMap::generate(terrain, 1500, 2026u);

  struct Case { const char* name; bool alt; bool cam; };
  const Case cases[] = {{"imu", false, false}, {"imu_alt", true, false}, {"imu_alt_trn", true, true}};

  // crater catalog and the nominal ground track, for the map figure
  {
    FILE* f = std::fopen((out + "/craters.csv").c_str(), "w");
    std::fprintf(f, "x,y,z\n");
    for (auto& c : map.pos) std::fprintf(f, "%.2f,%.2f,%.2f\n", c.x(), c.y(), c.z());
    std::fclose(f);
  }

  FILE* fland = std::fopen((out + "/landing.csv").c_str(), "w");
  std::fprintf(fland, "case,run,dx,dy,dz,vx,vy,vz,est_err_x,est_err_y,est_err_z\n");

  for (const Case& cs : cases) {
    Config cfg;
    cfg.use_altimeter = cs.alt;
    cfg.use_craters = cs.cam;

    // accumulators per 1 Hz epoch
    std::vector<double> t;
    std::vector<Vec9> sum_e, sum_e2, sum_s2;
    std::vector<double> sum_nees, sum_ncr;
    FILE* ftr = std::fopen((out + "/traces_" + cs.name + ".csv").c_str(), "w");
    std::fprintf(ftr, "run,t,ex,ey,ez\n");

    for (int k = 0; k < runs; ++k) {
      const Result res = run_descent(cfg, terrain, map, 1000u + static_cast<unsigned>(k));
      if (t.empty()) {
        for (auto& s : res.log) t.push_back(s.t);
        sum_e.assign(t.size(), Vec9::Zero());
        sum_e2.assign(t.size(), Vec9::Zero());
        sum_s2.assign(t.size(), Vec9::Zero());
        sum_nees.assign(t.size(), 0.0);
        sum_ncr.assign(t.size(), 0.0);
      }
      for (size_t i = 0; i < res.log.size(); ++i) {
        const Sample& s = res.log[i];
        sum_e[i] += s.err;
        sum_e2[i] += s.err.cwiseProduct(s.err);
        sum_s2[i] += s.sigma.cwiseProduct(s.sigma);
        sum_nees[i] += s.nees;
        sum_ncr[i] += s.n_craters;
        if (k < 40) std::fprintf(ftr, "%d,%.1f,%.3f,%.3f,%.3f\n", k, s.t, s.err(0), s.err(1), s.err(2));
      }
      const Vec3 d = res.r_true_final - res.r_target;
      const Vec9& e = res.log.back().err;
      std::fprintf(fland, "%s,%d,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f\n", cs.name, k, d.x(), d.y(), d.z(),
                   res.v_true_final.x(), res.v_true_final.y(), res.v_true_final.z(), e(0), e(1), e(2));

      if (k == 0 && cs.cam) {  // nominal trajectory of the TRN case
        FILE* fn = std::fopen((out + "/nominal.csv").c_str(), "w");
        std::fprintf(fn, "t,x,y,z,n_craters\n");
        for (size_t i = 0; i < res.log.size(); ++i)
          std::fprintf(fn, "%.1f,%.2f,%.2f,%.2f,%d\n", res.log[i].t, res.traj_true[i].x(), res.traj_true[i].y(),
                       res.traj_true[i].z(), res.log[i].n_craters);
        std::fclose(fn);
      }
    }
    std::fclose(ftr);

    FILE* f = std::fopen((out + "/stats_" + cs.name + ".csv").c_str(), "w");
    std::fprintf(f, "t,mean_x,mean_y,mean_z,rms_x,rms_y,rms_z,rms_vx,rms_vy,rms_vz,sig_x,sig_y,sig_z,"
                    "sig_vx,sig_vy,sig_vz,sig_bx,sig_by,sig_bz,anees,n_craters\n");
    for (size_t i = 0; i < t.size(); ++i) {
      const Vec9 m = sum_e[i] / runs, rms = (sum_e2[i] / runs).cwiseSqrt(), sg = (sum_s2[i] / runs).cwiseSqrt();
      std::fprintf(f, "%.1f", t[i]);
      for (int j = 0; j < 3; ++j) std::fprintf(f, ",%.4f", m(j));
      for (int j = 0; j < 6; ++j) std::fprintf(f, ",%.4f", rms(j));
      for (int j = 0; j < 9; ++j) std::fprintf(f, ",%.6g", sg(j));
      std::fprintf(f, ",%.4f,%.2f\n", sum_nees[i] / runs, sum_ncr[i] / runs);
    }
    std::fclose(f);
    std::printf("%-12s %d runs done\n", cs.name, runs);
  }
  std::fclose(fland);
  return 0;
}
