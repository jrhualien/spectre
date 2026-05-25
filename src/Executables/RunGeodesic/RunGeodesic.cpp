// Distributed under the MIT License.
// See LICENSE.txt for details.


// Time like (from GeodesicAccelaration)
#include <cstddef>
#include <random>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <string>

#include "IO/H5/File.hpp"
#include "IO/H5/Dat.hpp"
#include "IO/H5/AccessType.hpp"
#include "Informer/InfoFromBuild.hpp"
#include "Options/Options.hpp"
#include "Parallel/Printf/Printf.hpp"

#include "DataStructures/BoostMultiArray.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "NumericalAlgorithms/OdeIntegration/OdeIntegration.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"
#include "PointwiseFunctions/GeneralRelativity/GeodesicAcceleration.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpacetimeMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/EqualWithinRoundoff.hpp"
#include "Utilities/StdArrayHelpers.hpp"

namespace {

// 用於中斷積分的自定義異常
struct HorizonCrossedException : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::array<tnsr::I<double, 3>, 2> state_to_tnsr(
    const std::array<double, 6>& state) {
  tnsr::I<double, 3> pos_tensor{{state[0], state[1], state[2]}};
  tnsr::I<double, 3> vel_tensor{{state[3], state[4], state[5]}};
  return {std::move(pos_tensor), std::move(vel_tensor)};
}

struct BoostGeodesicIntegrator {
  gr::Solutions::KerrSchild kerr_schild;
  void operator()(const std::array<double, 6>& state,
                  std::array<double, 6>& derivative_of_state,
                  const double /*time*/) const {
    const auto [position, velocity] = state_to_tnsr(state);
    const auto christoffel = get<
        gr::Tags::SpacetimeChristoffelSecondKind<double, 3, Frame::Inertial>>(
        kerr_schild.variables(
            position, 0.,
            tmpl::list<gr::Tags::SpacetimeChristoffelSecondKind<
                double, 3, Frame::Inertial>>{}));

    const auto geodesic_acc = gr::geodesic_acceleration(velocity, christoffel);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(derivative_of_state, i) = state.at(i + 3);
      gsl::at(derivative_of_state, i + 3) = geodesic_acc.get(i);
    }
  }
};

struct BoostObserver {
  std::vector<std::array<double, 6>>& states;
  std::vector<double>& times;
  double r_horizon; // 儲存視界半徑以供判斷

  void operator()(const std::array<double, 6>& state, double t) {
    // 計算徑向距離
    const double r = std::sqrt(state[0] * state[0] + state[1] * state[1] +
                               state[2] * state[2]);

    states.push_back(state);
    times.push_back(t);

    // 如果粒子進入視界 (預留 0.01% 的緩衝)，拋出異常中斷積分
    if (r <= r_horizon * 1.0001) {
      throw HorizonCrossedException("Target reached event horizon boundary.");
    }
  }
};

tnsr::a<double, 3> lower_four_velocity(
    const std::array<double, 6>& state,
    const gr::Solutions::KerrSchild& kerr_schild) {
  const auto [pos, vel] = state_to_tnsr(state);
  const auto spacetime_vars = kerr_schild.variables(
      pos, 0.,
      tmpl::list<gr::Tags::Lapse<double>,
                 gr::Tags::Shift<double, 3, Frame::Inertial>,
                 gr::Tags::SpatialMetric<double, 3, Frame::Inertial>>{});
  const auto spacetime_metric = gr::spacetime_metric(
      get<gr::Tags::Lapse<double>>(spacetime_vars),
      get<gr::Tags::Shift<double, 3, Frame::Inertial>>(spacetime_vars),
      get<gr::Tags::SpatialMetric<double, 3, Frame::Inertial>>(spacetime_vars));

  double temp = spacetime_metric.get(0, 0);
  for (size_t i = 0; i < 3; ++i) {
    temp += 2. * spacetime_metric.get(i + 1, 0) * vel.get(i);
    for (size_t j = 0; j < 3; ++j) {
      temp += spacetime_metric.get(i + 1, j + 1) * vel.get(i) * vel.get(j);
    }
  }
  const double u0 = sqrt(-1. / temp);
  const tnsr::A<double, 3> u{
      {u0, vel.get(0) * u0, vel.get(1) * u0, vel.get(2) * u0}};
  return tenex::evaluate<ti::a>(spacetime_metric(ti::a, ti::b) * u(ti::B));
}

void run_geodesic_simulation() {
  // 1. 設定黑洞參數
  const double mass = 1;
  const std::array<double, 3> spin{{0., 0., 0.7}};
  const std::array<double, 3> center{{0., 0., 0.}};
  gr::Solutions::KerrSchild kerr_schild(mass, spin, center);

  // 2. 計算事件視界半徑 r+ = M + sqrt(M^2 - a^2)
  const double a_mag
          = std::sqrt(spin[0]*spin[0] + spin[1]*spin[1] + spin[2]*spin[2]);
  const double r_plus
          = mass + std::sqrt(mass * mass - a_mag * a_mag);

  std::cout << "# Black Hole Mass: "
             << mass << ", Spin: " << a_mag << std::endl;
  std::cout << "# Calculated Event Horizon (r+): " << r_plus << std::endl;

  // 3. 設定初始狀態與積分參數
  const double t_max = 10000.0;
  // 初始位置與速度 (x, y, z, vx, vy, vz)
  std::array<double, 6> initial_state = {10.0, 0.0, 0.0, 0.0, 0.23, 0.25};

  std::vector<std::array<double, 6>> states{};
  std::vector<double> times{};
  BoostObserver observer{states, times, r_plus};

  // 4. 執行數值積分
  try {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 13
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#endif
    boost::numeric::odeint::integrate_adaptive(
        boost::numeric::odeint::make_controlled(
            1e-15, 1e-15,
      boost::numeric::odeint::runge_kutta_cash_karp54<std::array<double, 6>>()),
        BoostGeodesicIntegrator{kerr_schild}, initial_state, 0.0, t_max, 1e-5,
        observer);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 13
#pragma GCC diagnostic pop
#endif
    std::cout
      << "# Simulation reached t_max without crossing horizon." << std::endl;
  } catch (const HorizonCrossedException& e) {
    std::cout << "# Simulation terminated: "
              << e.what() << " at t = " << times.back() << std::endl;
  }

  // 5. 處理與儲存數據
  const std::string h5_filename = "GeodesicAnalysis.h5";
  h5::H5File<h5::AccessType::ReadWrite> h5_file(h5_filename);

  std::vector<std::string> legend{
      "Time", "X", "Y", "Z", "Energy", "AngularMomentum", "EnergyDiff",
      "AngularMomentumDiff", "HorizonRadius"};
  auto& dat_group = h5_file.insert<h5::Dat>("/Trajectory", legend);

  // 計算初始守恆量
  const auto initial_four_velocity
                = lower_four_velocity(initial_state, kerr_schild);
  const tnsr::A<double, 3> timelike_killing{{1., 0., 0., 0.}};
  const tnsr::A<double, 3> azimuthal_killing_initial{{0.
                            , initial_state[1], -initial_state[0], 0.}};

  const double initial_energy
                = get(dot_product(initial_four_velocity, timelike_killing));
  const double initial_angular_momentum
                = get(dot_product(initial_four_velocity
                          , azimuthal_killing_initial));

  for (size_t i = 0; i < states.size(); ++i) {
    const auto& state = states[i];
    const double current_time = times[i];

    const auto four_velocity = lower_four_velocity(state, kerr_schild);
    const double energy = get(dot_product(four_velocity, timelike_killing));
    const tnsr::A<double, 3> azimuthal_killing{{0., state[1], -state[0], 0.}};
    const double angular_momentum
                  = get(dot_product(four_velocity, azimuthal_killing));

    std::vector<double> row_data{
        current_time,
        state[0], state[1], state[2],
        energy,
        angular_momentum,
        std::abs(energy - initial_energy),
        std::abs(angular_momentum - initial_angular_momentum),
        r_plus // 將視界半徑每一列都存入，以便繪圖參考
    };
    dat_group.append(row_data);
  }
  std::cout << "# Results saved to " << h5_filename << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && (std::string(argv[1])
                == "--help" || std::string(argv[1]) == "-h")) {
    std::cout << "Usage:
                ./RunGeodesic\nIntegrates a geodesic
                in Kerr-Schild spacetime until t_max or horizon crossing.\n";
    return 0;
  }

  try {
    run_geodesic_simulation();
  } catch (const std::exception& e) {
    std::cerr << "Fatal Error: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
