// Distributed under the MIT License.
// See LICENSE.txt for details.

// #include "Framework/TestingFramework.hpp"

#include <cstddef>
#include <random>
#include <iostream>  // 負責輸出文字到螢幕，為了 std::cerr 和 std::cout
#include <iomanip>   // 負責控制數字精度（例如小數點後幾位）
#include <cmath>     // 為了 std::abs
#include "IO/H5/File.hpp"
#include "IO/H5/Dat.hpp"
#include "IO/H5/AccessType.hpp"
#include "Informer/InfoFromBuild.hpp"
#include "Options/Options.hpp"
#include "Options/ParseOptions.hpp"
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

std::array<tnsr::I<double, 3>, 2> state_to_tnsr(
    const std::array<double, 6>& state) {
  tnsr::I<double, 3> pos_tensor{{state[0], state[1], state[2]}};
  tnsr::I<double, 3> vel_tensor{{state[3], state[4], state[5]}};
  return {std::move(pos_tensor), std::move(vel_tensor)};
}
// -------------------------------------------------
// struct with interface conforming to a `System` as used in
// boost::numeric::odeint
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
      // EOM
    const auto geodesic_acc = gr::geodesic_acceleration(velocity, christoffel);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(derivative_of_state, i) = state.at(i + 3);
      gsl::at(derivative_of_state, i + 3) = geodesic_acc.get(i);
    }
  }
};
// -------------------------------------------------
// struct with interface conforming to an `Observer` as used in
// boost::numeric::odeint
struct BoostObserver {
  std::vector<std::array<double, 6>>& states;
  std::vector<double>& times;
  void operator()(const std::array<double, 6>& state, double t) {
    // 新增這行：設定輸出精度並印出數據
    // t 是時間, state[0,1,2] 是 x,y,z
    std::cout << std::scientific << std::setprecision(10) << t << " "
              << state[0] << " " << state[1] << " " << state[2] << std::endl;

    states.push_back(state);
    times.push_back(t);
  }
};

// -------------------------------------------------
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
  // the expression for u0 follows directly from u^i = u^0 * v^i and the
  // normalization of the four velocity
  const double u0 = sqrt(-1. / temp);
  const tnsr::A<double, 3> u{
      {u0, vel.get(0) * u0, vel.get(1) * u0, vel.get(2) * u0}};
  return tenex::evaluate<ti::a>(spacetime_metric(ti::a, ti::b) * u(ti::B));
}

// -------------------------------------------------
// checks that the conserved quantities due to the spacetime symmetries i.e.
// Killing vectors are conserved during geodesic evolution
void test_conserved_quantities_kerr_schild() {
  const double mass = 1.0;
  const std::array<double, 3> spin{{0., 0., 0.4}};
  const std::array<double, 3> center{{0., 0., 0.}};
  gr::Solutions::KerrSchild kerr_schild(mass, spin, center);

  const double t_max = 10000.0;

  // corresponds to a strongly perturbed circular orbit   // 初始值設定
  std::array<double, 6> initial_state = {
    20.0, 0.0, 0.0,  // Position [x, y, z]
    0.0,  0.25, 0.08  // Velocity [vx, vy, vz]
  };

  std::vector<std::array<double, 6>> states{};
  std::vector<double> times{};
  BoostObserver observer{states, times};

  // 這段 if 是專門為了 GCC 13 版本設計的，因為 Boost 和 GCC 13 確實不對盤
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 13
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#endif
  // 執行積分
  boost::numeric::odeint::integrate_adaptive(
      boost::numeric::odeint::make_controlled(
          1e-15, 1e-15,
          boost::numeric::odeint::runge_kutta_cash_karp54<
              std::array<double, 6>>()),
      BoostGeodesicIntegrator{kerr_schild}, initial_state, 0.0, t_max, 1e-5,
      observer);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 13
#pragma GCC diagnostic pop
#endif

  // --- H5 初始化 ---
  const std::string h5_filename = "GeodesicAnalysis.h5";
  // 建立檔案 (使用 ReadWrite)，SpECTRE 的 H5File 是一個 模板類別（Template Class）
  h5::H5File<h5::AccessType::ReadWrite> h5_file(h5_filename);
  // 定義資料表頭 (Legend)
  std::vector<std::string> legend{
      "Time", "X", "Y", "Z", "Energy", "AngularMomentum", "EnergyDiff",
      "AngularMomentumDiff"};
  // 在 H5 內建立一個資料表
  auto& dat_group = h5_file.insert<h5::Dat>("/Trajectory", legend);

  // -------------------------------------------------
  // 計算初始守恆量
  const auto initial_four_velocity =
      lower_four_velocity(initial_state, kerr_schild);

  // the two Killing vectors in Kerr-Schild coordinates
  const tnsr::A<double, 3> timelike_killing{{1., 0., 0., 0.}};
  const tnsr::A<double, 3> azimuthal_killing_initial{
      {0., initial_state[1], -initial_state[0], 0.}};

  const double initial_energy =
      get(dot_product(initial_four_velocity, timelike_killing));
  const double initial_angular_momentum =
      get(dot_product(initial_four_velocity, azimuthal_killing_initial));
  // -------------------------------------------------
  // --- 遍歷結果並寫入 ---
  for (size_t i = 0; i < states.size(); ++i){
    // 透過索引 i 取得當下的狀態與時間
    const auto& state = states[i];
    const double current_time = times[i];

    const auto four_velocity = lower_four_velocity(state, kerr_schild);
    const double energy = get(dot_product(four_velocity, timelike_killing));

    const tnsr::A<double, 3> azimuthal_killing{{0., state[1], -state[0], 0.}};
    const double angular_momentum =
        get(dot_product(four_velocity, azimuthal_killing));

    // 計算目前的能量與初始能量的差異
    double energy_diff = std::abs(energy - initial_energy);
    double am_diff = std::abs(angular_momentum - initial_angular_momentum);

    // 準備這一行的數據
    std::vector<double> row_data{
        current_time,
        state[0], state[1], state[2], // X, Y, Z
        energy,
        angular_momentum,
        energy_diff,
        am_diff
    };

    // 寫入 H5 檔案
    dat_group.append(row_data);

    // 同時檢查能量和角動量（原有的終端機警告邏輯，保留以便即時監控）
    if (energy_diff > 1e-10 || am_diff > 1e-10) {
        // 這裡可以選擇印出，或者保持安靜讓 H5 記錄就好
        std::cerr << "Warning: Conserved quantities not conserved! "
                  << "E_diff: " << energy_diff << ", L_diff: "
                  << am_diff << std::endl;
    }
    // -----------------------

    // 或者你可以直接把它們印出來觀察隨時間的演化
    // std::cout << "Energy Error: " << energy_diff << std::endl;
  }
}
}  // 這是 namespace

// -------------------------------------------------

// int main(int argc, char** argv) {
//     // 1. 初始化並解析命令行參數
//     // 這會攔截 --help，如果使用者輸入 --help，程式會印出說明並直接退出
//     try {
//       // // 法一，讀取 YAML 檔
//       // Options::Parser<tmpl::list<YourOptionList>> options(
//       //     "RunGeodesic: Integrates a geodesic in Kerr-Schild spacetime.");

//       // 法二，使用 tmpl::list<> (空列表) 代表不從 YAML 讀取任何自定義參數
//       // 這樣 options.parse_file_or_help 依然會幫你攔截 --help
//       Options::Parser<tmpl::list<>> options(
//           "RunGeodesic: Integrates a geodesic in Kerr-Schild spacetime.");

//       // 如果沒有輸入 --help，程式會繼續執行
//       options.parse_file_or_help(argc, argv);
//     } catch (const std::exception& e) {
//       // 如果發生解析錯誤（雖然現在是空的），印出錯誤
//       printf("Error during option parsing: %s\n", e.what());
//       return 1;
//     }

//     // 2. 之後才開始你的物理計算邏輯
//     // 這裡我們直接呼叫檔案裡已經寫好的測試函數
//     // 它會執行黑洞測地線的積分
//     std::cout << "# Time X Y Z" << std::endl; // 印出標題方便辨認
//     test_conserved_quantities_kerr_schild();
//     return 0;
// }

int main(int argc, char** argv) {
    // 簡單的 Help 檢查
    if (argc >= 2 &&
        (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "RunGeodesic: Integrates a geodesic in "
                     "Kerr-Schild spacetime.\n";
        std::cout << "Usage: ./RunGeodesic\n";
        return 0;
    }

    std::cout << "# Starting Physics Logic Test..." << std::endl;
    std::cout << "# Results will be saved to GeodesicAnalysis.h5" << std::endl;

    try {
        test_conserved_quantities_kerr_schild();
    } catch (const std::exception& e) {
        std::cerr << "Fatal Error during simulation: " << e.what() << std::endl;
        return 1;
    }

    std::cout << "# Simulation completed successfully." << std::endl;
    return 0;
}
