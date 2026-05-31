// Distributed under the MIT License.
// See LICENSE.txt for details.

// Multiple Photons with OpenMP
// make -j8 RunNullGeodesic3
// $SPECTRE_HOME/build_release/bin/RunNullGeodesic3
// rm -f RunNullGeodesic_Multi.h5
// && $SPECTRE_HOME/build_release/bin/RunNullGeodesic3
#include <cstddef>
#include <cmath>
#include <iostream>
#include <vector>
#include <functional>
#include <iomanip>

// SpECTRE 核心與張量基礎設施
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeWithValue.hpp"
#include "Utilities/TMPL.hpp"

// 引入通用相對論標籤 (Tags)
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
// 時空幾何解析解（Kerr-Schild ）
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"

// 零測地線 RHS 方程
#include "PointwiseFunctions/GeneralRelativity/NullGeodesic.hpp"

// 引入 H5 輸出所需的標頭檔
#include "IO/H5/File.hpp"
#include "IO/H5/Dat.hpp"
#include "IO/H5/AccessType.hpp"

using DataType = double;
constexpr size_t Dim = 3;
using FrameType = Frame::Inertial;

// ============================================================================
// 1. 資料結構與輔助函式
// ============================================================================

struct PhotonState {
    tnsr::I<DataType, Dim, FrameType> x;
    tnsr::i<DataType, Dim, FrameType> pi;
};

void update_state(PhotonState& state, const PhotonState& base, double factor,
                  const tnsr::I<DataType, Dim, FrameType>& dt_x,
                  const tnsr::i<DataType, Dim, FrameType>& dt_pi) {
    for (size_t i = 0; i < Dim; ++i) {
        state.x[i] = base.x[i] + factor * dt_x[i];
        state.pi[i] = base.pi[i] + factor * dt_pi[i];
    }
}

// ============================================================================
// 2. 核心 RK4 時間積分器
// ============================================================================
void evolve_photon_rk4(
    double start_time,
    double end_time,
    double dt,
    PhotonState init_state,
    double r_plus,
    double a,
    const std::function<void(
        const tnsr::I<DataType, Dim, FrameType>&,
        Scalar<DataType>*,
        tnsr::i<DataType, Dim, FrameType>*,
        tnsr::I<DataType, Dim, FrameType>*,
        tnsr::iJ<DataType, Dim, FrameType>*,
        tnsr::II<DataType, Dim, FrameType>*,
        tnsr::ijj<DataType, Dim, FrameType>*,
        tnsr::ii<DataType, Dim, FrameType>*
    )>& get_geometry_at_x,
    std::vector<std::vector<double>>& trajectory_data)
{
    double t = start_time;
    PhotonState current_state = init_state;

    PhotonState k1_deriv, k2_deriv, k3_deriv, k4_deriv;
    PhotonState temp_state;

    Scalar<DataType> current_p0{0.0};
    Scalar<DataType> current_dt_lnp0{0.0};

    Scalar<DataType> lapse;
    tnsr::i<DataType, Dim, FrameType> deriv_lapse;
    tnsr::I<DataType, Dim, FrameType> shift;
    tnsr::iJ<DataType, Dim, FrameType> deriv_shift;
    tnsr::II<DataType, Dim, FrameType> inv_spatial_metric;
    tnsr::ijj<DataType, Dim, FrameType> deriv_spatial_metric;
    tnsr::ii<DataType, Dim, FrameType> extrinsic_curvature;

    // =====================================================================
    // 取得初始狀態下的幾何與守恆量，作為計算相對誤差的基準
    // =====================================================================
    get_geometry_at_x(init_state.x, &lapse, &deriv_lapse, &shift, &deriv_shift,
        &inv_spatial_metric, &deriv_spatial_metric, &extrinsic_curvature);

    double init_pi_sq = 0.0;
    double init_beta_pi = 0.0;
    for (size_t i = 0; i < Dim; ++i) {
        init_beta_pi += shift.get(i) * init_state.pi[i];
        for (size_t j = 0; j < Dim; ++j) {
            init_pi_sq += inv_spatial_metric.get(i, j)
            * init_state.pi[i] * init_state.pi[j];
        }
    }
    // 這裡就是在計算 E = \alpha * E_{local} - \beta^i \pi_i
    double initial_energy
        = lapse.get() * std::sqrt(init_pi_sq) - init_beta_pi;
    double initial_Lz
        = init_state.x[0] * init_state.pi[1]
        - init_state.x[1] * init_state.pi[0];
    // =====================================================================

    std::cout << "=========================================================\n";
    std::cout << " 開始純 C++ 零測地線 RK4 軌跡積分演化 \n";
    std::cout << " 基準初始能量 (E) : " << initial_energy << "\n";
    std::cout << " 基準初始角動量 (Lz): " << initial_Lz << "\n";
    std::cout << "=========================================================\n";

    std::cout.setf(std::ios::fixed);
    std::cout.precision(6);

    // =====================================================================
    // 預先計算 t=0 時的 P^0，並初始化相對誤差變數
    // =====================================================================
    PhotonState dummy_deriv_init;
    gr::photon_geodesic_equation_with_constraint(
        make_not_null(&dummy_deriv_init.x), make_not_null(&dummy_deriv_init.pi),
        make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
        current_state.x, current_state.pi,
        lapse, deriv_lapse, shift, deriv_shift,
        inv_spatial_metric, deriv_spatial_metric, extrinsic_curvature
    );

    double current_rel_err_energy = 0.0;
    double current_rel_err_Lz = 0.0;

    while (t < end_time) {
        if (t + dt > end_time) {
            dt = end_time - t;
        }

        // ---------------------------------------------------------------------
        // Geometric safety check: compute the exact Kerr-Schild r coordinate
        // ---------------------------------------------------------------------
        double x_coord = current_state.x[0];
        double y_coord = current_state.x[1];
        double z_coord = current_state.x[2];

        double R_sq = x_coord * x_coord + y_coord * y_coord + z_coord * z_coord;
        double a_sq = a * a;

        double intermediate_val = R_sq - a_sq;
        double current_r_sq = 0.5 * (intermediate_val +
                std::sqrt(intermediate_val * intermediate_val
                + 4.0 * a_sq * z_coord * z_coord));
        double current_r = std::sqrt(current_r_sq);

        // Calculate local energy measured by
        // a Eulerian observer (E_local = \alpha * pˆ0)
        double current_e_local = lapse.get() * current_p0.get();

        // 將所有當下數據打包成一個 vector 記錄下來（替換為 current_e_local）
        trajectory_data.push_back({
            t,
            current_state.x[0], current_state.x[1], current_state.x[2],
            current_state.pi[0], current_state.pi[1], current_state.pi[2],
            current_e_local, current_rel_err_energy, current_rel_err_Lz,
            current_r,lapse.get(), shift.get(0), shift.get(1), shift.get(2)
        });

        // 完整觀測數據每隔一定步數輸出（替換終端機的標籤與數值）
        if (std::fmod(t + 1e-9, 0.05) < dt) {
            std::cout << "Time: " << t
                      << " | Pos: (" << current_state.x[0] << ", "
                                     << current_state.x[1] << ", "
                                     << current_state.x[2] << ")"
                      << " | Kerr_r: " << current_r
                      << " | E_local: " << current_e_local
                      << " | E RelErr: "
                      << std::scientific << current_rel_err_energy << std::fixed
                << " | Lz RelErr: "
                << std::scientific << current_rel_err_Lz << std::fixed << "\n";
        }

        // Horizon penetration interception mechanism
       if (current_r <= r_plus) {
            std::cout << " Photon has crossed the outer event horizon (r = "
                      << current_r << " <= r+ = " << r_plus
                      << "), terminating integration.\n";
            break;
        }

        // Step 1: k1 evaluation at the current state
        // Invocation of the background geometry callback
        // within the RK4 loop (Substep k1)
        get_geometry_at_x(current_state.x, &lapse, &deriv_lapse
                        , &shift, &deriv_shift
                        , &inv_spatial_metric, &deriv_spatial_metric
                        , &extrinsic_curvature);

        gr::photon_geodesic_equation_with_constraint(
            make_not_null(&k1_deriv.x), make_not_null(&k1_deriv.pi),
            make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
            current_state.x, current_state.pi,
            lapse, deriv_lapse, shift, deriv_shift, inv_spatial_metric
                        , deriv_spatial_metric, extrinsic_curvature
        );

        // Step 2: k2 evaluation at the intermediate half-step
        update_state(temp_state, current_state
                        , 0.5 * dt, k1_deriv.x, k1_deriv.pi);
        get_geometry_at_x(temp_state.x, &lapse, &deriv_lapse
                        , &shift, &deriv_shift, &inv_spatial_metric
                        , &deriv_spatial_metric, &extrinsic_curvature);

        gr::photon_geodesic_equation_with_constraint(
            make_not_null(&k2_deriv.x), make_not_null(&k2_deriv.pi),
            make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
            temp_state.x, temp_state.pi,
            lapse, deriv_lapse, shift, deriv_shift, inv_spatial_metric
                        , deriv_spatial_metric, extrinsic_curvature
        );

        // Step 3: k3 evaluation at the updated half-step
        update_state(temp_state, current_state
                        , 0.5 * dt, k2_deriv.x, k2_deriv.pi);
        get_geometry_at_x(temp_state.x, &lapse, &deriv_lapse, &shift
                        , &deriv_shift, &inv_spatial_metric
                        , &deriv_spatial_metric, &extrinsic_curvature);

        gr::photon_geodesic_equation_with_constraint(
            make_not_null(&k3_deriv.x), make_not_null(&k3_deriv.pi),
            make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
            temp_state.x, temp_state.pi,
            lapse, deriv_lapse, shift, deriv_shift, inv_spatial_metric
                        , deriv_spatial_metric, extrinsic_curvature
        );

        // Step 4: k4 evaluation at the full-step
        update_state(temp_state, current_state, dt, k3_deriv.x, k3_deriv.pi);
        get_geometry_at_x(temp_state.x, &lapse, &deriv_lapse, &shift
                        , &deriv_shift, &inv_spatial_metric
                        , &deriv_spatial_metric, &extrinsic_curvature);

        gr::photon_geodesic_equation_with_constraint(
            make_not_null(&k4_deriv.x), make_not_null(&k4_deriv.pi),
            make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
            temp_state.x, temp_state.pi,
            lapse, deriv_lapse, shift, deriv_shift, inv_spatial_metric
                        , deriv_spatial_metric, extrinsic_curvature
        );

        // Final weighted update for position and momentum vectors
        for (size_t i = 0; i < Dim; ++i) {
            current_state.x[i]  += (dt / 6.0) * (k1_deriv.x[i]
                    + 2.0 * k2_deriv.x[i]  + 2.0 * k3_deriv.x[i]
                    + k4_deriv.x[i]);
            current_state.pi[i] += (dt / 6.0) * (k1_deriv.pi[i]
                    + 2.0 * k2_deriv.pi[i] + 2.0 * k3_deriv.pi[i]
                    + k4_deriv.pi[i]);
        }

        t += dt;

        // =====================================================================
        // 數據最新同步區：重新評估當前位置的代數約束與幾何
        // =====================================================================
        get_geometry_at_x(current_state.x, &lapse, &deriv_lapse
                        , &shift, &deriv_shift, &inv_spatial_metric
                        , &deriv_spatial_metric, &extrinsic_curvature);

        // 重新評估測地線約束，確保 current_p0 的代數正確性
        PhotonState dummy_deriv;
        gr::photon_geodesic_equation_with_constraint(
            make_not_null(&dummy_deriv.x), make_not_null(&dummy_deriv.pi),
            make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
            current_state.x, current_state.pi,
            lapse, deriv_lapse, shift, deriv_shift, inv_spatial_metric
                        , deriv_spatial_metric, extrinsic_curvature
        );

        // Calculate physical constants of motion E and Lz along the trajectory
        double pi_sq = 0.0;
        double beta_pi = 0.0;
        for (size_t i = 0; i < Dim; ++i) {
            beta_pi += shift.get(i) * current_state.pi[i];
            for (size_t j = 0; j < Dim; ++j) {
                pi_sq += inv_spatial_metric.get(i, j)
                        * current_state.pi[i] * current_state.pi[j];
            }
        }
        // E = \alpha * E_{local} - \beta^i \pi_i
        double true_energy = lapse.get() * std::sqrt(pi_sq) - beta_pi;
        double true_Lz = current_state.x[0] * current_state.pi[1]
                        - current_state.x[1] * current_state.pi[0];

        // Compute relative errors with respect to the t=0 baseline values
        // double rel_err_energy
        //  = std::abs((true_energy-initial_energy)/(initial_energy+1e-20));
        // double rel_err_Lz
        //     = std::abs((true_Lz - initial_Lz) / (initial_Lz + 1e-20));

        // 修改後 (保留正負號的原始誤差)：
        double rel_err_energy
                = (true_energy - initial_energy) / (initial_energy + 1e-20);
        double rel_err_Lz
                = (true_Lz - initial_Lz) / (initial_Lz + 1e-20);

        // 更新變數，供下一步的 trajectory_data.push_back 記錄使用
        current_rel_err_energy = rel_err_energy;
        current_rel_err_Lz = rel_err_Lz;

    }
    std::cout << "=========================================================\n";
    std::cout << " 模擬完成！\n";
    std::cout << "=========================================================\n";
}

// ============================================================================
// 在 main 外面定義這個函式
// 初始動量自動校正機制 (Null Condition Corrector)」打包成一個獨立的 C++ 函式。
// 因為你發射幾十顆光子，每顆光子都需要經過這個校正。
void enforce_null_condition(PhotonState& state,
                            double target_energy,
                            const gr::Solutions::KerrSchild& kerr_space) {
    using tags_list = tmpl::list<
        gr::Tags::Lapse<double>,
        gr::Tags::Shift<double, Dim, FrameType>,
        gr::Tags::InverseSpatialMetric<double, Dim, FrameType>>;

    // 取得當前座標的幾何量
    const auto init_vars = kerr_space.variables(state.x, 0.0, tags_list{});
    const auto& lapse = get<gr::Tags::Lapse<double>>(init_vars);
    const auto& shift = get<gr::Tags::Shift<double, Dim, FrameType>>(init_vars);
    const auto& inv_spatial_metric
    = get<gr::Tags::InverseSpatialMetric<double, Dim, FrameType>>(init_vars);

    // Calculate inner products and evaluate quadratic coefficients A, B, C
    double pi_sq = 0.0, beta_pi = 0.0;
    for (size_t i = 0; i < Dim; ++i) {
        beta_pi += shift.get(i) * state.pi[i];
        for (size_t j = 0; j < Dim; ++j) {
            pi_sq += inv_spatial_metric.get(i, j) * state.pi[i] * state.pi[j];
        }
    }
    double A = lapse.get() * lapse.get() * pi_sq - beta_pi * beta_pi;
    double B = -2.0 * target_energy * beta_pi;
    double C = -target_energy * target_energy;

    // Solve for the positive root k_factor
    double k_factor = (-B + std::sqrt(B * B - 4.0 * A * C)) / (2.0 * A);

    // Correct initial momentum
    for (size_t i = 0; i < Dim; ++i) {
        state.pi[i] *= k_factor;
    }
}

// ============================================================================
// 3D 網格(將其拉出 main 的 loop 迴圈外)
void generate_3d_background_volume(const gr::Solutions::KerrSchild& kerr_space,
                h5::H5File<h5::AccessType::ReadWrite>& h5_file) {
    std::cout << "\nCalculating 3D Background Volume..." << std::endl;

    // 1. 設定 3D Cube 網格參數 (將 int 改為 size_t)
    size_t N = 50;             // 解析度 50x50x50
    double box_size = 10.0;    // x, y, z 範圍從 -10 到 10
    double dx_grid = 2.0 * box_size / (N - 1);

    // 2. 準備儲存資料的陣列
    std::vector<double> grid_x, grid_y, grid_z;
    std::vector<double> grid_lapse, grid_shift_x, grid_shift_y, grid_shift_z;

    // 提前分配記憶體以加速 O(N^3) 迴圈
    size_t total_points = N * N * N; // 現在兩邊都是 size_t，警告消除！
    grid_x.reserve(total_points);
    grid_y.reserve(total_points);
    grid_z.reserve(total_points);
    grid_lapse.reserve(total_points);
    grid_shift_x.reserve(total_points);
    grid_shift_y.reserve(total_points);
    grid_shift_z.reserve(total_points);

    // Define tags required for macroscopic volume visualization
    using volume_tags_list = tmpl::list<
        gr::Tags::Lapse<double>,
        gr::Tags::Shift<double, Dim, FrameType>>;

    // 3. 三層迴圈進行空間採樣 (將迴圈變數 i, j, k 也改為 size_t)
    for (size_t i = 0; i < N; ++i) {
        double x = -box_size + i * dx_grid;
        for (size_t j = 0; j < N; ++j) {
            double y = -box_size + j * dx_grid;
            for (size_t k = 0; k < N; ++k) {
                double z = -box_size + k * dx_grid;

                // Evaluate geometry at each grid point
                // and store in pre-allocated arrays
                tnsr::I<double, Dim, FrameType> coords{{{x, y, z}}};

                // 直接向上面已經建好的 kerr_space 呼叫此座標點的數值
                const auto volume_vars
                    = kerr_space.variables(coords, 0.0, volume_tags_list{});

                // 存入陣列
                grid_x.push_back(x);
                grid_y.push_back(y);
                grid_z.push_back(z);
                grid_lapse.push_back(
                    get<gr::Tags::Lapse<double>>(volume_vars).get());
                grid_shift_x.push_back(
        get<gr::Tags::Shift<double, 3, Frame::Inertial>>(volume_vars).get(0));
                grid_shift_y.push_back(
        get<gr::Tags::Shift<double, 3, Frame::Inertial>>(volume_vars).get(1));
                grid_shift_z.push_back(
        get<gr::Tags::Shift<double, 3, Frame::Inertial>>(volume_vars).get(2));
            }
        }
    }

    // 4. 寫入背景資料至同一個 H5 檔案的另一個資料夾
    std::cout << "Writing Volume Data to HDF5..." << std::endl;
    auto& vol_group = h5_file.insert<h5::Dat>("/BackgroundVolume",
        std::vector<std::string>{"X", "Y", "Z",
        "Lapse", "ShiftX", "ShiftY", "ShiftZ"});

    // 將所有數據組裝成二維 vector，逐列寫入
    for (size_t idx = 0; idx < grid_x.size(); ++idx) {
        vol_group.append(std::vector<double>{
            grid_x[idx], grid_y[idx], grid_z[idx],
            grid_lapse[idx], grid_shift_x[idx],
            grid_shift_y[idx], grid_shift_z[idx]
        });
    }

    // 寫完後記得關閉當前物件
    h5_file.close_current_object();
    std::cout << "# Background Volume generation complete." << std::endl;
}


// ============================================================================
// 3. 主程式進入點
// ============================================================================
int main(int argc, char** argv) {
    // =========================================================================
    // 1. 積分與黑洞參數設定
    // =========================================================================
    double t_start = 0.0;
    double t_end   = 100.0;
    double dt      = 0.001;

    double black_hole_mass = 1.0;
    std::array<double, 3> black_hole_spin = {{0.0, 0.0, 0.0}};
    std::array<double, 3> black_hole_center = {{0.0, 0.0, 0.0}};

    using kerr_solution = gr::Solutions::KerrSchild;
    kerr_solution kerr_space(black_hole_mass,
                black_hole_spin, black_hole_center);

    double M = kerr_space.mass();
    const std::array<double, 3>& spin_vector = kerr_space.dimensionless_spin();
    double a = std::sqrt(spin_vector[0] * spin_vector[0] +
                         spin_vector[1] * spin_vector[1] +
                         spin_vector[2] * spin_vector[2]) * M;
    double r_plus = M + std::sqrt(M * M - a * a);

    std::cout << "=========================================================\n";
    std::cout << "--- 黑洞物理特徵與視界參數 ---\n";
    std::cout << "Mass (M)        : " << M << "\n";
    std::cout << "Spin Param (a)  : " << a << "\n";
    std::cout << "Event Horizon r+: " << r_plus << "\n";
    std::cout << "=========================================================\n";

    // =========================================================================
    // 2. 核心功能總開關 (透過 Terminal 指令控制)
    // =========================================================================
    bool RUN_BACKGROUND = false; // 預設：不重算背景
    bool RUN_PHOTONS    = true;  // 預設：計算光子

    // 解析終端機輸入的參數
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--run-bg") {
            RUN_BACKGROUND = true;
        } else if (arg == "--skip-photons") {
            RUN_PHOTONS = false;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [options]\n";
            std::cout << "Options:\n";
            std::cout << "  --run-bg        :"
                         "Generate 3D background volume to HDF5.\n";
            std::cout << "  --skip-photons  :"
                         "Do NOT calculate photon trajectories.\n";
            return 0; // 印出說明後直接結束程式
        } else {
            std::cout << "Unknown option: " << arg << "\n";
            std::cout << "Use --help to see available options.\n";
            return 1;
        }
    }

    std::cout << "=========================================================\n";
    std::cout << "Simulation Flags:\n";
    std::cout << "  RUN_BACKGROUND : "
              << (RUN_BACKGROUND ? "TRUE" : "FALSE") << "\n";
    std::cout << "  RUN_PHOTONS    : "
              << (RUN_PHOTONS ? "TRUE" : "FALSE") << "\n";
    std::cout << "=========================================================\n";


    // 建立並開啟 HDF5 檔案物件
    const std::string h5_filename = "RunNullGeodesic_Multi.h5";
    h5::H5File<h5::AccessType::ReadWrite> h5_file(h5_filename);

    // =========================================================================
    // 【新增】將黑洞物理參數寫入 HDF5 檔案
    // =========================================================================
    std::cout << "Saving Black Hole parameters to HDF5..." << std::endl;
    std::vector<std::string> param_legend{"Mass", "Spin_a", "Horizon_r_plus"};
    auto& param_group
            = h5_file.insert<h5::Dat>("/BlackHoleParameters", param_legend);

    // 將 M, a, r_plus 作為一筆資料寫入
    param_group.append(std::vector<double>{M, a, r_plus});
    h5_file.close_current_object();

    // =========================================================================
    // 3. 區塊一：3D 背景體積生成 (由開關控制) 【修改】
    // =========================================================================
    if (RUN_BACKGROUND) {
        // 呼叫拉到 main 外面的獨立函式，只跑這一次
        generate_3d_background_volume(kerr_space, h5_file);
    }

    // =========================================================================
    // 4. 定義動態重力場幾何解的 Callback 閉包 (光子積分演化必備，保留)
    // =========================================================================

    // Define the callback closure
    // to query the analytical Kerr-Schild background
    auto get_geometry_callback = [&kerr_space](
        const tnsr::I<DataType, Dim, FrameType>& x,
        Scalar<DataType>* lapse_ptr,
        tnsr::i<DataType, Dim, FrameType>* deriv_lapse,
        tnsr::I<DataType, Dim, FrameType>* shift_ptr,
        tnsr::iJ<DataType, Dim, FrameType>* deriv_shift,
        tnsr::II<DataType, Dim, FrameType>* inv_spatial_metric_ptr,
        tnsr::ijj<DataType, Dim, FrameType>* deriv_spatial_metric,
        tnsr::ii<DataType, Dim, FrameType>* extrinsic_curvature)
    {
        using full_tags_list = tmpl::list<
            gr::Tags::Lapse<DataType>,
            kerr_solution::DerivLapse<DataType, FrameType>,
            gr::Tags::Shift<DataType, Dim, FrameType>,
            kerr_solution::DerivShift<DataType, FrameType>,
            gr::Tags::InverseSpatialMetric<DataType, Dim, FrameType>,
            kerr_solution::DerivSpatialMetric<DataType, FrameType>,
            gr::Tags::ExtrinsicCurvature<DataType, Dim, FrameType>>;

        // Evaluate the analytical Kerr-Schild solution
        // at the given coordinate point x
        const auto kerr_vars = kerr_space.variables(x, 0.0, full_tags_list{});

        // Extract variables via SpECTRE Tags and assign to destination pointers
        *lapse_ptr = get<gr::Tags::Lapse<DataType>>(kerr_vars);
        *deriv_lapse
            = get<kerr_solution::DerivLapse<DataType, FrameType>>(kerr_vars);
        *shift_ptr
            = get<gr::Tags::Shift<DataType, Dim, FrameType>>(kerr_vars);
        *deriv_shift
            = get<kerr_solution::DerivShift<DataType, FrameType>>(kerr_vars);
        *inv_spatial_metric_ptr
    = get<gr::Tags::InverseSpatialMetric<DataType, Dim, FrameType>>(kerr_vars);
        *deriv_spatial_metric
    = get<kerr_solution::DerivSpatialMetric<DataType, FrameType>>(kerr_vars);
        *extrinsic_curvature
    = get<gr::Tags::ExtrinsicCurvature<DataType, Dim, FrameType>>(kerr_vars);
    };

    // =========================================================================
    // 5. 區塊二：多光子循序演化迴圈 (支援同心圓、直線與點光源模式)
    // =========================================================================
    if (RUN_PHOTONS) {

        // 計時開始
        auto start_time = std::chrono::high_resolution_clock::now();

        double target_energy = 1.0;

        std::vector<std::string> legend{
            "Time", "X", "Y", "Z", "Pi_x", "Pi_y", "Pi_z",
            "E_local", "E RelErr", "Lz RelErr", "Kerr_r",
            "Lapse", "ShiftX", "ShiftY", "ShiftZ"
        };

        size_t photon_id = 1;

        // =====================================================================
        // 💡 模式切換開關 (升級為整數選擇)
        // 0 -> 直角座標模式 (直線陣列平行發射 - 適應性網格加細 AMR)
        // 1 -> 極座標模式 (同心圓平行發射牆)
        // 2 -> 點光源模式 (模擬單一恆星，從一個點呈錐狀向黑洞發射)
        // =====================================================================

        int emission_mode = 0;

        // 共同的發射牆 X 座標定錨點 (適用於模式 0 與 1)
        double x_launch = 10.0;

        // ===========================================================
        if (emission_mode == 0) {
            std::cout
                    << "\nStarting Cartesian"
                    "line photon tracking (AMR mode)...\n";

            struct EmissionRegion {
                std::string name;
                double y_start;
                double y_end;
                size_t num_photons;
            };

            double z_constant = 0.0;

            // 擴充後的對稱發射區間 (從 Y = 10M 一路往下掃描到 Y = -10M)
            std::vector<EmissionRegion> regions = {
                // --- 上半部 (正 Y 方向) ---
                {"Direct (Outer) Top",  10.0 * M,  6.17 * M,  2},
                {"Lensed (Outer) Top",   6.17 * M,  5.23 * M, 5},
                {"Photon Ring Top",      5.23 * M,  5.19 * M, 4},
                {"Lensed (Inner) Top",   5.19 * M,  5.02 * M,  5},
                {"Direct (Inner) Top",   5.02 * M,  0.0 * M,   3},

                // --- 下半部 (負 Y 方向) ---
                {"Direct (Inner) Bottom",  0.0 * M, -5.02 * M,  3},
                {"Lensed (Inner) Bottom", -5.02 * M, -5.19 * M,  5},
                {"Photon Ring Bottom",    -5.19 * M, -5.23 * M, 4},
                {"Lensed (Outer) Bottom", -5.23 * M, -6.17 * M,  5},
                {"Direct (Outer) Bottom", -6.17 * M, -10.0 * M,  2}
            };

            for (const auto& reg : regions) {
                if (reg.num_photons == 0) continue;

                double dy = (reg.y_end - reg.y_start) / reg.num_photons;

                std::cout << "\nStarting Region [" << reg.name << "] : Y from "
                          << reg.y_start << " to " << reg.y_end
                          << " (" << reg.num_photons << " photons)\n";

                for (size_t p_idx = 0; p_idx < reg.num_photons; ++p_idx) {
                    double current_y = reg.y_start + (p_idx + 0.5) * dy;

                    PhotonState init_state;
                    init_state.x[0] = x_launch;
                    init_state.x[1] = current_y;
                    init_state.x[2] = z_constant;

                    init_state.pi[0] = -1.0000;
                    init_state.pi[1] = 0.0000;
                    init_state.pi[2] = 0.0000;

                    enforce_null_condition(init_state,
                             target_energy, kerr_space);

                    std::vector<std::vector<double>> trajectory_data;
                    evolve_photon_rk4(t_start, t_end, dt,
                            init_state, r_plus, a, get_geometry_callback,
                            trajectory_data);

                    std::string dataset_name
                                = "/Trajectory_" + std::to_string(photon_id);
                    auto& dat_group
                        = h5_file.insert<h5::Dat>(dataset_name, legend);

                    for (const auto& data_point : trajectory_data) {
                        dat_group.append(data_point);
                    }
                    h5_file.close_current_object();

                    std::cout << "  -> Photon "
                        << photon_id << " [" << reg.name << "] (Pt: " << p_idx
                        << ", Y=" << current_y
                        << ") complete. Saved to " << dataset_name << "\n";

                    photon_id++;
                }
            }
        }
        // ====================================================================
        else if (emission_mode == 1) {
            std::cout << "\nStarting concentric circle photon tracking\n";

            struct RadialRegion {
                std::string name;
                double r_start;
                double r_end;
                size_t num_rings;
                size_t pts_per_ring; // 允許不同半徑有不同密度的光子點數
            };

            // 定義徑向的自適應網格區間 (只需定義正向半徑，角度會自動掃描上下半部)
            std::vector<RadialRegion> regions = {
                // 這裡的 2.20 * M 是為了避開直接掉入視界內部的發射點
                {"Direct (Inner)",  2.20 * M,  5.02 * M,  0,  10},
                {"Lensed (Inner)",  5.02 * M,  5.19 * M,  0, 10},

                {"Photon Ring",     5.19 * M,  5.23 * M,  0, 10}, // 針對光子環極度加密

                // {"Lensed (Outer)",  5.23 * M,  6.17 * M,  10, 10},

                // for BH shadow
                {"Lensed (Outer)",  5.35 * M,  5.36 * M,  8, 20},

                {"Direct (Outer)",  6.17 * M, 10.00 * M,  0,  10}
            };

            for (const auto& reg : regions) {
                if (reg.num_rings == 0) continue;

                double dr = (reg.r_end - reg.r_start) / reg.num_rings;

                std::cout << "\nStarting Region [" << reg.name << "] : R from "
                          << reg.r_start << " to " << reg.r_end
                          << " (" << reg.num_rings << " rings)\n";

                for (size_t r_idx = 0; r_idx < reg.num_rings; ++r_idx) {
                    // 取區間的中心點作為當前所在半徑
                    double current_r = reg.r_start + (r_idx + 0.5) * dr;

                    for (size_t p_idx = 0; p_idx < reg.pts_per_ring; ++p_idx) {
                        double theta = 2.0 * M_PI * p_idx / reg.pts_per_ring;

                        double y_coord = current_r * std::cos(theta);
                        double z_coord = current_r * std::sin(theta);

                        PhotonState init_state;
                        init_state.x[0] = x_launch;
                        init_state.x[1] = y_coord;
                        init_state.x[2] = z_coord;

                        // 初始動量垂直射向黑洞
                        init_state.pi[0] = -1.0000;
                        init_state.pi[1] = 0.0000;
                        init_state.pi[2] = 0.0000;

                        enforce_null_condition(init_state,
                                     target_energy, kerr_space);

                        std::vector<std::vector<double>> trajectory_data;
                        evolve_photon_rk4(t_start, t_end, dt,
                                init_state, r_plus, a, get_geometry_callback,
                                trajectory_data);

                        std::string dataset_name
                            = "/Trajectory_" + std::to_string(photon_id);
                        auto& dat_group
                                = h5_file.insert<h5::Dat>(dataset_name, legend);

                        for (const auto& data_point : trajectory_data) {
                            dat_group.append(data_point);
                        }
                        h5_file.close_current_object();

                        std::cout << "  -> Photon " << photon_id
                        << " [" << reg.name << "] (Ring R=" << current_r
                        << ", Pt: " << p_idx
                        << ") complete. Saved to " << dataset_name << "\n";

                        photon_id++;
                    }
                }
            }
        }
        // ====================================================================
        else if (emission_mode == 2) {
            std::cout << "\nStarting Point Source (Star) photon tracking...\n";

            // 點光源（恆星）的空間座標
            double x_star = 10.0;
            double y_star = 0.0 * M;
            double z_star = 0.0 * M;

            // 光錐發射參數
            // 恆星向四面八方發光，但我們只模擬朝向黑洞發射的「一個圓錐角」範圍內的光子
            size_t num_cone_rings = 5;         // 錐體展開的圈數
            size_t pts_per_ring = 10;           // 每一圈的放射光束數量
            // 設定你想要的度數 (人類直覺)
            double cone_angle_degrees = 120.0;
            // 讓 C++ 自動換算成弧度 (給電腦計算用)
            double max_cone_angle = cone_angle_degrees * (M_PI / 180.0);
            double d_angle = max_cone_angle / num_cone_rings;

            for (size_t r_idx = 1; r_idx <= num_cone_rings; ++r_idx) {
                double current_theta = r_idx * d_angle; // 偏離 -X 軸的角度

                for (size_t p_idx = 0; p_idx < pts_per_ring; ++p_idx) {
                    double phi = 2.0 * M_PI * p_idx / pts_per_ring; // 圓周方向的方位角

                    PhotonState init_state;
                    // 所有光子都從恆星座標 (x_star, y_star, z_star) 誕生
                    init_state.x[0] = x_star;
                    init_state.x[1] = y_star;
                    init_state.x[2] = z_star;

                    // 動量呈圓錐狀散開 (主要朝向 -X 方向)
                    // 球座標轉換至動量空間
                    init_state.pi[0] = -std::cos(current_theta);
                    init_state.pi[1] = std::sin(current_theta) * std::cos(phi);
                    init_state.pi[2] = std::sin(current_theta) * std::sin(phi);

                    // 校正長度使其符合 null condition
                    enforce_null_condition(init_state,
                                     target_energy, kerr_space);

                    std::vector<std::vector<double>> trajectory_data;
                    evolve_photon_rk4(t_start, t_end, dt,
                            init_state, r_plus, a, get_geometry_callback,
                            trajectory_data);

                    std::string dataset_name
                            = "/Trajectory_" + std::to_string(photon_id);
                    auto& dat_group
                            = h5_file.insert<h5::Dat>(dataset_name, legend);

                    for (const auto& data_point : trajectory_data) {
                        dat_group.append(data_point);
                    }
                    h5_file.close_current_object();

                    std::cout << "  -> Photon "
                              << photon_id << " (Cone Ring: " << r_idx
                              << ", Pt: " << p_idx <<
                              ") complete. Saved to " << dataset_name << "\n";

                    photon_id++;
                }
            }
        }

        std::cout << "\nAll " << photon_id << " photons tracking finished.\n";

        // 計時結束
        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end_time - start_time;
        std::cout << "循序執行總耗時: " << elapsed.count() << " 秒\n";
    }

    return 0;
}
