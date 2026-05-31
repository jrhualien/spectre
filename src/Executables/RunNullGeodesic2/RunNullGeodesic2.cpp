// Distributed under the MIT License.
// See LICENSE.txt for details.

// 1 Photon
// make -j8 RunNullGeodesic2
// $SPECTRE_HOME/build_release/bin/RunNullGeodesic2
// rm -f RunNullGeodesic2.h5 && $SPECTRE_HOME/build_release/bin/RunNullGeodesic2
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
        // 核心幾何安全判定：將 Kerr-Schild 座標下的實際 r 值計算移至迴圈開頭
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

        // 【新增】計算當地觀測者測量到的局部能量 (E_local = alpha * P^0)
        double current_e_local = lapse.get() * current_p0.get();

        // 將所有當下數據打包成一個 vector 記錄下來（替換為 current_e_local）
        trajectory_data.push_back({
            t,
            current_state.x[0], current_state.x[1], current_state.x[2],
            current_state.pi[0], current_state.pi[1], current_state.pi[2],
            current_e_local, current_rel_err_energy, current_rel_err_Lz,
            current_r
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

        // 視界攔截機制
        if (current_r <= r_plus) {
            std::cout << " 光子已穿過外事件視界 (r = " << current_r
                      << " <= r+ = " << r_plus << ")，終止積分演化。\n";
            break;
        }

        // 第 1 步 (k1)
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

        // 第 2 步 (k2)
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

        // 第 3 步 (k3)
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

        // 第 4 步 (k4)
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

        // 核心加權更新 (位置與動量步進)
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

        // 計算物理守恆量 E 與 Lz
        double pi_sq = 0.0;
        double beta_pi = 0.0;
        for (size_t i = 0; i < Dim; ++i) {
            beta_pi += shift.get(i) * current_state.pi[i];
            for (size_t j = 0; j < Dim; ++j) {
                pi_sq += inv_spatial_metric.get(i, j)
                        * current_state.pi[i] * current_state.pi[j];
            }
        }
        // 同樣完美對應 E = \alpha * E_{local} - \beta^i \pi_i
        double true_energy = lapse.get() * std::sqrt(pi_sq) - beta_pi;
        double true_Lz = current_state.x[0] * current_state.pi[1]
                        - current_state.x[1] * current_state.pi[0];

        // 計算相對誤差 (Relative Error)
        // double rel_err_energy
        //         = std::abs((true_energy - initial_energy) / initial_energy);
        // double rel_err_Lz
        //         = std::abs((true_Lz - initial_Lz) / initial_Lz);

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
// 3. 主程式進入點
// ============================================================================
int main() {
    // 設定高解析度時間步進
    double t_start = 0.0;
    double t_end   = 100.0;
    double dt      = 0.001;

    // 設定黑洞物理參數 (Kerr-Schild 背景)
    double black_hole_mass = 1.0;
    std::array<double, 3> black_hole_spin = {{0.0, 0.0, 0.7}};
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
    std::cout << "Event Horizon r+: " << r_plus << "\n\n";
    std::cout << "=========================================================\n";

    // =========================================================================
    // 物理初始值設定：Kerr 順向不穩定光子環 (Prograde Photon Ring) 臨界解
    // =========================================================================
    double target_energy = 1.0;

    PhotonState init_state;
    // 1. 將光子放在 x = 6.0M 處，這遠大於視界，絕對不會被誤殺
    init_state.x[0] = 10.000000;
    init_state.x[1] = 5.20*M;
    init_state.x[2] = 0.000000;

    // 2. 給定前進方向：我們讓它稍微往內切 (-0.4)，同時帶有強烈的切向繞轉動量 (1.0)
    init_state.pi[0] =  -1.0000; // \Pi_x < 0，代表光子一開始會一邊向黑洞靠近
    init_state.pi[1] =  0.0000; // \Pi_y > 0，提供足夠的角動量讓它在近處繞行
    init_state.pi[2] =  0.000000; // \Pi_z = 0，鎖定在赤道面

    // =========================================================================
    // 初始動量「光速條件」自動校正機制 (Null Condition Corrector)
    // =========================================================================
    using tags_list = tmpl::list<
        gr::Tags::Lapse<double>,
        gr::Tags::Shift<double, Dim, FrameType>,
        gr::Tags::InverseSpatialMetric<double, Dim, FrameType>>;

    const auto init_vars
        = kerr_space.variables(init_state.x, 0.0, tags_list{});
    const auto& lapse
        = get<gr::Tags::Lapse<double>>(init_vars);
    const auto& shift
        = get<gr::Tags::Shift<double, Dim, FrameType>>(init_vars);
    const auto& inv_spatial_metric
    = get<gr::Tags::InverseSpatialMetric<double, Dim, FrameType>>(init_vars);

    // 計算粗略動量下的幾何內積
    double pi_sq = 0.0;
    double beta_pi = 0.0;
    for (size_t i = 0; i < Dim; ++i) {
        beta_pi += shift.get(i) * init_state.pi[i];
        for (size_t j = 0; j < Dim; ++j) {
            pi_sq += inv_spatial_metric.get(i, j)
                    * init_state.pi[i] * init_state.pi[j];
        }
    }

    // 求解滿足 3+1 分解光速條件下，動量所需的縮放因子 k_factor
    // 方程：(target_E + k*beta_pi)^2 = k^2 * alpha^2 * pi_sq
    double A = lapse.get() * lapse.get() * pi_sq - beta_pi * beta_pi;
    double B = -2.0 * target_energy * beta_pi;
    double C = -target_energy * target_energy;

    double discriminant = B * B - 4.0 * A * C;
    double k_factor = (-B + std::sqrt(discriminant)) / (2.0 * A);

    std::cout << "--- 初始動量 Null Condition 校正報告 ---\n";
    std::cout << "期望守恆能量 Target E       : " << target_energy << "\n";
    std::cout << "自動計算光速修正因子 k_factor : " << k_factor << "\n";

    // 1. 強制重整化歸一，讓初始光子符合零測地線
    for (size_t i = 0; i < Dim; ++i) {
        init_state.pi[i] *= k_factor;
    }

    // 2. 使用校正後的新動量，重新計算時空幾何內積
    double new_beta_pi = 0.0;
    double new_pi_sq = 0.0;
    for (size_t i = 0; i < Dim; ++i) {
        new_beta_pi += shift.get(i) * init_state.pi[i];
        for (size_t j = 0; j < Dim; ++j) {
            new_pi_sq += inv_spatial_metric.get(i, j)
                        * init_state.pi[i] * init_state.pi[j];
        }
    }

    // 3. 計算 3+1 零測地線方程的左右兩側數值
    double lhs = (target_energy + new_beta_pi) * (target_energy + new_beta_pi);
    double rhs = lapse.get() * lapse.get() * new_pi_sq;
    double null_condition_residual = std::abs(lhs - rhs);

    // 4. 印出結果
    std::cout << std::setprecision(16);

    std::cout << "校正後新動量 pi_i (Covariant) : [";
    for (size_t i = 0; i < Dim; ++i) {
        std::cout << init_state.pi[i];
        if (i < Dim - 1) {
            std::cout << ", ";
        }
    }
    std::cout << "]\n";

    std::cout << "---------------------------------------------------------\n";
    std::cout << "------ Null constraint check ------\n";
    std::cout << "(E + beta^i * pi_i)^2 = alpha^2 * (gamma^ij * pi_i * pi_j)\n";

    std::cout << std::scientific;
    std::cout << "  - 方程左式 LHS (Scientific) : " << lhs << "\n";
    std::cout << "  - 方程右式 RHS (Scientific) : " << rhs << "\n";
    std::cout << "  - 物理約束殘差 (Scientific) : "
              << null_condition_residual << "\n";

    std::cout << std::hexfloat;
    std::cout << "  - 方程左式 LHS (Hexfloat)   : " << lhs << "\n";
    std::cout << "  - 方程右式 RHS (Hexfloat)   : " << rhs << "\n";
    std::cout << "  - 物理約束殘差 (Hexfloat)   : "
              << null_condition_residual << "\n";
    std::cout << "---------------------------------------------------------\n";

    std::cout << std::defaultfloat;

    // =========================================================================

    // 定義動態重力場幾何解的 Callback 閉包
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

        const auto kerr_vars = kerr_space.variables(x, 0.0, full_tags_list{});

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
    // 準備一個容器來儲存每一步的狀態：存放 11 個純數字
    // =========================================================================
    std::vector<std::vector<double>> trajectory_data;

    // 啟動步進器演化
    evolve_photon_rk4(t_start, t_end, dt,
                      init_state, r_plus, a, get_geometry_callback,
                      trajectory_data);

    // =========================================================================
    // 建立 H5 檔案並寫入數據
    // =========================================================================
    const std::string h5_filename = "RunNullGeodesic2.h5";

    // 建立 H5 檔案 (設定為可讀寫模式)
    h5::H5File<h5::AccessType::ReadWrite> h5_file(h5_filename);

    // 【修改】新增了 Kerr_r 的欄位名稱
    std::vector<std::string> legend{
        "Time", "X", "Y", "Z", "Pi_x", "Pi_y", "Pi_z",
        "E_local", "E RelErr", "Lz RelErr", "Kerr_r"
    };

    // 在 H5 檔案中插入一個 Dat 群組
    auto& dat_group = h5_file.insert<h5::Dat>("/Trajectory", legend);

    // 寫入數據
    for (const auto& data_point : trajectory_data) {
        dat_group.append(data_point);
    }

    std::cout << "# Trajectory results "
             "saved to /Trajectory in " << h5_filename << std::endl;

    // 【關鍵修正】：關閉目前的 /Trajectory 物件，讓後面的程式可以開啟新的物件
    h5_file.close_current_object();

    // =========================================================================
    // 【新增區塊】輸出黑洞參數到 HDF5 (/BlackHoleParameters.dat)
    // =========================================================================
    std::cout << "Writing Black Hole Parameters to HDF5..." << std::endl;

    auto& param_group = h5_file.insert<h5::Dat>("/BlackHoleParameters",
        std::vector<std::string>{"Mass", "Spin", "Horizon_r_plus"});

    param_group.append(std::vector<double>{M, a, r_plus});

    h5_file.close_current_object();

    // =========================================================================
    // 【新增區塊】輸出 3D 時空背景 (Lapse 與 Shift) 到 HDF5
    // =========================================================================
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
    grid_y.reserve(total_points); grid_z.reserve(total_points);
    grid_lapse.reserve(total_points);
    grid_shift_x.reserve(total_points);
    grid_shift_y.reserve(total_points);
    grid_shift_z.reserve(total_points);

    // 定義要向 KerrSchild 提取的變數清單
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

                // 打包成 SpECTRE 接受的座標張量
                tnsr::I<double, Dim, FrameType> coords{{{x, y, z}}};

                // 直接向上面已經建好的 kerr_space 呼叫此座標點的數值
                const auto volume_vars
                    = kerr_space.variables(coords, 0.0, volume_tags_list{});
                const auto& local_lapse
                    = get<gr::Tags::Lapse<double>>(volume_vars);
                const auto& local_shift
                    = get<gr::Tags::Shift<double, Dim, FrameType>>(volume_vars);

                // 存入陣列
                grid_x.push_back(x);
                grid_y.push_back(y);
                grid_z.push_back(z);
                grid_lapse.push_back(local_lapse.get());
                grid_shift_x.push_back(local_shift.get(0));
                grid_shift_y.push_back(local_shift.get(1));
                grid_shift_z.push_back(local_shift.get(2));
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

    std::cout << "# Background Volume generation complete. "
             "Saved to /BackgroundVolume" << std::endl;

    return 0;
}
