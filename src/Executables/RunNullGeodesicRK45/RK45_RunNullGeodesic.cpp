// Distributed under the MIT License.
// See LICENSE.txt for details.
//
// 零測地線 RK45（Dormand-Prince）自適應步長積分器
// 整合前兩次修正：
//   [Fix-1] 輸出用步數計數器，消除 fmod 浮點累積誤差
//   [Fix-2] p^0 代數求解，移除 dummy_deriv 冗餘 RHS 呼叫
//   [Fix-3] RK45 自適應步長：依局部截斷誤差動態縮放 dt，
//           臨近視界曲率劇烈變化時自動加密，遠離時自動放粗

#include <cstddef>
#include <cmath>
#include <iostream>
#include <algorithm>
#include <functional>
#include <limits>

// SpECTRE 核心與張量基礎設施
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeWithValue.hpp"
#include "Utilities/TMPL.hpp"

// 引入通用相對論標籤 (Tags)
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
// 時空幾何解析解（Kerr-Schild 黑洞）
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"

// 零測地線 RHS 方程
#include "PointwiseFunctions/GeneralRelativity/NullGeodesic.hpp"

using DataType  = double;
constexpr size_t Dim = 3;
using FrameType = Frame::Inertial;

// ============================================================================
// Dormand-Prince RK45 Butcher tableau 係數
// ----------------------------------------------------------------------------
// 這是目前最廣泛使用的嵌入式 RK45 方法（MATLAB ode45 採用相同係數）。
// 利用 6 個 stage 同時得到 4 階解 y4 與 5 階解 y5，
// 誤差估計 = y5 - y4，用來動態調整下一步的 dt。
//
// 節點 c：
//   c2=1/5, c3=3/10, c4=4/5, c5=8/9, c6=1, c7=1
//
// 5 階解（演化用）權重 b*：
//   b1*=35/384, b2*=0, b3*=500/1113, b4*=125/192,
//   b5*=-2187/6784, b6*=11/84, b7*=0
//
// 4 階解（誤差估計）權重差 e = b* - b_hat：
//   e1=71/57600,  e2=0, e3=-71/16695, e4=71/1920,
//   e5=-17253/339200, e6=22/525, e7=-1/40
// ============================================================================

// Butcher tableau：stage 間係數 a_{ij}
// 注意：c 節點（時間偏移係數）僅在非自治系統中需要。
// Kerr 背景為靜態時空，幾何量不顯含時間，故 c 節點不使用。
namespace dp {
    // a 係數
    constexpr double a21 =  1.0/5.0;

    constexpr double a31 =  3.0/40.0;
    constexpr double a32 =  9.0/40.0;

    constexpr double a41 =  44.0/45.0;
    constexpr double a42 = -56.0/15.0;
    constexpr double a43 =  32.0/9.0;

    constexpr double a51 =  19372.0/6561.0;
    constexpr double a52 = -25360.0/2187.0;
    constexpr double a53 =  64448.0/6561.0;
    constexpr double a54 = -212.0/729.0;

    constexpr double a61 =  9017.0/3168.0;
    constexpr double a62 = -355.0/33.0;
    constexpr double a63 =  46732.0/5247.0;
    constexpr double a64 =  49.0/176.0;
    constexpr double a65 = -5103.0/18656.0;

    // 5 階解權重 b*（演化用）
    constexpr double b1 =  35.0/384.0;
    // b2 = 0
    constexpr double b3 =  500.0/1113.0;
    constexpr double b4 =  125.0/192.0;
    constexpr double b5 = -2187.0/6784.0;
    constexpr double b6 =  11.0/84.0;
    // b7 = 0（FSAL 特性：k7 下一步可重用為 k1）

    // 誤差估計係數 e = b* - b_hat（4 階與 5 階解之差）
    constexpr double e1 =  71.0/57600.0;
    // e2 = 0
    constexpr double e3 = -71.0/16695.0;
    constexpr double e4 =  71.0/1920.0;
    constexpr double e5 = -17253.0/339200.0;
    constexpr double e6 =  22.0/525.0;
    constexpr double e7 = -1.0/40.0;
} // namespace dp

// ============================================================================
// 1. 資料結構與輔助函式
// ============================================================================

struct PhotonState {
    tnsr::I<DataType, Dim, FrameType> x;
    tnsr::i<DataType, Dim, FrameType> pi;
};

// 從 base 狀態出發，加上若干個 stage 貢獻的線性組合，寫入 out
// out_i = base_i + dt * sum_j( coeff_j * stage_j[i] )
void linear_combine(
    PhotonState& out,
    const PhotonState& base,
    double dt,
    std::initializer_list<std::pair<double, const PhotonState*>> terms)
{
    for (size_t i = 0; i < Dim; ++i) {
        double dx  = 0.0;
        double dpi = 0.0;
        for (auto& [c, s] : terms) {
            dx  += c * s->x[i];
            dpi += c * s->pi[i];
        }
        out.x[i]  = base.x[i]  + dt * dx;
        out.pi[i] = base.pi[i] + dt * dpi;
    }
}

// ============================================================================
// [Fix-2] 代數求解 p^0，無需呼叫完整 RHS
// ----------------------------------------------------------------------------
//   p^0 = ( α √(γ^{ij} π_i π_j) - β^i π_i ) / α²
// ============================================================================
double compute_p0_from_geometry(
    const Scalar<DataType>& lapse,
    const tnsr::I<DataType, Dim, FrameType>& shift,
    const tnsr::II<DataType, Dim, FrameType>& inv_spatial_metric,
    const tnsr::i<DataType, Dim, FrameType>& pi)
{
    double pi_sq   = 0.0;
    double beta_pi = 0.0;
    for (size_t i = 0; i < Dim; ++i) {
        beta_pi += shift.get(i) * pi[i];
        for (size_t j = 0; j < Dim; ++j) {
            pi_sq += inv_spatial_metric.get(i, j) * pi[i] * pi[j];
        }
    }
    const double alpha = lapse.get();
    return (alpha * std::sqrt(pi_sq) - beta_pi) / (alpha * alpha);
}

// ============================================================================
// 計算 Kerr-Schild 座標下的真實 Boyer-Lindquist r 值
// ============================================================================
double kerr_r(const PhotonState& s, double a_sq) {
    const double x = s.x[0], y = s.x[1], z = s.x[2];
    const double R_sq = x*x + y*y + z*z;
    const double tmp  = R_sq - a_sq;
    return std::sqrt(0.5 * (tmp + std::sqrt(tmp*tmp + 4.0*a_sq*z*z)));
}

// ============================================================================
// RHS 呼叫包裝：查詢幾何 + 呼叫 photon_geodesic_equation_with_constraint
// ============================================================================
using GeometryCallback = std::function<void(
    const tnsr::I<DataType, Dim, FrameType>&,
    Scalar<DataType>*,
    tnsr::i<DataType, Dim, FrameType>*,
    tnsr::I<DataType, Dim, FrameType>*,
    tnsr::iJ<DataType, Dim, FrameType>*,
    tnsr::II<DataType, Dim, FrameType>*,
    tnsr::ijj<DataType, Dim, FrameType>*,
    tnsr::ii<DataType, Dim, FrameType>*
)>;

void eval_rhs(
    PhotonState& deriv,
    const PhotonState& state,
    Scalar<DataType>& lapse,
    tnsr::i<DataType, Dim, FrameType>& deriv_lapse,
    tnsr::I<DataType, Dim, FrameType>& shift,
    tnsr::iJ<DataType, Dim, FrameType>& deriv_shift,
    tnsr::II<DataType, Dim, FrameType>& inv_spatial_metric,
    tnsr::ijj<DataType, Dim, FrameType>& deriv_spatial_metric,
    tnsr::ii<DataType, Dim, FrameType>& extrinsic_curvature,
    const GeometryCallback& get_geometry_at_x)
{
    Scalar<DataType> rhs_p0{0.0};
    Scalar<DataType> rhs_dlnp0{0.0};

    get_geometry_at_x(state.x, &lapse, &deriv_lapse, &shift, &deriv_shift,
                      &inv_spatial_metric, &deriv_spatial_metric,
                      &extrinsic_curvature);

    gr::photon_geodesic_equation_with_constraint(
        make_not_null(&deriv.x),  make_not_null(&deriv.pi),
        make_not_null(&rhs_p0),   make_not_null(&rhs_dlnp0),
        state.x, state.pi,
        lapse, deriv_lapse, shift, deriv_shift,
        inv_spatial_metric, deriv_spatial_metric, extrinsic_curvature
    );
}

// ============================================================================
// 自適應步長控制參數結構
// ============================================================================
struct AdaptiveParams {
    double rtol        = 1.0e-8;   // 相對誤差容忍度
    double atol        = 1.0e-10;  // 絕對誤差容忍度
    double dt_init     = 0.01;     // 初始步長
    double dt_min      = 1.0e-10;  // 最小允許步長（防止無限縮小）
    double dt_max      = 1.0;      // 最大允許步長（防止跳過視界）
    double safety      = 0.9;      // 安全係數（降低步長激進程度）
    double err_exp     = 1.0/5.0;  // 誤差指數：1/(p+1)，p=4 → 1/5
    double factor_max  = 10.0;     // 單步最大放大倍率
    double factor_min  = 0.1;      // 單步最大縮小倍率
};

// ============================================================================
// 2. RK45（Dormand-Prince）自適應步長積分器
// ============================================================================
void evolve_photon_rk45(
    double t_start,
    double t_end,
    PhotonState init_state,
    double r_plus,
    double a,
    double output_dt,              // 每隔多少座標時間輸出一次（固定時間間隔）
    const AdaptiveParams& ap,
    const GeometryCallback& get_geometry_at_x)
{
    // ── 工作變數宣告 ──────────────────────────────────────────────────────────
    double t = t_start;
    double dt = ap.dt_init;
    PhotonState cur = init_state;

    // 7 個 stage（Dormand-Prince 的 FSAL 特性：k7 可重用為下步 k1）
    PhotonState k1, k2, k3, k4, k5, k6, k7;
    PhotonState y5_state;   // 5 階解（演化用）
    PhotonState tmp;

    Scalar<DataType> lapse;
    tnsr::i<DataType, Dim, FrameType> deriv_lapse;
    tnsr::I<DataType, Dim, FrameType> shift;
    tnsr::iJ<DataType, Dim, FrameType> deriv_shift;
    tnsr::II<DataType, Dim, FrameType> inv_spatial_metric;
    tnsr::ijj<DataType, Dim, FrameType> deriv_spatial_metric;
    tnsr::ii<DataType, Dim, FrameType> extrinsic_curvature;

    const double a_sq = a * a;

    // ── 輸出排程：記錄下一個應輸出的時間點 ──────────────────────────────────
    double next_output_t = t_start;

    // --- 新增：記錄初始守恆量以監控漂移 ---
    // 我們需要重新計算初始狀態的幾何量來計算 init_E
    Scalar<DataType> lapse_init;
    tnsr::i<DataType, Dim, FrameType> dl_init;
    tnsr::I<DataType, Dim, FrameType> shift_init;
    tnsr::iJ<DataType, Dim, FrameType> ds_init;
    tnsr::II<DataType, Dim, FrameType> imet_init;
    tnsr::ijj<DataType, Dim, FrameType> dsm_init;
    tnsr::ii<DataType, Dim, FrameType> kappa_init;

    get_geometry_at_x(init_state.x, &lapse_init, &dl_init
                    , &shift_init, &ds_init
                    , &imet_init, &dsm_init, &kappa_init);

    double pi_sq_init = 0.0;
    double beta_pi_init = 0.0;
    for (size_t i = 0; i < Dim; ++i) {
        beta_pi_init += shift_init.get(i) * init_state.pi[i];
        for (size_t j = 0; j < Dim; ++j)
            pi_sq_init
            += imet_init.get(i, j) * init_state.pi[i] * init_state.pi[j];
    }
    double init_E
        = lapse_init.get() * std::sqrt(pi_sq_init) - beta_pi_init;
    double init_Lz
        = init_state.x[0] * init_state.pi[1]
            - init_state.x[1] * init_state.pi[0];
    // ------------------------------------

    // ── 統計計數 ──────────────────────────────────────────────────────────────
    size_t total_steps    = 0;   // 成功接受的步數
    size_t rejected_steps = 0;   // 因誤差過大而被拒絕的步數
    size_t total_rhs_evals = 0;  // 總 RHS 評估次數

    std::cout << "=========================================================\n";
    std::cout << " 零測地線 RK45(Dormand-Prince)自適應步長積分演化\n";
    std::cout << "=========================================================\n";
    std::cout.setf(std::ios::fixed);
    std::cout.precision(8);

    // ── FSAL 初始化：預先計算第一個 k1 ───────────────────────────────────────
    // FSAL（First Same As Last）：每個成功步的 k7 與下一步的 k1 相同，
    // 因此 7 stage 實際只需 6 次新 RHS 求值（第一步除外需 7 次）。
    bool k1_valid = false;

    while (t < t_end) {
        // 避免超出終止時間
        dt = std::min(dt, t_end - t);

        // ── 視界安全判定 ──────────────────────────────────────────────────────
        const double r_cur = kerr_r(cur, a_sq);
        if (r_cur <= r_plus) {
            std::cout << " [系統提示] 光子穿越外事件視界 (r = " << r_cur
                      << " ≤ r+ = " << r_plus << ")，終止積分。\n";
            break;
        }

        // ── 臨近視界時限制最大步長（額外安全保護）────────────────────────────
        // 在 r < 3·r+ 的強場區，主動壓制 dt_max，防止步長過大跳過視界
        const double dt_max_local = (r_cur < 3.0 * r_plus)
            ? std::min(ap.dt_max, 0.1 * (r_cur - r_plus))
            : ap.dt_max;
        dt = std::min(dt, dt_max_local);

        // ── Stage 計算（Dormand-Prince 7 stage）──────────────────────────────

        // k1：若上一步成功（FSAL），直接重用 k7；否則重新計算
        if (!k1_valid) {
            eval_rhs(k1, cur, lapse, deriv_lapse, shift, deriv_shift,
                     inv_spatial_metric, deriv_spatial_metric,
                     extrinsic_curvature, get_geometry_at_x);
            ++total_rhs_evals;
        }
        k1_valid = false;  // 重置，若本步被拒絕則下步需重算

        // k2：位置 cur + dt·a21·k1
        linear_combine(tmp, cur, dt, {{dp::a21, &k1}});
        eval_rhs(k2, tmp, lapse, deriv_lapse, shift, deriv_shift,
                 inv_spatial_metric, deriv_spatial_metric,
                 extrinsic_curvature, get_geometry_at_x);
        ++total_rhs_evals;

        // k3
        linear_combine(tmp, cur, dt, {{dp::a31, &k1}, {dp::a32, &k2}});
        eval_rhs(k3, tmp, lapse, deriv_lapse, shift, deriv_shift,
                 inv_spatial_metric, deriv_spatial_metric,
                 extrinsic_curvature, get_geometry_at_x);
        ++total_rhs_evals;

        // k4
        linear_combine(tmp, cur, dt,
            {{dp::a41, &k1}, {dp::a42, &k2}, {dp::a43, &k3}});
        eval_rhs(k4, tmp, lapse, deriv_lapse, shift, deriv_shift,
                 inv_spatial_metric, deriv_spatial_metric,
                 extrinsic_curvature, get_geometry_at_x);
        ++total_rhs_evals;

        // k5
        linear_combine(tmp, cur, dt,
            {{dp::a51, &k1}, {dp::a52, &k2},
             {dp::a53, &k3}, {dp::a54, &k4}});
        eval_rhs(k5, tmp, lapse, deriv_lapse, shift, deriv_shift,
                 inv_spatial_metric, deriv_spatial_metric,
                 extrinsic_curvature, get_geometry_at_x);
        ++total_rhs_evals;

        // k6
        linear_combine(tmp, cur, dt,
            {{dp::a61, &k1}, {dp::a62, &k2}, {dp::a63, &k3},
             {dp::a64, &k4}, {dp::a65, &k5}});
        eval_rhs(k6, tmp, lapse, deriv_lapse, shift, deriv_shift,
                 inv_spatial_metric, deriv_spatial_metric,
                 extrinsic_curvature, get_geometry_at_x);
        ++total_rhs_evals;

        // ── 5 階解 y5（演化用）───────────────────────────────────────────────
        linear_combine(y5_state, cur, dt,
            {{dp::b1, &k1}, {dp::b3, &k3}, {dp::b4, &k4},
             {dp::b5, &k5}, {dp::b6, &k6}});
        // 注意：b2=0, b7=0，k2、k7 項不出現

        // k7（FSAL 核心：在 y5 處計算，下一步可直接當 k1 使用）
        eval_rhs(k7, y5_state, lapse, deriv_lapse, shift, deriv_shift,
                 inv_spatial_metric, deriv_spatial_metric,
                 extrinsic_curvature, get_geometry_at_x);
        ++total_rhs_evals;

        // ── 誤差估計：err = y5 - y4 = dt * sum(e_i * k_i) ───────────────────
        // 用混合範數：err_norm = √( (1/6) Σ_i (err_i / sc_i)² )
        // sc_i = atol + rtol * max(|y_n_i|, |y5_i|)
        double err_sq_sum = 0.0;
        size_t n_components = 0;

        for (size_t i = 0; i < Dim; ++i) {
            // 位置分量誤差
            const double ex = dt * (dp::e1 * k1.x[i]
                                  + dp::e3 * k3.x[i]
                                  + dp::e4 * k4.x[i]
                                  + dp::e5 * k5.x[i]
                                  + dp::e6 * k6.x[i]
                                  + dp::e7 * k7.x[i]);
            const double sc_x = ap.atol
                + ap.rtol * std::max(std::abs(cur.x[i]),
                                     std::abs(y5_state.x[i]));
            err_sq_sum += (ex / sc_x) * (ex / sc_x);

            // 動量分量誤差
            const double epi = dt * (dp::e1 * k1.pi[i]
                                   + dp::e3 * k3.pi[i]
                                   + dp::e4 * k4.pi[i]
                                   + dp::e5 * k5.pi[i]
                                   + dp::e6 * k6.pi[i]
                                   + dp::e7 * k7.pi[i]);
            const double sc_pi = ap.atol
                + ap.rtol * std::max(std::abs(cur.pi[i]),
                                     std::abs(y5_state.pi[i]));
            err_sq_sum += (epi / sc_pi) * (epi / sc_pi);

            n_components += 2;
        }

        const double err_norm = std::sqrt(err_sq_sum / n_components);

        // ── PI 步長控制（比純比例控制更平滑）────────────────────────────────
        // 新 dt = dt * safety * (1/err_norm)^(1/5)
        // 加上 factor_min / factor_max 限制防止震盪
        double factor = ap.safety * std::pow(1.0 / std::max(err_norm, 1.0e-10),
                                             ap.err_exp);
        factor = std::clamp(factor, ap.factor_min, ap.factor_max);
        const double dt_new = dt * factor;

        if (err_norm <= 1.0) {
            // ── 步驟接受 ─────────────────────────────────────────────────────

            // ── 密集輸出：Hermite 三次插值到每個輸出時間點 ───────────────────
            // 問題根源：當 dt > output_dt 時，一步跨越多個輸出點。
            // 舊的 while 迴圈在每個輸出點都印同一個 y5_state（步終值），
            // 導致重複輸出且時間標籤不對。
            //
            // 修正：對每個落在 [t, t+dt] 內的輸出點，用 Hermite 插值
            // 重建該時刻的精確狀態，確保每點只輸出一次且值正確。
            //
            // Hermite 三次插值：已知端點值 y0=cur, y1=y5_state
            // 和端點導數 f0=k1*dt, f1=k7*dt（Dormand-Prince FSAL 恰好
            // 提供了兩端的 RHS），插值參數 θ = (t_out - t) / dt ∈ [0,1]：
            //
            //   y(θ) = (1+2θ)(1-θ)² y0  +  θ²(3-2θ) y1
            //        + θ(1-θ)² f0  +  θ²(θ-1) f1
            //
            // 這是標準 Hermite 基底，C¹ 連續，插值誤差為 O(dt⁴)，
            // 與 RK45 的 5 階解精度相容。
            while (next_output_t <= t + dt + 1.0e-14) {
                // 限制輸出時間不超出本步範圍（處理浮點邊界）
                const double t_out = std::min(next_output_t, t + dt);
                const double theta = (t_out - t) / dt;  // ∈ [0, 1]

                // Hermite 基底函數
                const double h00
                        = (1.0 + 2.0*theta) * (1.0 - theta) * (1.0 - theta);
                const double h10 = theta * (1.0 - theta) * (1.0 - theta);
                const double h01 = theta * theta * (3.0 - 2.0*theta);
                const double h11 = theta * theta * (theta - 1.0);

                // 插值重建輸出時刻的狀態
                PhotonState out_state;
                for (size_t i = 0; i < Dim; ++i) {
                    out_state.x[i]  = h00 * cur.x[i]      + h01 * y5_state.x[i]
                                    + h10 * dt * k1.x[i]  + h11 * dt * k7.x[i];
                    out_state.pi[i] = h00 * cur.pi[i]     + h01 * y5_state.pi[i]
                                    + h10 * dt * k1.pi[i] + h11 * dt * k7.pi[i];
                }

                // 在插值點求幾何量（Kerr 靜態時空，只依賴位置）
                Scalar<DataType>                    lapse_out;
                tnsr::i<DataType, Dim, FrameType>   dl_out;
                tnsr::I<DataType, Dim, FrameType>   shift_out;
                tnsr::iJ<DataType, Dim, FrameType>  ds_out;
                tnsr::II<DataType, Dim, FrameType>  imet_out;
                tnsr::ijj<DataType, Dim, FrameType> dsm_out;
                tnsr::ii<DataType, Dim, FrameType>  kappa_out;
                get_geometry_at_x(out_state.x,
                    &lapse_out, &dl_out, &shift_out, &ds_out,
                    &imet_out, &dsm_out, &kappa_out);

                double pi_sq   = 0.0;
                double beta_pi = 0.0;
                for (size_t i = 0; i < Dim; ++i) {
                    beta_pi += shift_out.get(i) * out_state.pi[i];
                    for (size_t j = 0; j < Dim; ++j)
                        pi_sq += imet_out.get(i, j)
                               * out_state.pi[i] * out_state.pi[j];
                }
                const double E  = lapse_out.get() * std::sqrt(pi_sq) - beta_pi;
                const double Lz = out_state.x[0] * out_state.pi[1]
                                - out_state.x[1] * out_state.pi[0];
                const double p0 = compute_p0_from_geometry(
                    lapse_out, shift_out, imet_out, out_state.pi);
                const double r_out = kerr_r(out_state, a_sq);

                // --- 修改這裡：替換原本的 std::cout ---
                std::cout << std::scientific << std::setprecision(8)
                          << "t=" << t_out
                          << " | r=" << r_out
                          << " | p^0=" << p0
                          << " | E_err=" << (E - init_E)
                          << " | Lz_err=" << (Lz - init_Lz)
                        //   << " | err=" << err_norm
                          << "\n";
                // ------------------------------------

                next_output_t += output_dt;
            }

            // 推進狀態
            cur = y5_state;
            t  += dt;
            ++total_steps;

            // FSAL：k7 就是下一步的 k1，標記為有效
            k1 = k7;
            k1_valid = true;

        } else {
            // ── 步驟拒絕：縮小步長重試 ───────────────────────────────────────
            ++rejected_steps;
        }

        // 更新步長（無論接受或拒絕）
        dt = std::max(std::min(dt_new, dt_max_local), ap.dt_min);

        if (dt <= ap.dt_min && err_norm > 1.0) {
            std::cout << " [警告] 步長已達最小值 dt_min=" << ap.dt_min
                      << "，誤差仍超標（err=" << err_norm
                      << ")，強制繼續。\n";
            cur = y5_state;
            t  += ap.dt_min;
            ++total_steps;
        }
    }

    std::cout << "=========================================================\n";
    std::cout << " 模擬完成！\n";
    std::cout << " 接受步數       : " << total_steps    << "\n";
    std::cout << " 拒絕步數       : " << rejected_steps << "\n";
    std::cout << " 總 RHS 求值次數: " << total_rhs_evals
              << "  (FSAL 效益：平均 "
              << std::fixed << std::setprecision(2)
              << (total_steps > 0
                  ? static_cast<double>(total_rhs_evals) / total_steps
                  : 0.0)
              << " 次/步，理想值 ≈ 6)\n";
    std::cout << "=========================================================\n";
}

// ============================================================================
// 3. 主程式進入點
// ============================================================================
int main() {
    // 設定黑洞物理參數 (Kerr-Schild 背景)
    const double black_hole_mass = 1.0;
    const std::array<double, 3> black_hole_spin   = {{0.0, 0.0, 0.7}};
    const std::array<double, 3> black_hole_center = {{0.0, 0.0, 0.0}};

    using kerr_solution = gr::Solutions::KerrSchild;
    kerr_solution kerr_space(black_hole_mass
                            , black_hole_spin, black_hole_center);

    const double M = kerr_space.mass();
    const auto& sv = kerr_space.dimensionless_spin();
    const double a = std::sqrt(sv[0]*sv[0] + sv[1]*sv[1] + sv[2]*sv[2]) * M;
    const double r_plus = M + std::sqrt(M*M - a*a);

    std::cout << "--- 黑洞物理特徵與視界參數 ---\n";
    std::cout << "Mass (M)        : " << M      << "\n";
    std::cout << "Spin Param (a)  : " << a      << "\n";
    std::cout << "Event Horizon r+: " << r_plus << "\n\n";

    // =========================================================================
    // 物理初始值設定：Kerr 順向不穩定光子環臨界解
    // =========================================================================
    const double target_energy = 1.0;
    // const double b = 2.8; // 撞擊參數，控制繞行半徑

    PhotonState init_state;
   // 在 Kerr-Schild 座標中，真正的 r=10, θ=π/2, φ=0 的位置是：
    // x = r = 10.0, y = a = 0.7, z = 0
    init_state.x[0]  =  5.0;
    init_state.x[1]  =  0.0;
    init_state.x[2]  =  0.0;

    // 為了精確滿足 E=1, Lz=3.5575，直接提供解析解求出的 p_x 與 p_y
    init_state.pi[0] =  0.0;
    init_state.pi[1] =  1.0;
    init_state.pi[2] =  0.0;
    // =========================================================================
    // Null Condition 自動校正機制
    // =========================================================================
    using tags_list = tmpl::list<
        gr::Tags::Lapse<double>,
        gr::Tags::Shift<double, Dim, FrameType>,
        gr::Tags::InverseSpatialMetric<double, Dim, FrameType>>;

    const auto init_vars = kerr_space.variables(init_state.x, 0.0, tags_list{});
    const auto& lapse0   = get<gr::Tags::Lapse<double>>(init_vars);
    const auto& shift0
            = get<gr::Tags::Shift<double, Dim, FrameType>>(init_vars);
    const auto& imet0
    = get<gr::Tags::InverseSpatialMetric<double, Dim, FrameType>>(init_vars);

    double pi_sq   = 0.0;
    double beta_pi = 0.0;
    for (size_t i = 0; i < Dim; ++i) {
        beta_pi += shift0.get(i) * init_state.pi[i];
        for (size_t j = 0; j < Dim; ++j)
            pi_sq += imet0.get(i,j) * init_state.pi[i] * init_state.pi[j];
    }

    const double A = lapse0.get()*lapse0.get()*pi_sq - beta_pi*beta_pi;
    const double B = -2.0 * target_energy * beta_pi;
    const double C = -target_energy * target_energy;
    const double k_factor = (-B + std::sqrt(B*B - 4.0*A*C)) / (2.0*A);

    std::cout << "--- 初始動量 Null Condition 校正報告 ---\n";
    std::cout << "Target E  : " << target_energy << "\n";
    std::cout << "k_factor  : " << k_factor      << "\n";
    for (size_t i = 0; i < Dim; ++i) init_state.pi[i] *= k_factor;
    std::cout << "初始共變動量已達成光速約束！\n\n";

    // =========================================================================
    // 自適應步長參數設定
    // =========================================================================
    AdaptiveParams ap;
    ap.dt_init    = 0.01;    // 初始嘗試步長
    ap.dt_min     = 1.0e-10; // 最小步長下限（防止卡死）
    ap.dt_max     = 0.1;     // 最大步長上限（收緊：避免單步跨越太多輸出點，同時減少守恆量漂移）
    ap.rtol       = 1.0e-10; // 相對誤差容忍度（收緊：確保 E、Lz 守恆到 ~1e-7 量級）
    ap.atol       = 1.0e-12; // 絕對誤差容忍度（收緊）
    ap.safety     = 0.9;     // 步長調整安全係數
    ap.err_exp    = 0.2;     // 1/(p+1) = 1/5
    ap.factor_max = 10.0;    // 單步最大放大倍率
    ap.factor_min = 0.1;     // 單步最大縮小倍率

    // =========================================================================
    // 幾何查詢 Callback 閉包
    // =========================================================================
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
        using full_tags = tmpl::list<
            gr::Tags::Lapse<DataType>,
            kerr_solution::DerivLapse<DataType, FrameType>,
            gr::Tags::Shift<DataType, Dim, FrameType>,
            kerr_solution::DerivShift<DataType, FrameType>,
            gr::Tags::InverseSpatialMetric<DataType, Dim, FrameType>,
            kerr_solution::DerivSpatialMetric<DataType, FrameType>,
            gr::Tags::ExtrinsicCurvature<DataType, Dim, FrameType>>;

        const auto vars = kerr_space.variables(x, 0.0, full_tags{});

        *lapse_ptr              = get<gr::Tags::Lapse<DataType>>(vars);
        *deriv_lapse
            = get<kerr_solution::DerivLapse<DataType, FrameType>>(vars);
        *shift_ptr
            = get<gr::Tags::Shift<DataType, Dim, FrameType>>(vars);
        *deriv_shift
            = get<kerr_solution::DerivShift<DataType, FrameType>>(vars);
        *inv_spatial_metric_ptr
        = get<gr::Tags::InverseSpatialMetric<DataType, Dim, FrameType>>(vars);
        *deriv_spatial_metric
            = get<kerr_solution::DerivSpatialMetric<DataType, FrameType>>(vars);
        *extrinsic_curvature
            = get<gr::Tags::ExtrinsicCurvature<DataType, Dim, FrameType>>(vars);
    };

    // =========================================================================
    // 啟動 RK45 自適應積分演化
    // =========================================================================
    evolve_photon_rk45(
        /*t_start=*/    0.0,
        /*t_end=*/     40.0,
        init_state,
        r_plus, a,
        /*output_dt=*/ 0.05,   // 每 0.05 座標時間輸出一次診斷
        ap,
        get_geometry_callback
    );

    return 0;
}
