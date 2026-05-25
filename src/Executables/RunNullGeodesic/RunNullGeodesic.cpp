// Distributed under the MIT License.
// See LICENSE.txt for details.

// Multiple Photons with yaml
#include <vector>
#include <iostream>
#include "PointwiseFunctions/GeneralRelativity/NullGeodesic.hpp"

// 假設 SpECTRE 相關的標頭檔與型別皆已正確引入
// 這裡的狀態變數型別以雙精度浮點數 (double)、3維 (3)、慣性座標系 (Frame::Inertial) 為主

using DataType = double;
constexpr size_t Dim = 3;
using Frame = Frame::Inertial;

// 封裝光子當前相空間狀態的結構體
struct PhotonState {
    tnsr::I<DataType, Dim, Frame> x;   // 位置 x^I
    tnsr::i<DataType, Dim, Frame> pi;  // 共變動量 \Pi_i
};

// 輔助函式：用於 RK4 的向量線性組合 (State = State + factor * deriv)
void update_state(PhotonState& state, const PhotonState& base, double factor,
                  const tnsr::I<DataType, Dim, Frame>& dt_x,
                  const tnsr::i<DataType, Dim, Frame>& dt_pi) {
    for (size_t i = 0; i < Dim; ++i) {
        state.x[i] = base.x[i] + factor * dt_x[i];
        state.pi[i] = base.pi[i] + factor * dt_pi[i];
    }
}

/**
 * @brief 零測地線 RK4 時間積分器
 *
 * @param start_time 初始時間
 * @param end_time 結束時間
 * @param dt 時間步長
 * @param init_state 初始光子狀態
 * @param get_geometry_at_x 外部函式回傳，用來根據當前位置 x 計算該點的時空幾何幾何 (Kerr-Schild 等)
 */
void evolve_photon_rk4(
    double start_time,
    double end_time,
    double dt,
    PhotonState init_state,
    // 透過 Lambda 或 函式指標 獲取時空幾何背景的 Callback
    const std::function<void(
        const tnsr::I<DataType, Dim, Frame>&, // x
        Scalar<DataType>*,                    // lapse
        tnsr::i<DataType, Dim, Frame>*,       // deriv_lapse
        tnsr::I<DataType, Dim, Frame>*,       // shift
        tnsr::iJ<DataType, Dim, Frame>*,      // deriv_shift
        tnsr::II<DataType, Dim, Frame>*,      // inv_spatial_metric
        tnsr::ijj<DataType, Dim, Frame>*,     // deriv_spatial_metric
        tnsr::ii<DataType, Dim, Frame>*       // extrinsic_curvature
    )>& get_geometry_at_x)
{
    double t = start_time;
    PhotonState current_state = init_state;

    // 配置 RK4 四個子步所需的中間變數空間 (k1, k2, k3, k4)
    PhotonState k1_deriv, k2_deriv, k3_deriv, k4_deriv;
    PhotonState temp_state;

    // 約束輸出的變數存放區
    Scalar<DataType> current_p0{0.0};
    Scalar<DataType> current_dt_lnp0{0.0};

    // 背景時空幾何變數空間
    Scalar<DataType> lapse;
    tnsr::i<DataType, Dim, Frame> deriv_lapse;
    tnsr::I<DataType, Dim, Frame> shift;
    tnsr::iJ<DataType, Dim, Frame> deriv_shift;
    tnsr::II<DataType, Dim, Frame> inv_spatial_metric;
    tnsr::ijj<DataType, Dim, Frame> deriv_spatial_metric;
    tnsr::ii<DataType, Dim, Frame> extrinsic_curvature;

    std::cout << "開始光子軌跡積分演化...\n";

    while (t < end_time) {
        // 調整最後一步的步長
        if (t + dt > end_time) {
            dt = end_time - t;
        }

        // ==========================================
        // 第 1 步 (k1): 計算當前位置的 RHS
        // ==========================================
        get_geometry_at_x(current_state.x, &lapse
                        , &deriv_lapse, &shift, &deriv_shift
                        , &inv_spatial_metric, &deriv_spatial_metric
                        , &extrinsic_curvature);

        gr::photon_geodesic_equation_with_constraint(
            make_not_null(&k1_deriv.x), make_not_null(&k1_deriv.pi),
            make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
            current_state.x, current_state.pi,
            lapse, deriv_lapse, shift, deriv_shift
            , inv_spatial_metric, deriv_spatial_metric, extrinsic_curvature
        );

        // ==========================================
        // 第 2 步 (k2): 在 t + dt/2 處評估
        // ==========================================
        update_state(temp_state, current_state
                        , 0.5 * dt, k1_deriv.x, k1_deriv.pi);

        get_geometry_at_x(temp_state.x, &lapse, &deriv_lapse
                    , &shift, &deriv_shift
                    , &inv_spatial_metric, &deriv_spatial_metric
                    , &extrinsic_curvature);

        gr::photon_geodesic_equation_with_constraint(
            make_not_null(&k2_deriv.x), make_not_null(&k2_deriv.pi),
            make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
            temp_state.x, temp_state.pi,
            lapse, deriv_lapse, shift, deriv_shift
            , inv_spatial_metric, deriv_spatial_metric, extrinsic_curvature
        );

        // ==========================================
        // 第 3 步 (k3): 再次在 t + dt/2 處評估 (使用 k2)
        // ==========================================
        update_state(temp_state, current_state
                    , 0.5 * dt, k2_deriv.x, k2_deriv.pi);

        get_geometry_at_x(temp_state.x, &lapse
                            , &deriv_lapse, &shift, &deriv_shift
                            , &inv_spatial_metric, &deriv_spatial_metric
                            , &extrinsic_curvature);

        gr::photon_geodesic_equation_with_constraint(
            make_not_null(&k3_deriv.x), make_not_null(&k3_deriv.pi),
            make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
            temp_state.x, temp_state.pi,
            lapse, deriv_lapse, shift, deriv_shift
            , inv_spatial_metric, deriv_spatial_metric, extrinsic_curvature
        );

        // ==========================================
        // 第 4 步 (k4): 在 t + dt 處評估
        // ==========================================
        update_state(temp_state, current_state, dt, k3_deriv.x, k3_deriv.pi);

        get_geometry_at_x(temp_state.x, &lapse
                        , &deriv_lapse, &shift, &deriv_shift
                        , &inv_spatial_metric, &deriv_spatial_metric
                        , &extrinsic_curvature);

        gr::photon_geodesic_equation_with_constraint(
            make_not_null(&k4_deriv.x), make_not_null(&k4_deriv.pi),
            make_not_null(&current_p0), make_not_null(&current_dt_lnp0),
            temp_state.x, temp_state.pi,
            lapse, deriv_lapse, shift, deriv_shift
            , inv_spatial_metric, deriv_spatial_metric, extrinsic_curvature
        );

        // ==========================================
        // 核心加權更新：RK4 最終狀態更新
        // ==========================================
        for (size_t i = 0; i < Dim; ++i) {
            current_state.x[i]  += (dt / 6.0)
            * (k1_deriv.x[i]  + 2.0 * k2_deriv.x[i]
                    + 2.0 * k3_deriv.x[i]  + k4_deriv.x[i]);
            current_state.pi[i] += (dt / 6.0)
            * (k1_deriv.pi[i] + 2.0 * k2_deriv.pi[i]
                    + 2.0 * k3_deriv.pi[i] + k4_deriv.pi[i]);
        }

        // 前進時間步
        t += dt;

        // 可在此處輸出當前的光子位置與約束下的當前 p0 能量狀態
        std::cout << "Time: " << t
                  << " | Position: (" << current_state.x[0]
            << ", " << current_state.x[1] << ", " << current_state.x[2] << ")"
                  << " | p0 (Energy): " << current_p0() << "\n";
    }
}



