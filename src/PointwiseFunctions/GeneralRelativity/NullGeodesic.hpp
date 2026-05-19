// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/Gsl.hpp"

namespace gr {

/*!
 * \brief 計算受代數光速條件約束的 photon 測地線方程時間導數。
 */
template <typename DataType, size_t Dim, typename Frame>
void photon_geodesic_equation_with_constraint(
    // ====== 輸出：時間導數 (Output time derivs) ======
    gsl::not_null<tnsr::I<DataType, Dim, Frame>*> dt_x,
    gsl::not_null<tnsr::i<DataType, Dim, Frame>*> dt_pi,
    // ====== 輸出：代數約束計算出的當前 p0 相關變數 ======
    // 用於取代原本的 dt_lnp0 微分演化，直接計算當前合法的值
    gsl::not_null<Scalar<DataType>*> current_p0,
    gsl::not_null<Scalar<DataType>*> current_dt_lnp0,
    // ====== 當前粒子狀態 (Current state) ======
    const tnsr::I<DataType, Dim, Frame>& x,
    const tnsr::i<DataType, Dim, Frame>& pi,
     // ====== 背景時空幾何 (Background spacetime) ======
    const Scalar<DataType>& lapse,
    const tnsr::i<DataType, Dim, Frame>& deriv_lapse,
    const tnsr::I<DataType, Dim, Frame>& shift,
    const tnsr::iJ<DataType, Dim, Frame>& deriv_shift,
    const tnsr::II<DataType, Dim, Frame>& inv_spatial_metric,
    // 替換為 KerrSchild 支援的變數
    const tnsr::ijj<DataType, Dim, Frame>& deriv_spatial_metric,
    const tnsr::ii<DataType, Dim, Frame>& extrinsic_curvature);

}  // namespace gr
