// Distributed under the MIT License.
// See LICENSE.txt for details.
//
// Modified for pure Hamiltonian evolution over coordinate time t.

#include "PointwiseFunctions/GeneralRelativity/NullGeodesic.hpp"

#include <cstddef>
#include <cmath>

#include "DataStructures/Tensor/EagerMath/RaiseOrLowerIndex.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"

namespace gr {

template <typename DataType, size_t Dim, typename Frame>
void photon_geodesic_equation_with_constraint(
    const gsl::not_null<tnsr::I<DataType, Dim, Frame>*> dt_x,
    const gsl::not_null<tnsr::i<DataType, Dim, Frame>*> dt_pi,
    const gsl::not_null<Scalar<DataType>*> current_p0,
    const gsl::not_null<Scalar<DataType>*> current_dt_lnp0,
    const tnsr::I<DataType, Dim, Frame>& /*x*/,
    const tnsr::i<DataType, Dim, Frame>& pi,
    const Scalar<DataType>& lapse,
    const tnsr::i<DataType, Dim, Frame>& deriv_lapse,
    const tnsr::I<DataType, Dim, Frame>& shift,
    const tnsr::iJ<DataType, Dim, Frame>& deriv_shift,
    const tnsr::II<DataType, Dim, Frame>& inv_spatial_metric,
    const tnsr::ijj<DataType, Dim, Frame>& deriv_spatial_metric,
    // [[maybe_unused]]
    //const tnsr::ii<DataType, Dim, Frame>& extrinsic_curvature) {

  // -------------------------------------------------------------------------
  // 1. 計算逆變空間動量 p^i = \gamma^{ij} p_j
  // -------------------------------------------------------------------------
  // 使用 make_with_value 分配獨立的記憶體，避免直接寫入 dt_x 造成污染
  auto upper_pi = make_with_value<tnsr::I<DataType, Dim, Frame>>(lapse, 0.0);
  raise_or_lower_index(make_not_null(&upper_pi), pi, inv_spatial_metric);

  // -------------------------------------------------------------------------
  // 2. 核心代數約束：計算符合光速條件的逆變時間分量 p^0
  // 公式： p^0 = \sqrt{\gamma^{ij} p_i p_j} / \alpha
  // -------------------------------------------------------------------------
  auto pi_squared = make_with_value<Scalar<DataType>>(lapse, 0.0);
  tenex::evaluate(make_not_null(&pi_squared), upper_pi(ti::I) * pi(ti::i));
  tenex::evaluate(current_p0, sqrt(pi_squared()) / lapse());

  const auto& p0 = *current_p0;

  // -------------------------------------------------------------------------
  // 3. 關閉舊系統的一階能量變化率
  // -------------------------------------------------------------------------
  // 因為我們直接演化完整的 p_i，能量 E = \alpha p^0 - \beta^i p_i 會自動守恆
  *current_dt_lnp0 = make_with_value<Scalar<DataType>>(lapse, 0.0);

  // -------------------------------------------------------------------------
  // 4. 計算光子位置的演化 (對座標時間 t)
  // 公式： dx^i / dt = p^i / p^0 - \beta^i
  // -------------------------------------------------------------------------
  // 注意：需要明確指定模板參數 <ti::I> 給左式 (LHS)
  tenex::evaluate<ti::I>(dt_x, upper_pi(ti::I) / p0() - shift(ti::I));

  // -------------------------------------------------------------------------
  // 5. 計算光子共變動量的演化 (對座標時間 t)
  // 公式： dp_i / dt = - \alpha (\partial_i \alpha) p^0
  //                    + p_k \partial_i \beta^k
  //                    + \frac{1}{2 p^0} p^m p^n \partial_i \gamma_{mn}
  // -------------------------------------------------------------------------
  // 注意：需要明確指定模板參數 <ti::i> 給左式 (LHS)
  tenex::evaluate<ti::i>(
      dt_pi,
      - lapse() * deriv_lapse(ti::i) * p0()
      + pi(ti::k) * deriv_shift(ti::i, ti::K)
      + (0.5 / p0()) * upper_pi(ti::M) * upper_pi(ti::N)
      * deriv_spatial_metric(ti::i, ti::m, ti::n));
}

// 顯式模板實例化 (Explicit Instantiation)
#define INSTANTIATE(_, data)                                                   \
  template void photon_geodesic_equation_with_constraint(                      \
      gsl::not_null<tnsr::I<double, 3, Frame::Inertial>*> dt_x,                \
      gsl::not_null<tnsr::i<double, 3, Frame::Inertial>*> dt_pi,               \
      gsl::not_null<Scalar<double>*> current_p0,                               \
      gsl::not_null<Scalar<double>*> current_dt_lnp0,                          \
      const tnsr::I<double, 3, Frame::Inertial>& x,                            \
      const tnsr::i<double, 3, Frame::Inertial>& pi,                           \
      const Scalar<double>& lapse,                                             \
      const tnsr::i<double, 3, Frame::Inertial>& deriv_lapse,                  \
      const tnsr::I<double, 3, Frame::Inertial>& shift,                        \
      const tnsr::iJ<double, 3, Frame::Inertial>& deriv_shift,                 \
      const tnsr::II<double, 3, Frame::Inertial>& inv_spatial_metric,          \
      const tnsr::ijj<double, 3, Frame::Inertial>& deriv_spatial_metric,       \
      const tnsr::ii<double, 3, Frame::Inertial>& extrinsic_curvature);

GENERATE_INSTANTIATIONS(INSTANTIATE, (double))

#undef INSTANTIATE
}  // namespace gr
