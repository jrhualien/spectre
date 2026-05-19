// Distributed under the MIT License.
// See LICENSE.txt for details.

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
    const tnsr::ii<DataType, Dim, Frame>& extrinsic_curvature) {

  // -------------------------------------------------------------------------
  // 1. 核心代數約束：計算符合光速條件 (Null Condition) 的 p0
  // -------------------------------------------------------------------------
  auto& upper_pi = *dt_x;
  raise_or_lower_index(make_not_null(&upper_pi), pi, inv_spatial_metric);

  auto pi_squared = make_with_value<Scalar<DataType>>(lapse, 0.0);
  tenex::evaluate(make_not_null(&pi_squared), upper_pi(ti::I) * pi(ti::i));

  tenex::evaluate(current_p0, sqrt(pi_squared()) / lapse());

  // -------------------------------------------------------------------------
  // 2. 計算一階能量變化率 (current_dt_lnp0)
  // -------------------------------------------------------------------------
  tenex::evaluate(current_dt_lnp0, -deriv_lapse(ti::i) * upper_pi(ti::I) +
                    lapse() * extrinsic_curvature(ti::i, ti::j) *
                    upper_pi(ti::I) * upper_pi(ti::J));

  // -------------------------------------------------------------------------
  // 3. 計算光子位置的演化 (dt_x)
  // -------------------------------------------------------------------------
  tenex::update<ti::I>(dt_x, lapse() * (*dt_x)(ti::I) - shift(ti::I));

  // -------------------------------------------------------------------------
  // 4. 計算光子共變動量的演化 (dt_pi)
  // -------------------------------------------------------------------------
  tenex::evaluate<ti::i>(
      dt_pi, -deriv_lapse(ti::i) - (*current_dt_lnp0)() * pi(ti::i) +
                 deriv_shift(ti::i, ti::K) * pi(ti::k) +
    0.5 * lapse() * inv_spatial_metric(ti::J, ti::M)
    * inv_spatial_metric(ti::K, ti::N)
    * deriv_spatial_metric(ti::i, ti::m, ti::n)
    * pi(ti::j) * pi(ti::k));
}

// 顯式模板實例化 (Explicit Instantiation)，繞過 Boost Tuple 展開問題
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
