// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once
#include <cstddef>
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/Gsl.hpp"

namespace gr {

/*!
 * \brief Compute the time derivatives of the photon geodesic equation
          subject to an algebraic speed-of-light constraint.
 */
template <typename DataType, size_t Dim, typename Frame>
void photon_geodesic_equation_with_constraint(
    // ====== Output: Time derivatives ======
    gsl::not_null<tnsr::I<DataType, Dim, Frame>*> dt_x,
    gsl::not_null<tnsr::i<DataType, Dim, Frame>*> dt_pi,
    // ====== Output: Current p0-related variables computed
    // from algebraic constraint ======
    // Used to replace the original differential evolution of dt_lnp0,
    // directly computing the currently valid value
    gsl::not_null<Scalar<DataType>*> current_p0,
    gsl::not_null<Scalar<DataType>*> current_dt_lnp0,
    // ====== Current particle state ======
    const tnsr::I<DataType, Dim, Frame>& x,
    const tnsr::i<DataType, Dim, Frame>& pi,
     // ====== Background spacetime geometry ======
    const Scalar<DataType>& lapse,
    const tnsr::i<DataType, Dim, Frame>& deriv_lapse,
    const tnsr::I<DataType, Dim, Frame>& shift,
    const tnsr::iJ<DataType, Dim, Frame>& deriv_shift,
    const tnsr::II<DataType, Dim, Frame>& inv_spatial_metric,
    // Replaced with variables supported by KerrSchild
    const tnsr::ijj<DataType, Dim, Frame>& deriv_spatial_metric,
    const tnsr::ii<DataType, Dim, Frame>& extrinsic_curvature);

}  // namespace gr
