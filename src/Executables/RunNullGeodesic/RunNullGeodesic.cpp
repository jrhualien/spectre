// Distributed under the MIT License.
// See LICENSE.txt for details.

/**
 * @file RunNullGeodesic3.cpp
 * @brief Multi-Photon Null Geodesic Integrator in Kerr-Schild Spacetimes
 *
 * @description
 * This program simulates the scattering and propagation of massless particles
 * (photons) around a rotating black hole using a 4th-order Runge-Kutta (RK4)
 * numerical integrator. It is designed to operate on analytically prescribed
 * Kerr-Schild backgrounds within the SpECTRE numerical relativity
 * infrastructure.
 *
 * The module specializes in resolving extreme geometric optics, such as the
 * formation of asymmetric photon rings and gravitational lensing caustics
 * induced by the Lense-Thirring effect (frame-dragging).
 *
 * @features
 * - Two-Phase Processing Architecture:
 * Decouples pure mathematical integration
 * (Phase 1: In-memory computation) from disk I/O operations (Phase 2: HDF5
 * Serialization) to maximize runtime efficiency and enable accurate performance
 * benchmarking.
 *
 * - Automated Adaptive Mesh Emission:
 * Dynamically calculates the exact prograde and retrograde critical
 * impact parameters (shadow boundaries, b_crit) to automatically
 * focus computational resolution on the ultra-narrow photon ring
 * regions, regardless of the black hole's spin parameter (a).
 *
 * - Multiple Emission Modes:
 * (0) Cartesian line scanning(for cross-sectional shadow profiling).
 * (1) Concentric Polar arrays
 *     (for mapping lensing topology and Einstein rings).
 * (2) Point Source Cone (for simulating stellar sources and caustic focusing).
 *
 * - Strict Conservation Monitoring:
 * Continuously tracks and logs the
 * asymptotic energy (E), axial angular momentum (L_z), and dynamically
 * evaluates the Hamiltonian null-condition residual (N = g_{mu nu} p^mu p^nu)
 * to quantify geometric amplification and numerical drift.
 *
 * - HDF5 Serialization:** Outputs structured trajectory data, local energy
 * measurements, and 3D background volume metrics for post-processing and
 * phenomenological visualization.
 *
 * @usage
 * Compile with OpenMP enabled for parallel photon processing:
 * $ make -j8 RunNullGeodesic
 *
 * Execution flags:
 * --run-bg       : Generate 3D background metric volume to HDF5.
 * --skip-photons : Skip ray-tracing and only generate background data.
 *
 * Example:
 * $ rm -f RunNullGeodesic_Multi.h5 && \
 * $SPECTRE_HOME/build_release/bin/RunNullGeodesic
 */

// ============================================================================
// at (env) (base) build_release %
// make -j8 RunNullGeodesic
// $SPECTRE_HOME/build_release/bin/RunNullGeodesic
// rm -f RunNullGeodesic_Multi.h5
// && $SPECTRE_HOME/build_release/bin/RunNullGeodesic
// ============================================================================

#include <cstddef>
#include <cmath>
#include <iostream>
#include <vector>
#include <functional>
#include <iomanip>
#include <chrono>
// Spectre core and tensor infrastructure
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeWithValue.hpp"
#include "Utilities/TMPL.hpp"
// Tags
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
// Kerr-Schild solution
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"
// null geodesic equation RHS
#include "PointwiseFunctions/GeneralRelativity/NullGeodesic.hpp"
// H5
#include "IO/H5/File.hpp"
#include "IO/H5/Dat.hpp"
#include "IO/H5/AccessType.hpp"

using DataType = double;
constexpr size_t Dim = 3;
using FrameType = Frame::Inertial;

// ============================================================================
// 1. Define photon state data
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
// 2. RK4 integrator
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
    std::vector<std::vector<DataType>>& trajectory_data)
{
    double t = start_time;
    PhotonState current_state = init_state;

    // when set to false, printing is disabled for performance
    bool ENABLE_LOG = false;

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
    // obtain the geometric and conserved quantities for the initial state
    // as the benchmark for calculating the relative error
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
    // compute E = \alpha * E_{local} - \beta^i \pi_i
    double initial_energy = lapse.get() * std::sqrt(init_pi_sq) - init_beta_pi;
    double initial_Lz
    = init_state.x[0] * init_state.pi[1] - init_state.x[1] * init_state.pi[0];

    if (ENABLE_LOG) {
        std::cout << "======================================\n";
        std::cout << " integral evolution of the RK4 trajectory\n";
        std::cout << " initial E: " << initial_energy << "\n";
        std::cout << " initial Lz: " << initial_Lz << "\n";
        std::cout << "=====================================\n";
    }

    std::cout.setf(std::ios::fixed);
    std::cout.precision(6);

    // =====================================================================
    // Compute p^0 at t=0 and initialize relative error variables
    // =====================================================================
    PhotonState dummy_deriv_init;
    gr::photon_geodesic_equation_with_constraint(
        make_not_null(&dummy_deriv_init.x),
        make_not_null(&dummy_deriv_init.pi),
        make_not_null(&current_p0),
        make_not_null(&current_dt_lnp0),
        current_state.x, current_state.pi,
        lapse, deriv_lapse, shift, deriv_shift,
        inv_spatial_metric, deriv_spatial_metric, extrinsic_curvature
    );

    double current_rel_err_energy = 0.0;
    double current_rel_err_Lz = 0.0;
    double current_null_N = 0.0;

    while (t < end_time) {
        if (t + dt > end_time) {
            dt = end_time - t;
        }

        // --------------------------------------------------------------------
        // Geometric safety check: compute the exact Kerr-Schild r coordinate
        // --------------------------------------------------------------------
        double x_coord = current_state.x[0];
        double y_coord = current_state.x[1];
        double z_coord = current_state.x[2];

        double R_sq = x_coord * x_coord
                    + y_coord * y_coord + z_coord * z_coord;
        double a_sq = a * a;

        double intermediate_val = R_sq - a_sq;
        double current_r_sq = 0.5 * (intermediate_val +
                std::sqrt(intermediate_val * intermediate_val
                + 4.0 * a_sq * z_coord * z_coord));
        double current_r = std::sqrt(current_r_sq);

        // Calculate local energy measured
        // by a Eulerian observer (E_local = \alpha * p^0)
        double current_e_local = lapse.get() * current_p0.get();

        // Append all current diagnostic
        // and state metrics into the trajectory vector
        trajectory_data.push_back({
            // Spacetime Trajectory
            t, current_state.x[0], current_state.x[1], current_state.x[2],
            // Phase Space & Observables
            current_state.pi[0], current_state.pi[1], current_state.pi[2],
            current_e_local, current_rel_err_energy, current_rel_err_Lz,
            // Numerical Diagnostics & Constraints
            current_null_N, current_r,
            lapse.get(), shift.get(0), shift.get(1), shift.get(2)
        });

        // Control log output toggle using a conditional statement
        if (ENABLE_LOG) {
            // Output full diagnostic data at synchronized intervals
            if (std::fmod(t + 1e-9, 0.05) < dt) {
                std::cout << "Time: " << t
                        << " | Pos: (" << current_state.x[0] << ", "
                                        << current_state.x[1] << ", "
                                        << current_state.x[2] << ")"
                        << " | Kerr_r: " << current_r
                        << " | E RelErr: "
                        << std::scientific << current_rel_err_energy
                        << " | Lz RelErr: "
                        << std::scientific << current_rel_err_Lz
                        << " | Null N: "
                        << std::scientific << current_null_N
                        << std::fixed << "\n";
            }
        }

        // Horizon penetration interception mechanism
       if (current_r <= r_plus) {
            if (ENABLE_LOG) {
                std::cout << "Photon has crossed the outer event horizon (r = "
                        << current_r << " <= r+ = " << r_plus
                        << "), terminating integration.\n";
            }
            break;
        }

        // Step 1: k1 evaluation at the current state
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

        // ====================================================================
        // Re-evaluate algebraic constraints and local geometry
        // at the current position.
        // ====================================================================
        get_geometry_at_x(current_state.x, &lapse, &deriv_lapse
                        , &shift, &deriv_shift, &inv_spatial_metric
                        , &deriv_spatial_metric, &extrinsic_curvature);

        // ====================================================================
        // Enforcing the Hamiltonian Null Constraint:
        // In numerical relativity and ray-tracing physics,
        // the four-momentum of a photon must strictly satisfy
        //  the null condition (g_{\mu\nu} p^\mu p^\nu = 0).
        // Since p^0 (\nu) is an algebraic constraint
        // rather than an independently evolved dynamic variable,
        // any numerical drift accumulated during the RK4
        // integration step must be eliminated.
        //
        // By invoking the geodesic equation with constraint
        // at the newly updated position,
        // we re-solve the Hamiltonian formulation
        // to obtain an algebraically
        // exact p^0 based on the synchronized spacetime metric,
        // ensuring rigorous
        // physical fidelity before logging diagnostic errors.
        // ====================================================================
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

        double rel_err_energy
                = (true_energy - initial_energy) / (initial_energy + 1e-20);
        double rel_err_Lz
                = (true_Lz - initial_Lz) / (initial_Lz + 1e-20);

        // ====================================================================
        // Evaluate the independent Null Condition Residual N(t)
        // Construct a pure invariant diagnostic metric
        // using the invariant initial energy:
        // N(t) = pi_sq - (E_init + beta_pi)^2 / alpha^2
        // ====================================================================
        current_null_N = pi_sq
        - std::pow(initial_energy + beta_pi, 2) / (lapse.get() * lapse.get());

        // Update invariant states for the next iteration's trajectory storage
        current_rel_err_energy = rel_err_energy;
        current_rel_err_Lz = rel_err_Lz;
    }

    if (ENABLE_LOG) {
        std::cout << "===============================================\n";
        std::cout << " Simulation complete.\n";
        std::cout << "===============================================\n";
    }

}

// ============================================================================
// 3. null condition corrector for initial momentum
// ============================================================================
void enforce_null_condition(PhotonState& state,
                            double target_energy,
                            const gr::Solutions::KerrSchild& kerr_space) {
    using tags_list = tmpl::list<
        gr::Tags::Lapse<double>,
        gr::Tags::Shift<double, Dim, FrameType>,
        gr::Tags::InverseSpatialMetric<double, Dim, FrameType>>;

    // Retrieve metric tensors and geometric variables
    // at the current coordinates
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
// 4. 3D gird for spacetime background
// ============================================================================
void generate_3d_background_volume(const gr::Solutions::KerrSchild& kerr_space,
                h5::H5File<h5::AccessType::ReadWrite>& h5_file) {
    std::cout << "Calculating 3D Background Volume..." << std::endl;

    size_t N = 50;
    double box_size = 10.0;
    double dx_grid = 2.0 * box_size / (N - 1);

    std::vector<double> grid_x, grid_y, grid_z;
    std::vector<double> grid_lapse, grid_shift_x, grid_shift_y, grid_shift_z;

    size_t total_points = N * N * N;
    grid_x.reserve(total_points);
    grid_y.reserve(total_points);
    grid_z.reserve(total_points);
    grid_lapse.reserve(total_points);
    grid_shift_x.reserve(total_points);
    grid_shift_y.reserve(total_points);
    grid_shift_z.reserve(total_points);

    using volume_tags_list = tmpl::list<
        gr::Tags::Lapse<double>,
        gr::Tags::Shift<double, Dim, FrameType>>;

    for (size_t i = 0; i < N; ++i) {
        double x = -box_size + i * dx_grid;
        for (size_t j = 0; j < N; ++j) {
            double y = -box_size + j * dx_grid;
            for (size_t k = 0; k < N; ++k) {
                double z = -box_size + k * dx_grid;

                tnsr::I<double, Dim, FrameType> coords{{{x, y, z}}};
                const auto volume_vars
                    = kerr_space.variables(coords, 0.0, volume_tags_list{});

                grid_x.push_back(x);
                grid_y.push_back(y);
                grid_z.push_back(z);
                grid_lapse.push_back(
                    get<gr::Tags::Lapse<double>>(volume_vars)
                        .get());
                grid_shift_x.push_back(
                get<gr::Tags::Shift<double, 3, Frame::Inertial>>(volume_vars)
                        .get(0));
                grid_shift_y.push_back(
                get<gr::Tags::Shift<double, 3, Frame::Inertial>>(volume_vars)
                        .get(1));
                grid_shift_z.push_back(
                get<gr::Tags::Shift<double, 3, Frame::Inertial>>(volume_vars)
                        .get(2));
            }
        }
    }

    std::cout << "Writing Volume Data to HDF5..." << std::endl;
    auto& vol_group = h5_file.insert<h5::Dat>("/BackgroundVolume",
        std::vector<std::string>{"X",
            "Y", "Z", "Lapse", "ShiftX", "ShiftY", "ShiftZ"});

    for (size_t idx = 0; idx < grid_x.size(); ++idx) {
        vol_group.append(std::vector<double>{
            grid_x[idx], grid_y[idx], grid_z[idx],
            grid_lapse[idx], grid_shift_x[idx],
            grid_shift_y[idx], grid_shift_z[idx]
        });
    }

    h5_file.close_current_object();
    std::cout << ">> Background Volume generation complete."
              << std::endl;
}

// ============================================================================
// 5. Compute the citical impact parameter for photon
// ============================================================================
double compute_b_crit(double M, double a, bool prograde) {
    // Schwarzschild limit (a = 0)
    if (std::abs(a) < 1e-5 * M) {
        return prograde ? 3.0 * std::sqrt(3.0) * M : -3.0 * std::sqrt(3.0) * M;
    }
    // Kerr：compute prograde/retrograde photon sphere r_ph
    double sign = prograde ? -1.0 : 1.0;
    double arg = sign * std::abs(a) / M;
    double r_ph = 2.0 * M * (1.0 + std::cos((2.0 / 3.0) * std::acos(arg)));

    // compute b_crit
    double a_sq = a * a;
    // numerator
    double num = -std::pow(r_ph, 3)
                 + 3.0 * M * std::pow(r_ph, 2) - a_sq * (r_ph + M);
    // denominator
    double den = a * (r_ph - M);
    // b_crit = num/den
    // prograde (y>0), retrograde (y<0)
    return num / den;
}

// ============================================================================
// 6. ******* MAIN entry  *******
// ============================================================================
// Define the photon task struct
// (used for temporary in-memory storage during two-phase processing)
struct PhotonTask {
    size_t id;
    std::string dataset_name;
    std::string log_message;
    PhotonState init_state;
    std::vector<std::vector<DataType>> trajectory_data;
};

int main(int argc, char** argv) {
    // ========================================================================
    // 6.1. Integration and Black Hole Parameter Setup
    // ========================================================================
    double t_start = 0.0;
    double t_end   = 100.0;
    double dt      = 0.001;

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

    std::cout << "************************************\n";
    std::cout << "  Black Hole Parameters:\n";
    std::cout << "  Mass (M)         : " << M << "\n";
    std::cout << "  Spin Param (a)   : " << a << "\n";
    std::cout << "  Event Horizon r+ : " << r_plus << "\n";
    std::cout << "************************************\n";

    // ========================================================================
    // 6.2. Core Functionality Switches
    // ========================================================================
    bool RUN_BACKGROUND = true;
    bool RUN_PHOTONS    = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--run-bg") {
            RUN_BACKGROUND = true;
        } else if (arg == "--skip-photons") {
            RUN_PHOTONS = false;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [options]\n";
            std::cout << "Options:\n";
            std::cout
                << "run-bg : Generate 3D background volume to HDF5.\n";
            std::cout
            << " skip-photons : Do NOT calculate photon trajectories.\n";
            return 0;
        } else {
            std::cout << "Unknown option: " << arg << "\n";
            std::cout << "Use --help to see available options.\n";
            return 1;
        }
    }

    std::cout << "Simulation Flags:\n";
    std::cout << "  RUN_BACKGROUND : "
              << (RUN_BACKGROUND ? "TRUE" : "FALSE") << "\n";
    std::cout << "  RUN_PHOTONS    : "
              << (RUN_PHOTONS ? "TRUE" : "FALSE") << "\n";
    std::cout << "===============================================\n";

    const std::string h5_filename = "RunNullGeodesic_Multi.h5";
    h5::H5File<h5::AccessType::ReadWrite> h5_file(h5_filename);

    // Save black hole parameters to HDF5
    std::cout << "Saving Black Hole parameters to HDF5..." << std::endl;
    std::vector<std::string> param_legend{"Mass", "Spin_a", "Horizon_r_plus"};
    auto& param_group
        = h5_file.insert<h5::Dat>("/BlackHoleParameters", param_legend);
    param_group.append(std::vector<double>{M, a, r_plus});
    h5_file.close_current_object();

    if (RUN_BACKGROUND) {
        generate_3d_background_volume(kerr_space, h5_file);
    }

    // ========================================================================
    // 6.3. Define the Callback Closure for Dynamic Spacetime Geometry
    // ========================================================================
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
        *deriv_lapse =
    get<kerr_solution::DerivLapse<DataType, FrameType>>(kerr_vars);
        *shift_ptr =
    get<gr::Tags::Shift<DataType, Dim, FrameType>>(kerr_vars);
        *deriv_shift =
    get<kerr_solution::DerivShift<DataType, FrameType>>(kerr_vars);
        *inv_spatial_metric_ptr =
get<gr::Tags::InverseSpatialMetric<DataType, Dim, FrameType>>(kerr_vars);
        *deriv_spatial_metric =
get<kerr_solution::DerivSpatialMetric<DataType, FrameType>>(kerr_vars);
        *extrinsic_curvature =
get<gr::Tags::ExtrinsicCurvature<DataType, Dim, FrameType>>(kerr_vars);
    };

    // ========================================================================
    // 6.4. Execute Ray-Tracing via a Two-Phase Computation and I/O Pipeline
    // ========================================================================
    if (RUN_PHOTONS) {
        auto start_time = std::chrono::high_resolution_clock::now();

        double target_energy = 1.0;

        std::vector<std::string> legend{
            "Time", "X", "Y", "Z", "Pi_x", "Pi_y", "Pi_z",
            "E_local", "E RelErr", "Lz RelErr", "Null_N", "Kerr_r",
            "Lapse", "ShiftX", "ShiftY", "ShiftZ"
        };

        // ====================================================================
        // Emission Mode Configuration Switch
        // 0 -> Cartesian Line Mode (Parallel ray array emission
        // with adaptive refinement)
        // 1 -> Concentric Polar Mode (Concentric circular emission
        // grid / ray-tracing screen)
        // 2 -> Point Source Mode (Simulates a single star emitting
        // a conical photon beam)
        // ====================================================================

        // Allocate the global task registry for Phase 1 in-memory buffering
        std::vector<PhotonTask> tasks;
        size_t photon_id = 1;
        // Define the tracking mode configuration switch
        int emission_mode = 0;
        // Anchor point for the initial emission plane
        // along the X-axis (Modes 0 & 1)
        double x_launch = 10.0;

        // ====================================================================
        // [Phase 1] Pure Numerical Computation and In-Memory Staging
        // ====================================================================
        std::cout << "===============================================\n";
        std::cout << "[Phase 1] In-memory computation...";
        if (emission_mode == 0) {
            std::cout << "\nStarting Cartesian line photon tracking\n";
            struct EmissionRegion {
                std::string name;
                double y_start;
                double y_end;
                size_t num_photons;
            };
            double z_constant = 0.0;
            // ================================================================
            // Dynamically evaluate critical impact parameters
            // (Shadow Boundaries)
            // ================================================================
            // Prograde shadow boundary target (e.g., for Kerr +3.558M)
            double b_pro = compute_b_crit(M, a, true);
            // Retrograde shadow boundary target (e.g.,for Kerr -6.488M)
            double b_ret = compute_b_crit(M, a, false);
            std::cout << "  Evaluated Prograde Shadow Edge   (y > 0): "
                      << b_pro << " M\n";
            std::cout << "  Evaluated Retrograde Shadow Edge (y < 0): "
                      << b_ret << " M\n";

            // ================================================================
            // Configure adaptive refinement offsets relative to the targets
            // ================================================================
            // Ultrahigh resolution photon ring capture zone (target \pm 0.02M)
            double w_ring    = 0.02 * M;
            // Inner strong gravitational lensing region (target \pm 0.20M)
            double w_lens_in = 0.20 * M;
            // Outer weak gravitational lensing region (target \pm 1.00M)
            double w_lens_out= 1.00 * M;
            // Outer boundary of the global emission screen
            double y_max     = 10.0 * M;

            std::vector<EmissionRegion> regions = {
                // ----------------------------------------
                // y > 0：Prograde Side
                // ----------------------------------------
                {"Direct (Outer) Prograde",
                 y_max,              b_pro + w_lens_out, 10},
                {"Lensed (Outer) Prograde",
                 b_pro + w_lens_out, b_pro + w_ring,     20},
                {"Photon Ring Prograde",
                 b_pro + w_ring,     b_pro - w_ring,     40},
                {"Lensed (Inner) Prograde",
                 b_pro - w_ring,     b_pro - w_lens_in,  20},
                {"Direct (Inner) Prograde",
                 b_pro - w_lens_in,  0.0,                10},
                // -----------------------------------------
                // y < 0：Retrograde Side
                // -----------------------------------------
                {"Direct (Inner) Retrograde",
                0.0,               b_ret + w_lens_in,  10},
                {"Lensed (Inner) Retrograde",
                b_ret + w_lens_in, b_ret + w_ring,     20},
                {"Photon Ring Retrograde",
                b_ret + w_ring,    b_ret - w_ring,     40},
                {"Lensed (Outer) Retrograde",
                b_ret - w_ring,    b_ret - w_lens_out, 20},
                {"Direct (Outer) Retrograde",
                b_ret - w_lens_out, -y_max,            10}
            };
            for (const auto& reg : regions) {
                if (reg.num_photons == 0) continue;
                double dy = (reg.y_end - reg.y_start) / reg.num_photons;
                // std::cout << "\nStarting Region ["
                //           << reg.name << "] : Y from "
                //           << reg.y_start << " to " << reg.y_end
                //           << " (" << reg.num_photons
                //           << " photons)\n";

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

                    // Instantiate the photon task bundle
                    // and execute in-memory integration
                    PhotonTask task;
                    task.id = photon_id;
                    task.dataset_name
                            = "/Trajectory_" + std::to_string(photon_id);
                    task.init_state = init_state;

                    evolve_photon_rk4(t_start, t_end, dt,
                            init_state, r_plus, a, get_geometry_callback,
                            task.trajectory_data);
                    // Stage the completed task into the in-memory vector
                    tasks.push_back(std::move(task));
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
                // Allows varied photon angular densities
                // across different radii
                size_t pts_per_ring;
            };

            // Define radial adaptive mesh refinement (AMR) intervals
            // (Only positive radii needed; polar angles will
            // automatically scan the full 2D transverse plane)
            std::vector<RadialRegion> regions = {
                // Initial radius at 2.20 * M avoids positioning emission
                // points directly inside the event horizon
                {"Direct (Inner)",  2.20 * M,  5.02 * M,  5,  10},
                {"Lensed (Inner)",  5.02 * M,  5.19 * M,  5, 10},

                // Heavily clustered resolution for photon ring
                // fine-structure capture
                {"Photon Ring",     5.19 * M,  5.23 * M,  5, 10},

                // {"Lensed (Outer)",  5.23 * M,  6.17 * M,  10, 10},
                // Configured for black hole shadow profiling
                {"Lensed (Outer)",  5.35 * M,  5.36 * M,  5, 20},

                {"Direct (Outer)",  6.17 * M, 10.00 * M,  5,  10}
            };

            for (const auto& reg : regions) {
                if (reg.num_rings == 0) continue;
                double dr = (reg.r_end - reg.r_start) / reg.num_rings;

                for (size_t r_idx = 0; r_idx < reg.num_rings; ++r_idx) {
                    // Use the cell-center of the current radial bin
                    // as the emission radius
                    double current_r = reg.r_start + (r_idx + 0.5) * dr;

                    for (size_t p_idx = 0; p_idx < reg.pts_per_ring; ++p_idx) {
                        double theta = 2.0 * M_PI * p_idx / reg.pts_per_ring;

                        PhotonState init_state;
                        init_state.x[0] = x_launch;
                        init_state.x[1]
                                = current_r * std::cos(theta); // y_coordinate
                        init_state.x[2]
                                = current_r * std::sin(theta); // z_coordinate

                        // Set initial momentum directed
                        // orthogonally toward the black hole
                        init_state.pi[0] = -1.0000;
                        init_state.pi[1] = 0.0000;
                        init_state.pi[2] = 0.0000;

                        enforce_null_condition(init_state,
                                     target_energy, kerr_space);

                        // Instantiate the photon task bundle
                        // and execute in-memory integration
                        PhotonTask task;
                        task.id = photon_id;
                        task.dataset_name
                                = "/Trajectory_" + std::to_string(photon_id);
                        task.init_state = init_state;

                        evolve_photon_rk4(t_start, t_end, dt,
                                init_state, r_plus, a, get_geometry_callback,
                                task.trajectory_data);
                        // Stage the completed task into the in-memory vector
                        tasks.push_back(std::move(task));
                        photon_id++;
                    }
                }
            }
        }
        // ====================================================================
        else if (emission_mode == 2) {
            std::cout << "\nStarting Point Source (Star) photon tracking...\n";

            // Spatial coordinates of the point source (stellar emitter)
            double x_star = 10.0;
            double y_star = 0.0 * M;
            double z_star = 0.0 * M;

            // Photon emission cone parameters
            // While a star emits isotropically,
            // we restrict the ray-tracing simulation to
            // a specific solid angular cone
            // targeted directly toward the black hole.
            // Number of concentric angular sampling rings within the cone
            size_t num_cone_rings = 5;
            // Number of emitted ray beams per angular ring
            size_t pts_per_ring = 10;
            // Set the desired half-opening angle in degrees
            double cone_angle_degrees = 120.0;
            // Convert the configuration angle into radians
            // for mathematical runtime evaluation
            double max_cone_angle = cone_angle_degrees * (M_PI / 180.0);
            double d_angle = max_cone_angle / num_cone_rings;

            for (size_t r_idx = 1; r_idx <= num_cone_rings; ++r_idx) {
                // Polar deviation angle measured relative to the -X axis
                double current_theta = r_idx * d_angle;

                for (size_t p_idx = 0; p_idx < pts_per_ring; ++p_idx) {
                    // Azimuthal angle around the
                    // circular cross-section of the cone
                    double phi = 2.0 * M_PI * p_idx / pts_per_ring;

                    PhotonState init_state;
                    // Initialize all photons at
                    // the stellar coordinates (x_star, y_star, z_star)
                    init_state.x[0] = x_star;
                    init_state.x[1] = y_star;
                    init_state.x[2] = z_star;

                    // Distribute momentum vectors in a conical geometry
                    // primarily targeted toward the -X direction
                    // Map spherical coordinate angles
                    // into the momentum phase space
                    init_state.pi[0] = -std::cos(current_theta);
                    init_state.pi[1] = std::sin(current_theta) * std::cos(phi);
                    init_state.pi[2] = std::sin(current_theta) * std::sin(phi);

                    // Correct initial momentum magnitude
                    // to strictly satisfy the null condition
                    enforce_null_condition(init_state,
                                     target_energy, kerr_space);

                    // Instantiate the photon task bundle
                    // and execute in-memory integration
                    PhotonTask task;
                    task.id = photon_id;
                    task.dataset_name
                        = "/Trajectory_" + std::to_string(photon_id);
                    task.init_state = init_state;

                    evolve_photon_rk4(t_start, t_end, dt,
                            init_state, r_plus, a, get_geometry_callback,
                            task.trajectory_data);
                    // Stage the completed task into the in-memory vector
                    tasks.push_back(std::move(task));
                    photon_id++;
                }
            }
        }

        // Record the timestamp at the end of Phase 1 (pure computation)
        // and calculate elapsed time
        auto end_phase1_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed_phase1
                    = end_phase1_time - start_time;
        std::cout << ">> Phase 1 (Computation) took:: "
                  << elapsed_phase1.count() << " seconds\n\n";

        // =====================================================================
        // [Phase 2] Sequential HDF5 Serialization and Disk I/O Staging
        // =====================================================================
        std::cout << "Phase 2: Writing trajectories to HDF5...\n";

        for (const auto& task : tasks) {
            auto& dat_group
                    = h5_file.insert<h5::Dat>(task.dataset_name, legend);
            for (const auto& data_point : task.trajectory_data) {
                dat_group.append(data_point);
            }
            h5_file.close_current_object();
        }

        std::cout << ">> Successfully wrote all "
                  << tasks.size()
                << " photon geodesic trajectories to file.\n";

        // Record the timestamp at the end of Phase 2 (write)
        // and evaluate discrete I/O and total elapsed time
        auto end_phase2_time = std::chrono::high_resolution_clock::now();

        // Phase 2 execution time
        // = End timestamp - Phase 1 completion timestamp
        std::chrono::duration<double> elapsed_phase2
                        = end_phase2_time - end_phase1_time;

        // Total operational execution time
        // = End timestamp - Initial baseline start timestamp
        std::chrono::duration<double> elapsed_total
                        = end_phase2_time - start_time;

        std::cout << "===============================================\n";
        std::cout << ">> Phase 1 (Computation) time: "
                  << elapsed_phase1.count() << " seconds\n";
        std::cout << ">> Phase 2 (HDF5 I/O) time: "
                  << elapsed_phase2.count() << " seconds\n";
        std::cout << ">> Total execution time (Sequential): "
                  << elapsed_total.count() << " seconds\n";
        std::cout << "===============================================\n";

    }

    return 0;
}
