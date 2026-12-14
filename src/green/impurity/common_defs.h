#ifndef GREEN_IMPURITY_COMMON_DEFS_H
#define GREEN_IMPURITY_COMMON_DEFS_H

#include <complex>
#include <string>
#include <type_traits>

#include <Eigen/Dense>
#include "except.h"

#include <green/grids/transformer_t.h>
#include <green/ndarray/ndarray_math.h>
#include <green/params/params.h>
#include <green/symmetry/symmetry.h>

namespace green::impurity {

  enum class impurity_solver_type { ED, INCHWORM, GW };

  /**
   * Bath fitting method selection:
   *   NORM_L1       — sum of absolute residuals (scalar cost, numerical Jacobian)
   *   NORM_LINF     — max absolute residual (scalar cost, numerical Jacobian)
   *   NORM_L2_TRAPZ — weighted least-squares with trapezoidal quadrature and analytical Jacobian
   *   ESPRIT        — real-frequency pole extraction with nonnegative residues (see bath_fitting_esprit.h)
   */
  enum class esprit_map { JOUKOWSKY, SHIFTED_MOBIUS };

  struct esprit_map_parameters {
    double omega_p = -1.0;
    double eta     = -1.0;
    double omega_0 = -1.0;
  };

  enum bath_fitting_method { NORM_L1, NORM_LINF, NORM_L2_TRAPZ, ESPRIT, ESPRIT_REFINED };

  inline impurity_solver_type parse_impurity_solver_type(const std::string& s) {
    if (s == "ED") return impurity_solver_type::ED;
    if (s == "INCHWORM") return impurity_solver_type::INCHWORM;
    if (s == "GW") return impurity_solver_type::GW;
    throw incorr_impurity_solver_type("Unknown impurity_solver type '" + s +
                                      "'. Valid options are: ED, INCHWORM, GW.");
  }

  template <size_t N>
  using ztensor = ndarray::ndarray<std::complex<double>, N>;
  template <size_t N>
  using dtensor = ndarray::ndarray<double, N>;
  template <size_t N>
  using itensor    = ndarray::ndarray<int, N>;
  using bz_utils_t = symmetry::brillouin_zone_utils;

  template <typename prec>
  using MMatrixX   = Eigen::Map<Eigen::Matrix<prec, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using MMatrixXcd = Eigen::Map<Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using MMatrixXd  = Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  template <typename prec>
  using CMMatrixX   = Eigen::Map<const Eigen::Matrix<prec, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using CMMatrixXcd = Eigen::Map<const Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using CMMatrixXd  = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  template <typename prec, typename = std::enable_if_t<std::is_same_v<prec, std::remove_const_t<prec>>>>
  auto matrix(ndarray::ndarray<prec, 2>&& array) {
    return MMatrixX<prec>(array.data(), array.shape()[0], array.shape()[1]);
  }

  template <typename prec>
  auto matrix(const ndarray::ndarray<const prec, 2>& array) {
    return CMMatrixX<prec>(const_cast<prec*>(array.data()), array.shape()[0], array.shape()[1]);
  }

  template <typename prec>
  auto matrix(ndarray::ndarray<const prec, 2>&& array) {
    return CMMatrixX<prec>(const_cast<prec*>(array.data()), array.shape()[0], array.shape()[1]);
  }

  template <typename prec>
  auto matrix(const ndarray::ndarray<prec, 2>& array) {
    return CMMatrixX<prec>(array.data(), array.shape()[0], array.shape()[1]);
  }

  inline void define_parameters(green::params::params& p) {
    p.define<std::string>("bath_file", "Input file with initial bath parameters.", "bath.txt");
    p.define<std::string>("impurity_solver", "Type of the impurity solver.", "ED");
    p.define<std::string>("impurity_solver_exec", "Path to an impurity solver executable.");
    p.define<std::string>("impurity_solver_params", "Impurity solver parameters.");
    p.define<bath_fitting_method>("bath_fitting_method",
                                 "Method for bath fitting: "
                                 "NORM_L2_TRAPZ (per-frequency least-squares with analytical Jacobian and trapezoidal weighting), "
                                 "NORM_L1 (sum of absolute residuals), "
                                 "NORM_LINF (max absolute residual), "
                                 "ESPRIT (real-frequency pole extraction with nonnegative residues), "
                                 "ESPRIT_REFINED (ESPRIT followed by weighted nonlinear refinement)",
                                 NORM_L2_TRAPZ);
    p.define<esprit_map>("bath_fitting_esprit_map",
                         "Conformal map for ESPRIT and ESPRIT_REFINED (JOUKOWSKY or SHIFTED_MOBIUS).",
                         esprit_map::JOUKOWSKY);
    p.define<double>("bath_fitting_esprit_omega_p", "SHIFTED_MOBIUS scale. Positive value or -1 for automatic.", -1.0);
    p.define<double>("bath_fitting_esprit_eta", "SHIFTED_MOBIUS downward shift. Positive value or -1 for automatic.", -1.0);
    p.define<double>("bath_fitting_esprit_omega_0", "JOUKOWSKY contour endpoint. Positive value or -1 for automatic.", -1.0);
    p.define<double>("bath_fitting_freq_cutoff",
                     "Frequency cutoff for nonlinear methods other than ESPRIT_REFINED. ESPRIT methods use all samples. "
                     "Frequencies with |omega_imag| > a positive cutoff are excluded.",
                     -1.0);
  }
}

#endif // GREEN_IMPURITY_COMMON_DEFS_H
