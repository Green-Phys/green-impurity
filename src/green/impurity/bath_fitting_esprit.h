/*
 * Copyright (c) 2026 University of Michigan
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this
 * software and associated documentation files (the "Software"), to deal in the Software
 * without restriction, including without limitation the rights to use, copy, modify,
 * merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the following
 * conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or
 * substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
 * PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
 * FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#ifndef GREEN_IMPURITY_BATH_FITTING_ESPRIT_H
#define GREEN_IMPURITY_BATH_FITTING_ESPRIT_H

#include <utility>

#include "common_defs.h"

/**
 * ESPRIT bath fitting.
 *
 * Each diagonal hybridization channel Delta(i w_n) is represented by a finite bath
 *
 *     Delta(z) = sum_p  r_p / (z - e_p),    r_p = V_p^2 >= 0,  e_p real,
 *
 * with at most `bath_structure(orbital)` poles. Off-diagonal hybridization entries are ignored.
 *
 * The fit of one channel proceeds in three stages (see esprit::fit_channel):
 *   1. An initial spectrum is obtained from a positive Hermitian Loewner realization of the
 *      Matsubara data (esprit::loewner_poles). For exactly representable data this already
 *      gives the bath.
 *   2. Otherwise, a dense spectrum is fitted with nonnegative residues on a fixed real-frequency
 *      grid (esprit::nonnegative_fit).
 *   3. Either spectrum is compressed to at most `budget` poles with MiniPole's Hankel ESPRIT
 *      construction after a conformal map of the real axis into the unit disk, and the residues
 *      are refitted under nonnegativity constraints. The candidate with the smallest weighted
 *      residual is kept. The map is selected with esprit_map: JOUKOWSKY (MiniPole's
 *      ConMapGapless) or SHIFTED_MOBIUS (MiniPole's ConMapRfInf).
 *
 * All supplied Matsubara frequencies enter the fit; there is no frequency cutoff.
 *
 * Reference: L. Zhang, Y. Yu and E. Gull, Phys. Rev. B 110, 235131 (2024).
 */
namespace green::impurity {

  /**
   * Fit discrete bath parameters to the diagonal of a Matsubara hybridization function with ESPRIT.
   *
   * @param freqs Fermionic Matsubara frequencies i w_n; must be purely imaginary, finite, nonzero
   *              and strictly increasing
   * @param hyb_fun Hybridization function with shape (nw, ns, nio, nio); only diagonal entries are fitted
   * @param bath_structure number of bath sites (pole budget) for each orbital; must be nonnegative
   * @param mapping conformal map, esprit_map::JOUKOWSKY or esprit_map::SHIFTED_MOBIUS
   * @param map_parameters map parameters; each is positive and finite, or -1 for automatic.
   *              omega_0 applies only to JOUKOWSKY, omega_p and eta only to SHIFTED_MOBIUS
   * @return Discretized hybridization function on all `freqs` and the bath parameters, with layout
   *         (ns, sum over orbitals of 2 * bath_structure(orbital)). For each orbital, the first
   *         `bath_structure(orbital)` entries are couplings V_p and the next ones the energies e_p.
   *         Unused poles have zero coupling and energy.
   * @throws std::invalid_argument for inconsistent dimensions, an unknown map, invalid map
   *         parameters or parameters that do not belong to the selected map, invalid frequencies,
   *         fewer than two frequencies, or nonfinite hybridization data
   * @throws std::runtime_error if a channel admits no real poles with positive residues
   *         (message prefixed with "ESPRIT spin <s>, orbital <i>: ")
   */
  std::pair<ztensor<4>, dtensor<2>> fit_bath_esprit(const ztensor<1>& freqs, const ztensor<4>& hyb_fun,
                                                    const itensor<1>& bath_structure, esprit_map mapping,
                                                    const esprit_map_parameters& map_parameters);

  /**
   * Building blocks of the ESPRIT fit, exposed for testing. In all of them, `z` are the Matsubara
   * frequencies i w_n, `weight` are quadrature weights sqrt(dw_n) on those
   * frequencies, and a complex vector of length n is "stacked" into a real vector of length 2n
   * as (real parts, imaginary parts), so that weighted complex least-squares problems become
   * real ones.
   */
  namespace esprit {

    /**
     * Pole representation sum_p residue(p) / (z - energy(p)) of one hybridization channel.
     */
    struct Spectrum {
      Eigen::VectorXd energy;
      Eigen::VectorXd residue;
      /// Parameters of the map that produced this spectrum, for reporting:
      /// (omega_0, 0) for JOUKOWSKY, (omega_p, eta) for SHIFTED_MOBIUS.
      double map_scale = 0;
      double map_shift = 0;
    };

    /**
     * @return real vector (Re values, Im values) of length 2 * values.size()
     */
    Eigen::VectorXd stacked(const Eigen::VectorXcd& values);

    /**
     * Weighted, stacked pole kernel.
     *
     * @return matrix of shape (2 * z.size(), energy.size()) whose column p is
     *         stacked(weight / (z - energy(p)))
     */
    Eigen::MatrixXd bath_kernel(const Eigen::VectorXcd& z, const Eigen::VectorXd& weight, const Eigen::VectorXd& energy);

    /**
     * Nonnegative least squares, min ||kernel * x - target|| subject to x >= 0.
     *
     * Lawson-Hanson active-set method on column-normalized kernel. The unconstrained subproblems on
     * the passive set are solved with a column-pivoted QR, avoiding the normal equations.
     *
     * @param kernel real design matrix
     * @param target real right-hand side, of length kernel.rows()
     * @param max_iterations upper bound on inner iterations; negative selects 10 * kernel.cols()
     * @return nonnegative solution of length kernel.cols()
     * @throws std::runtime_error if the active set does not converge within max_iterations
     */
    Eigen::VectorXd nonnegative_fit(const Eigen::MatrixXd& kernel, const Eigen::VectorXd& target,
                                    Eigen::Index max_iterations = -1);

    /**
     * Initial pole estimate from a positive Hermitian Loewner realization of a finite Stieltjes bath.
     *
     * Only samples with Im z > 0 are used. The Loewner matrix is positive semidefinite for a bath
     * with nonnegative residues; its numerically nonzero eigenspace (at most `budget` dimensions)
     * is used to project the shifted Loewner matrix, whose eigenvalues are the pole energies.
     *
     * @param z Matsubara frequencies
     * @param y hybridization values at z
     * @param budget maximal number of poles
     * @return pole energies (possibly fewer than `budget`); empty if fewer than two samples with
     *         Im z > 0 are available, the Loewner matrix has no positive eigenvalues, or an
     *         eigensolver fails
     */
    Eigen::VectorXd loewner_poles(const Eigen::VectorXcd& z, const Eigen::VectorXcd& y, Eigen::Index budget);

    /**
     * Fit one hybridization channel with at most `budget` nonnegative-residue poles.
     *
     * Starts from the Loewner spectrum and compresses it with Hankel ESPRIT under the selected
     * conformal map. If the relative weighted residual stays above 1e-8, a dense nonnegative
     * spectrum on a combined linear and logarithmic real-frequency grid is computed and compressed
     * again. Map parameters set to -1 are scanned: for SHIFTED_MOBIUS a range of scales omega_p and
     * shifts eta, for JOUKOWSKY several contour endpoints omega_0 on the Matsubara grid. Every
     * candidate is scored against the same weighted data.
     *
     * @param z Matsubara frequencies
     * @param y hybridization values at z
     * @param weight quadrature weights on z
     * @param budget maximal number of poles
     * @param mapping conformal map used for the compression
     * @param parameters map parameters; -1 selects automatic values
     * @return best spectrum; empty if y vanishes identically
     * @throws std::runtime_error if no real poles with positive residues reproduce the data
     */
    Spectrum fit_channel(const Eigen::VectorXcd& z, const Eigen::VectorXcd& y, const Eigen::VectorXd& weight,
                         Eigen::Index budget, esprit_map mapping, const esprit_map_parameters& parameters);

  }  // namespace esprit
}  // namespace green::impurity

#endif  // GREEN_IMPURITY_BATH_FITTING_ESPRIT_H
