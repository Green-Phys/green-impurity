# green-impurity
Wrapper for the impurity solver.

In addition to running impurity solver it also perform bath fitting routine if needed.

# Acknowledgements

This work is supported by National Science Foundation under the award OAC-2310582

### Bath fitting

ED and GW use the existing `NORM_L2_TRAPZ` bath fitter by default. Use
`--bath_fitting_method ESPRIT` to extract real bath energies with MiniPole's
gapless Joukowsky map and fit nonnegative residues. To select the alternative
map, pass `--bath_fitting_esprit_map SHIFTED_MOBIUS`. The selector applies to
both `ESPRIT` and `ESPRIT_REFINED`. The default is `JOUKOWSKY`.

The Joukowsky map begins at the lowest absolute Matsubara frequency on the
input grid and maps real
energies to the real interval inside the unit disk. The fallback tries a
few higher Matsubara contour endpoints while scoring every candidate over
the same full input grid. The shifted Möbius map moves real poles temporarily
into the lower half-plane and returns real bath energies. Both approaches fit
the diagonal hybridization independently for each spin and orbital.

ESPRIT uses the per-orbital site counts in `bath_file` as pole budgets and sets
unused couplings to zero. It reads the existing file format and ignores the
initial bath parameter values. The optional `--bath_fitting_freq_cutoff`
applies to the legacy nonlinear fitters. Both ESPRIT methods use all input
frequencies and report active pole counts and fit errors.

Use `--bath_fitting_method ESPRIT_REFINED` to pass the ESPRIT result to the
same nonlinear optimizer used by `NORM_L2_TRAPZ`. The fitter retains the
ESPRIT result for any channel where refinement fails to converge or fails
to lower the weighted objective on the full Matsubara grid.
