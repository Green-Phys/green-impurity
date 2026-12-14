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

All map parameters are optional. Omit an option or pass `-1` to select
its automatic value. An explicit value must be positive and finite, in the
same energy units as the Matsubara frequencies.

| Option | Map | Automatic selection |
|---|---|---|
| `--bath_fitting_esprit_omega_0` | `JOUKOWSKY` | Starts at the smallest supplied absolute Matsubara frequency. If needed, the fitter tries some higher contour endpoints and checks each candidate against the entire input grid. |
| `--bath_fitting_esprit_omega_p` | `SHIFTED_MOBIUS` | Starts at the larger of the smallest absolute Matsubara frequency and the mean absolute candidate pole energy. The fallback tries a preset range of scales. |
| `--bath_fitting_esprit_eta` | `SHIFTED_MOBIUS` | Starts at `0.1 * omega_p`. The fallback tries a preset range of ratios to the scale. |

An explicit parameter remains fixed during fallback. The fitter prints the
parameters that produced each fitted channel. The Joukowsky map preserves
the real axis without a shift. The shifted Möbius map moves real poles
temporarily into the lower half-plane and returns real bath energies.
Both approaches fit diagonal hybridization independently for each spin
and orbital.

ESPRIT uses the per-orbital site counts in `bath_file` as pole budgets and sets
unused couplings to zero. It reads the existing file format and ignores the
initial bath parameter values. The optional `--bath_fitting_freq_cutoff`
applies to the legacy nonlinear fitters. Both ESPRIT methods use all input
frequencies and report active pole counts and fit errors.

Use `--bath_fitting_method ESPRIT_REFINED` to pass the ESPRIT result to the
same nonlinear optimizer used by `NORM_L2_TRAPZ`. The fitter retains the
ESPRIT result for any channel where the optimizer fails or does not lower
the weighted objective on the full Matsubara grid. A refined fit that stops
at the iteration limit is kept if it lowers the objective; the output
reports whether each channel converged.
