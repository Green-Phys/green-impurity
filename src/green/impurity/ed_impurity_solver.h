#ifndef GREEN_ED_IMPURITY_SOLVER_H
#define GREEN_ED_IMPURITY_SOLVER_H

#include "common_defs.h"

namespace green::impurity {
  /// Assemble the ed_solver command line. User-supplied `user_params` come first,
  /// so the appended, model-derived arguments win under green-params "last wins".
  /// When `grid_file` is non-empty, appends --FREQ_FILE/--FREQ_PATH for the
  /// Matsubara index grid; when empty, neither is injected.
  std::string build_ed_command(const std::string& exec, const std::string& user_params, const std::string& input_file,
                               const std::string& output_file, int nsites, int norbitals, double beta,
                               const std::string& grid_file);

  /// Resolve a --grid_file value the way green-grids does (working directory,
  /// then the grids source and install data directories) so that ed_solver,
  /// which opens FREQ_FILE as given, receives a usable path. Empty stays empty.
  std::string resolve_ed_grid_file(const std::string& grid_file);

  class ed_impurity_solver {
  public:
    ed_impurity_solver(const std::string& input_file, const std::string& bath_file, const std::string& impurity_solver_exec,
                       const std::string& impurity_solver_params, const std::string& root, const std::string& grid_file,
                       bath_fitting_method bf_method = NORM_L2_TRAPZ, double bf_freq_cutoff = -1.0,
                       esprit_map bf_map = esprit_map::JOUKOWSKY, esprit_map_parameters bf_map_parameters = {});

    std::tuple<ztensor<3>, ztensor<4>> solve(size_t imp_n, const grids::transformer_t& ft, double mu, const ztensor<3>& ovlp,
                                             const ztensor<3>& hcore_eff, const ztensor<3>& delta_1, const ztensor<4>& delta_w,
                                             const dtensor<4>& interaction, const ztensor<4>& g_w) const;

  private:
    std::string             _input_file;
    std::string             _impurity_solver_exec;
    std::string             _impurity_solver_params;
    std::string             _root;
    std::string             _grid_file;
    bath_fitting_method     _bf_method;
    double                  _bf_freq_cutoff;
    esprit_map              _bf_map;
    esprit_map_parameters   _bf_map_parameters;
    std::vector<dtensor<2>> _initial_bath;
    std::vector<itensor<1>> _bath_structure;
  };

}  // namespace green::impurity

#endif  // GREEN_ED_IMPURITY_SOLVER_H
