#include <green/impurity/bath_fitting.h>
#include <green/impurity/ed_impurity_solver.h>

#include <green/grids/common_defs.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

namespace green::impurity {

  std::string build_ed_command(const std::string& exec, const std::string& user_params, const std::string& input_file,
                               const std::string& output_file, int nsites, int norbitals, double beta,
                               const std::string& grid_file) {
    // Pass beta at full double precision: std::to_string rounds to 6 decimals,
    // which would put ed_solver's Matsubara frequencies off the embedding grid.
    std::ostringstream beta_str;
    beta_str << std::setprecision(std::numeric_limits<double>::max_digits10) << beta;
    std::string cmd = exec + " " + user_params + " --NSITES=" + std::to_string(nsites) + " --NSPINS=2" +
                      " --INPUT_FILE=" + input_file + " --OUTPUT_FILE=" + output_file + " --solver.SECTOR=false" +
                      " --siam.NORBITALS=" + std::to_string(norbitals) + " --lanc.BETA=" + beta_str.str();
    if (!grid_file.empty()) {
      cmd += " --FREQ_FILE=" + grid_file + " --FREQ_PATH=/fermi/ngrid";
    }
    return cmd;
  }

  std::string resolve_ed_grid_file(const std::string& grid_file) {
    return grid_file.empty() ? std::string() : grids::grid_path(grid_file);
  }

  ed_impurity_solver::ed_impurity_solver(const std::string& input_file, const std::string& bath_file,
                                         const std::string& impurity_solver_exec, const std::string& impurity_solver_params,
                                         const std::string& root, const std::string& grid_file, bath_fitting_method bf_method,
                                         double bf_freq_cutoff, esprit_map bf_map, esprit_map_parameters bf_map_parameters) :
      _input_file(input_file), _impurity_solver_exec(impurity_solver_exec), _impurity_solver_params(impurity_solver_params),
      _root(root), _grid_file(grid_file), _bf_method(bf_method), _bf_freq_cutoff(bf_freq_cutoff), _bf_map(bf_map),
      _bf_map_parameters(bf_map_parameters) {
    size_t        nimp;
    h5pp::archive ar(input_file, "r");
    ar["nimp"] >> nimp;
    ar.close();
    if (!std::filesystem::exists(bath_file)) throw std::runtime_error("Bath structure file does not exist");
    std::ifstream ff(bath_file);
    for (size_t imp = 0; imp < nimp; ++imp) {
      std::vector<double> bath;
      std::vector<int>    bath_structure;
      size_t              nio, nbo;
      ff >> nio >> nbo;
      for (size_t io = 0; io < nio; ++io) {
        int nb_io;
        ff >> nb_io;
        bath_structure.push_back(nb_io);
      }
      for (size_t bo = 0; bo < nbo * 2; ++bo) {
        double b;
        ff >> b;
        bath.push_back(b);
      }
      // Store single-spin template; tiling to actual ns happens in solve()
      dtensor<2> initial_bath(1, bath.size());
      itensor<1> bath_struct(bath_structure.size());
      std::copy(bath.begin(), bath.end(), initial_bath(0).begin());
      std::copy(bath_structure.begin(), bath_structure.end(), bath_struct.begin());
      _initial_bath.push_back(initial_bath);
      _bath_structure.push_back(bath_struct);
    }
  }

  std::tuple<ztensor<3>, ztensor<4>> ed_impurity_solver::solve(size_t imp_n, const grids::transformer_t& ft, double mu,
                                                                const ztensor<3>& ovlp, const ztensor<3>& hcore_eff,
                                                                const ztensor<3>& delta_1, const ztensor<4>& delta_w,
                                                                const dtensor<4>& interaction, const ztensor<4>& g_w) const {
    ztensor<3> sigma_inf_new(delta_1.shape());
    ztensor<4> sigma_new(delta_w.shape());
    size_t     ns    = ovlp.shape()[0];
    size_t     nbath = _initial_bath[imp_n].shape()[1];
    dtensor<2> initial_bath_tiled(ns, nbath);
    for (size_t is = 0; is < ns; ++is)
      std::copy(_initial_bath[imp_n](0).begin(), _initial_bath[imp_n](0).end(), initial_bath_tiled(is).begin());
    auto [delta_out, bath_arr] =
        minimize(ft.sd().repn_fermi().wsample() * 1.0i, delta_w, initial_bath_tiled, _bath_structure[imp_n], _bf_freq_cutoff, _bf_method, _bf_map, _bf_map_parameters);
    {
      std::ofstream ofile(_root + "/bath.dat", std::ios_base::out);
      for (auto b : bath_arr) {
        ofile << b << " ";
      }
      ofile << std::endl;
    }
    size_t                  nio = ovlp.shape()[2];
    size_t                  nb  = std::reduce(_bath_structure[imp_n].begin(), _bath_structure[imp_n].end());
    dtensor<2>              Epsk(nb, ns);
    std::vector<dtensor<2>> Vk;
    for (size_t is = 0; is < ns; ++is) {
      for (size_t io = 0, ik = 0, shift = 0; io < nio; ++io) {
        size_t nk = _bath_structure[imp_n](io);
        for (size_t iik = 0; iik < nk; ++iik, ++ik) {
          Epsk(ik, is) = bath_arr(is, shift + nk + iik);
        }
        shift += 2 * nk;
      }
    }
    for (size_t io = 0; io < nio; ++io) {
      dtensor<2> Vk_(Epsk.shape());
      for (size_t io2 = 0, ik = 0, shift = 0; io2 < nio; io2++) {
        size_t nk = _bath_structure[imp_n](io2);
        for (size_t iik = 0; iik < nk; ++iik, ++ik) {
          for (size_t is = 0; is < ns; ++is) {
            if (io == io2) Vk_(ik, is) = bath_arr(is, shift + iik);
          }
        }
        shift += 2 * nk;
      }
      Vk.push_back(Vk_);
    }
    ztensor<4> g0_imp(delta_out.shape());
    for (size_t iw = 0; iw < delta_out.shape()[0]; ++iw) {
      for (size_t is = 0; is < ns; ++is) {
        auto g_inv_w_imp =
            matrix(ovlp(is)) * (ft.wsample_fermi()(iw) * 1.0i + mu) - matrix(hcore_eff(is)) - matrix(delta_1(is)) - matrix(delta_out(iw, is));
        auto xxx               = g_inv_w_imp.inverse().eval();
        matrix(g0_imp(iw, is)) = xxx;
      }
    }
    {
      h5pp::archive data(_root + "/ed." + std::to_string(imp_n) + ".input.h5", "w");
      data["freq"] << ft.wsample_fermi();
      data["G0_imp/data"] << g0_imp.view<double>();
      data["G_imp/data"] << g_w;
      data["Delta/data"] << delta_out;
      data["Delta/data_in"] << delta_w;
      data["Delta/static"] << delta_1;

      itensor<2> sectors(1, 2);
      sectors(0, 0) = 0;
      sectors(0, 1) = 0;
      auto hop_g    = data["sectors"];
      hop_g["values"] << sectors;
      auto bath   = data["Bath"];
      // Post process H0->H0_imp
      auto H0_imp = ndarray::transpose(hcore_eff + delta_1, "sij->ijs").astype<double>();

      bath["Epsk/values"] << Epsk;
      for (size_t io = 0; io < nio; ++io) {
        bath["Vk_" + std::to_string(io) + "/values"] << Vk[io];
        data["H0_" + std::to_string(io) + "/values"] << H0_imp(io);
      }
      dtensor<6> interaction_(2, 2, nio, nio, nio, nio);

      // transform interaction into physics convention
      auto interaction_phys = ndarray::transpose(interaction, "ijkl->ikjl");

      interaction_(0, 0) << interaction_phys;
      interaction_(0, 1) << interaction_phys;
      interaction_(1, 0) << interaction_phys;
      interaction_(1, 1) << interaction_phys;
      data["interaction/values"] << interaction_;
      data["mu"] << mu;
      if (nio > 1) {
        // Store the list of ordered orbital pairs for which G(io, jo) should be calculated
        // NOTE: Diagonal part of G is handled differently
        itensor<2> orbitals(nio * nio - nio, 2);
        for (size_t io = 0, iii = 0; io < nio; ++io) {
          for (size_t jo = 0; jo < nio; ++jo) {
            if (io != jo) {
              orbitals(iii, 0) = io;
              orbitals(iii, 1) = jo;
              ++iii;
            }
          }
        }
        data["GreensFunction_orbitals/values"] << orbitals;
      }
      data.close();
    }
    const std::string input_file  = _root + "/ed." + std::to_string(imp_n) + ".input.h5";
    const std::string output_file = _root + "/ed." + std::to_string(imp_n) + ".result.h5";
    std::string       run         = build_ed_command(_impurity_solver_exec, _impurity_solver_params, input_file, output_file,
                                                      static_cast<int>(nio + nb), static_cast<int>(nio), ft.sd().beta(), _grid_file);
    int sysresult = std::system(run.c_str());
    if (sysresult != 0) {
      throw impurity_solver_exec_error("ED impurity child process failed with code " + std::to_string(sysresult));
    }
    if (std::filesystem::exists(_root + "/ed." + std::to_string(imp_n) + ".result.h5")) {
      h5pp::archive ar(_root + "/ed." + std::to_string(imp_n) + ".result.h5", "r");
      // The ED solver stores each result as results/<name>/{data,shape}, where
      // data is a flat row-major real buffer. Sigma_inf_ij is real (ns, nio,
      // nio); Sigma_ij is the real view (trailing factor 2) of the complex
      // self-energy (nw, ns, nio, nio).
      std::vector<double> sinf_flat, sigma_flat;
      std::vector<size_t> sinf_shape, sigma_shape;
      ar["results/Sigma_inf_ij/data"] >> sinf_flat;
      ar["results/Sigma_ij/data"]     >> sigma_flat;
      ar["results/Sigma_inf_ij/shape"] >> sinf_shape;
      ar["results/Sigma_ij/shape"]     >> sigma_shape;

      dtensor<3> xxx(sigma_inf_new.shape());
      if (!std::equal(sinf_shape.begin(), sinf_shape.end(), xxx.shape().begin(), xxx.shape().end()))
        throw impurity_result_not_found("ED result Sigma_inf_ij shape mismatch");
      if (sinf_flat.size() != xxx.size())
        throw impurity_result_not_found("ED result Sigma_inf_ij size mismatch");
      std::copy(sinf_flat.begin(), sinf_flat.end(), xxx.data());
      sigma_inf_new << xxx;

      auto sigma_rv = sigma_new.view<double>();
      if (!std::equal(sigma_shape.begin(), sigma_shape.end(), sigma_rv.shape().begin(), sigma_rv.shape().end()))
        throw impurity_result_not_found("ED result Sigma_ij shape mismatch");
      if (sigma_flat.size() != sigma_rv.size())
        throw impurity_result_not_found("ED result Sigma_ij size mismatch");
      std::copy(sigma_flat.begin(), sigma_flat.end(), sigma_rv.data());
    } else {
      throw impurity_result_not_found("ED impurity result file not found: " + _root + "/ed." + std::to_string(imp_n) + ".result.h5");
    }
    return std::make_tuple(sigma_inf_new, sigma_new);
  }

}  // namespace green::impurity
