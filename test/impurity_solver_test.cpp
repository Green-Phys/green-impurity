/*
 * Copyright (c) 2024 University of Michigan
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this
 * software and associated documentation files (the “Software”), to deal in the Software
 * without restriction, including without limitation the rights to use, copy, modify,
 * merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the following
 * conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or
 * substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
 * PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
 * FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#define CATCH_CONFIG_RUNNER
#include "green/impurity/impurity_solver.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/catch_session.hpp>
#include <catch2/matchers/catch_matchers.hpp>

#include <mpi.h>
#include <filesystem>

namespace green::impurity {
  ztensor<4> compute_local_obj(const ztensor<5>& obj, const ztensor<3>& x_k, const grids::transformer_t& ft, const bz_utils_t& bz_utils, size_t ns, size_t nso) {
    ztensor<4> obj_loc(ft.sd().repn_fermi().nts(), ns, nso, nso);
    for (size_t it = 0; it < obj.shape()[0]; ++it) {
      for (size_t is = 0; is < obj.shape()[1]; ++is) {
        auto obj_full = bz_utils.ibz_to_full(obj(it, is));
        auto x_k_full = bz_utils.ibz_to_full(x_k);
        for (size_t ik = 0; ik < obj_full.shape()[0]; ++ik) {
          matrix(obj_loc(it, is)) += matrix(x_k_full(ik)) * matrix(obj_full(ik)) * matrix(x_k_full(ik)).adjoint();
        }
      }
    }
    obj_loc /= bz_utils.nk();
    return obj_loc;
  }

  ztensor<3> compute_local_obj(const ztensor<4>& obj, const ztensor<3>& x_k, const bz_utils_t& bz_utils, size_t ns, size_t nso, bool ibz=true) {
    ztensor<3> obj_loc(ns, nso, nso);
    for (size_t is = 0; is < obj.shape()[0]; ++is) {
      auto obj_full = ibz ? bz_utils.ibz_to_full(obj(is)) : obj(is).copy();
      auto x_k_full = bz_utils.ibz_to_full(x_k);
      for (size_t ik = 0; ik < obj_full.shape()[0]; ++ik) {
        matrix(obj_loc(is)) += matrix(x_k_full(ik)) * matrix(obj_full(ik)) * matrix(x_k_full(ik)).adjoint();
      }
    }
    obj_loc /= bz_utils.nk();
    return obj_loc;
  }
}

void impurity_solver_test(std::string impurity_solver_type, std::string dc_data_prefix = "",
                          std::string impurity_solver_exec = TRUE_EXECUTABLE, std::string impurity_solver_params = "",
                          std::string bath_fitting_method = "NORM_L2_TRAPZ", std::string esprit_map = "JOUKOWSKY") {
  std::string test_file   = TEST_PATH + "/data.h5"s;
  std::string bath_file   = TEST_PATH + "/bath.txt"s;
  std::string input_file   = TEST_PATH + "/transform.h5"s;
  std::string weak_input_file   = TEST_PATH + "/input.h5"s;
  std::string weak_sim_file   = TEST_PATH + "/data.h5"s;
  std::string grid_file   = GRID_PATH + "/ir/1e4.h5"s;
  green::params::params p;
  green::symmetry::define_parameters(p);
  green::grids::define_parameters(p);
  green::impurity::define_parameters(p);
  p.define<bool>("spin_symm", "", false);
  p.define<std::string>("bath_file", "", bath_file);
  p.define<std::string>("impurity_solver", "", impurity_solver_type);
  p.define<std::string>("impurity_solver_exec", "", impurity_solver_exec);
  p.define<std::string>("impurity_solver_params", "", impurity_solver_params);
  p.define<std::string>("dc_data_prefix", "", dc_data_prefix);
  p.define<std::string>("seet_root_dir", "", TEST_OUTPUT_PATH + ""s);
  p.define<std::string>("seet_input", "", input_file);
  if (impurity_solver_type == "INCHWORM") {
    p.define<std::string>("itermax", "", "1");
  }

  std::string map_overrides;
  if (bath_fitting_method == "ESPRIT_REFINED") {
    map_overrides = esprit_map == "JOUKOWSKY" ? " --bath_fitting_esprit_omega_0 0.75"
        : " --bath_fitting_esprit_omega_p 1.25 --bath_fitting_esprit_eta 0.15";
  }
  p.parse("test --BETA 100 --grid_file " + grid_file + " --input_file " + weak_input_file +
          " --bath_fitting_method " + bath_fitting_method + " --bath_fitting_esprit_map " + esprit_map + map_overrides);

  green::grids::transformer_t ft(p);
  green::impurity::bz_utils_t bz_utils(p);
  auto dummy_dc = [](std::string, int, green::utils::shared_object<green::impurity::ztensor<5>>&, green::impurity::ztensor<4>&, green::utils::shared_object<green::impurity::ztensor<5>>&) {
    return;
  };
  green::impurity::impurity_solver solver(p, ft, bz_utils, dummy_dc);
  green::impurity::ztensor<4> sigma1_k;
  green::impurity::ztensor<5> sigma_k;
  green::impurity::ztensor<5> g_k;
  green::impurity::ztensor<4> h_core_k;
  green::impurity::ztensor<4> ovlp_k;
  green::impurity::ztensor<3> x_k;
  green::impurity::ztensor<3> x_inv_k;
  double mu;
  {
    green::h5pp::archive ar(weak_sim_file, "r");
    ar["data/G_tau/data"] >> g_k;
    ar["data/Selfenergy/data"] >> sigma_k;
    ar["data/Sigma1"] >> sigma1_k;
    ar["data/mu"] >> mu;
    ar.close();
    ar.open(weak_input_file, "r");
    green::impurity::dtensor<5> xx;
    ar["HF/H-k"] >> xx;
    std::array<size_t, 4> shape{};
    std::copy(xx.shape().begin(), xx.shape().end()-1, shape.begin());
    h_core_k = xx.view<std::complex<double>>().reshape(shape).copy();
    ar["HF/S-k"] >> xx;
    ovlp_k = xx.view<std::complex<double>>().reshape(shape).copy();
    ar.close();
    ar.open(input_file, "r");
    ar["X_k"] >> x_k;
    ar["X_inv_k"] >> x_inv_k;
  }
  size_t ns = ovlp_k.shape()[0];
  size_t nso = ovlp_k.shape()[2];
  auto sigma = green::impurity::compute_local_obj(sigma_k, x_k, ft, bz_utils, ns, nso);
  auto g = green::impurity::compute_local_obj(g_k, x_inv_k, ft, bz_utils, ns, nso);
  auto ovlp = green::impurity::compute_local_obj(ovlp_k, x_k, bz_utils, ns, nso, false);
  auto h_core = green::impurity::compute_local_obj(h_core_k, x_k, bz_utils, ns, nso, false);
  auto sigma1 = green::impurity::compute_local_obj(sigma1_k, x_k, bz_utils, ns, nso);

  solver.solve(mu, ovlp, h_core, sigma1, sigma1, sigma, g);
}

TEST_CASE("Impurity Solver") {
  // All solver output goes to a dedicated scratch directory in the build tree,
  // so the source-tree test/data/ fixtures are never mutated.
  std::filesystem::remove_all(TEST_OUTPUT_PATH);
  std::filesystem::create_directories(TEST_OUTPUT_PATH);

  SECTION("ED") {
    // ED_FAKE_EXECUTABLE is a tiny helper (test/ed_test.cpp) that writes
    // zero-valued results/Sigma_{inf_ij,ij} so the solver's post-run read
    // succeeds and the full solver code path is exercised.
    const auto [method, mapping] = GENERATE(std::pair{"NORM_L2_TRAPZ", "JOUKOWSKY"},
                                            std::pair{"ESPRIT", "JOUKOWSKY"},
                                            std::pair{"ESPRIT_REFINED", "JOUKOWSKY"},
                                            std::pair{"ESPRIT_REFINED", "SHIFTED_MOBIUS"});
    CAPTURE(method, mapping);
    impurity_solver_test("ED", "", ED_FAKE_EXECUTABLE, "", method, mapping);
    // Verify that ed.{imp}.input.h5 was written with correct structure.
    // nb=8 for imp 0 (bath_structure=[4,4]), nb=4 for imp 1 (bath_structure=[2,2]), nio=2 for both.
    const std::array<size_t, 2> expected_nb = {8, 4};
    for (int imp = 0; imp < 2; ++imp) {
      std::string ed_file = TEST_OUTPUT_PATH + "/ed."s + std::to_string(imp) + ".input.h5";
      REQUIRE(std::filesystem::exists(ed_file));
      green::h5pp::archive ar(ed_file, "r");
      // Bath discretization: Epsk has shape (nb, ns)
      green::impurity::dtensor<2> epsk;
      ar["Bath/Epsk/values"] >> epsk;
      REQUIRE(epsk.shape()[0] == expected_nb[imp]);
      // Interaction tensor: shape (2, 2, nio, nio, nio, nio), nio=2
      green::impurity::dtensor<6> interaction;
      ar["interaction/values"] >> interaction;
      REQUIRE(interaction.shape()[2] == 2);
      REQUIRE(interaction.shape()[3] == 2);
    }
    std::filesystem::remove_all(TEST_OUTPUT_PATH);
  }

  SECTION("ED rejects incompatible static result shape") {
    REQUIRE_THROWS_WITH(impurity_solver_test("ED", "", ED_FAKE_EXECUTABLE, "--INVALID_SHAPE=Sigma_inf_ij"),
                        "ED result Sigma_inf_ij shape mismatch");
  }

  SECTION("ED rejects incompatible dynamic result shape") {
    REQUIRE_THROWS_WITH(impurity_solver_test("ED", "", ED_FAKE_EXECUTABLE, "--INVALID_SHAPE=Sigma_ij"),
                        "ED result Sigma_ij shape mismatch");
  }

  SECTION("INCHWORM") {
    impurity_solver_test("INCHWORM");
    // Check if Hamiltonian data files were created successfully for all impurities
    REQUIRE(std::filesystem::exists("imp_0_hopping.txt"));
    REQUIRE(std::filesystem::exists("imp_0_delta.txt"));
    REQUIRE(std::filesystem::exists("imp_0_Uijkl_phys.txt"));
    REQUIRE(std::filesystem::exists("imp_0_Uijkl_cthyb.txt"));
    REQUIRE(std::filesystem::exists("imp_0_Uijkl_chem.txt"));
    REQUIRE(std::filesystem::exists("imp_1_hopping.txt"));
    REQUIRE(std::filesystem::exists("imp_1_delta.txt"));
    REQUIRE(std::filesystem::exists("imp_1_Uijkl_phys.txt"));
    REQUIRE(std::filesystem::exists("imp_1_Uijkl_cthyb.txt"));
    REQUIRE(std::filesystem::exists("imp_1_Uijkl_chem.txt"));
    // Check hopping file data
    {
      std::ifstream hop_file("imp_0_hopping.txt");
      std::string line;
      size_t n_terms = 16;
      size_t count = 0;
      while (std::getline(hop_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    {
      std::ifstream hop_file("imp_1_hopping.txt");
      std::string line;
      size_t n_terms = 16;
      size_t count = 0;
      while (std::getline(hop_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    // Check Delta file data
    {
      std::ifstream delta_file("imp_0_delta.txt");
      std::string line;
      size_t n_terms = 16 * 101;
      size_t count = 0;
      while (std::getline(delta_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    {
      std::ifstream delta_file("imp_1_delta.txt");
      std::string line;
      size_t n_terms = 16 * 101;
      size_t count = 0;
      while (std::getline(delta_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    // Check Uijkl file data
    {
      std::ifstream U_file("imp_0_Uijkl_chem.txt");
      std::string line;
      // read number of non-zero terms from the heaer
      std::getline(U_file, line);
      size_t n_terms = std::stol(line);
      size_t count = 0;
      while (std::getline(U_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    {
      std::ifstream U_file("imp_0_Uijkl_phys.txt");
      std::string line;
      // read number of non-zero terms from the heaer
      std::getline(U_file, line);
      size_t n_terms = std::stol(line);
      size_t count = 0;
      while (std::getline(U_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    {
      std::ifstream U_file("imp_0_Uijkl_cthyb.txt");
      std::string line;
      // read number of non-zero terms from the heaer
      std::getline(U_file, line);
      size_t n_terms = std::stol(line);
      size_t count = 0;
      while (std::getline(U_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    {
      std::ifstream U_file("imp_1_Uijkl_chem.txt");
      std::string line;
      std::getline(U_file, line);
      size_t n_terms = std::stol(line);
      size_t count = 0;
      while (std::getline(U_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    {
      std::ifstream U_file("imp_1_Uijkl_phys.txt");
      std::string line;
      std::getline(U_file, line);
      size_t n_terms = std::stol(line);
      size_t count = 0;
      while (std::getline(U_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    {
      std::ifstream U_file("imp_1_Uijkl_cthyb.txt");
      std::string line;
      std::getline(U_file, line);
      size_t n_terms = std::stol(line);
      size_t count = 0;
      while (std::getline(U_file, line)) {
        ++count;
      }
      REQUIRE(n_terms == count);
    }
    // Cleanup: Remove all files (best-effort; do not fail test on cleanup)
    std::filesystem::remove("imp_0_hopping.txt");
    std::filesystem::remove("imp_0_delta.txt");
    std::filesystem::remove("imp_0_Uijkl_chem.txt");
    std::filesystem::remove("imp_0_Uijkl_phys.txt");
    std::filesystem::remove("imp_0_Uijkl_cthyb.txt");
    std::filesystem::remove("imp_1_hopping.txt");
    std::filesystem::remove("imp_1_delta.txt");
    std::filesystem::remove("imp_1_Uijkl_chem.txt");
    std::filesystem::remove("imp_1_Uijkl_phys.txt");
    std::filesystem::remove("imp_1_Uijkl_cthyb.txt");
  }

  SECTION("GW") {
    // Create minimal DC integral fixture files for each impurity.
    // Both impurities have nio=2; we use naux=1 and chunk_size=1 to keep fixtures small.
    // The GW solver reads: dummy.h5 (params/nao, params/nso, params/NQ),
    //   meta.h5 (chunk_size), VQ_0.h5 ("0": chunk_size*naux*nio*nio complex doubles).
    std::string dc_prefix = TEST_OUTPUT_PATH + "/dc"s;
    green::impurity::ztensor<3> impurity_transform(1, 2, 2);
    impurity_transform.set_zero();
    impurity_transform(0, 0, 1) = std::complex<double>(0.0, 1.0);
    impurity_transform(0, 1, 0) = std::complex<double>(0.0, -1.0);
    for (int imp = 0; imp < 2; ++imp) {
      std::string dc_dir = dc_prefix + "." + std::to_string(imp);
      std::filesystem::create_directories(dc_dir);
      {
        green::h5pp::archive ar(dc_dir + "/dummy.h5", "w");
        ar["params/nao"] << (int)2;
        ar["params/nso"] << (int)2;
        ar["params/NQ"]  << (size_t)1;
        ar["symmetry/k/k_sym_transform_ao"] << impurity_transform;
      }
      {
        green::h5pp::archive ar(dc_dir + "/meta.h5", "w");
        ar["chunk_size"] << (size_t)1;
      }
      {
        // 1 chunk * 1 aux * 2 orb * 2 orb = 4 complex<double> = 8 doubles
        green::h5pp::archive ar(dc_dir + "/VQ_0.h5", "w");
        std::vector<double> zeros(8, 0.0);
        ar["0"] << zeros;
      }
    }

    const auto [method, mapping] = GENERATE(std::pair{"NORM_L2_TRAPZ", "JOUKOWSKY"},
                                            std::pair{"ESPRIT", "JOUKOWSKY"},
                                            std::pair{"ESPRIT_REFINED", "JOUKOWSKY"},
                                            std::pair{"ESPRIT_REFINED", "SHIFTED_MOBIUS"});
    CAPTURE(method, mapping);
    impurity_solver_test("GW", dc_prefix, TRUE_EXECUTABLE, "", method, mapping);

    // Verify that gw.{imp}.input.h5 and gw.{imp}.sim.h5 were written for each impurity.
    // nao_eff = nio + nb: imp 0 has nb=8 -> nao_eff=10; imp 1 has nb=4 -> nao_eff=6.
    const std::array<size_t, 2> expected_nao_eff = {10, 6};
    for (int imp = 0; imp < 2; ++imp) {
      std::string prefix = TEST_OUTPUT_PATH + "/gw."s + std::to_string(imp);
      REQUIRE(std::filesystem::exists(prefix + ".input.h5"));
      REQUIRE(std::filesystem::exists(prefix + ".sim.h5"));

      // H-k in the GW input file covers the full impurity+bath system
      {
        green::h5pp::archive ar(prefix + ".input.h5", "r");
        green::impurity::ztensor<4> hk, fk, sk;
        ar["HF/H-k"] >> hk;
        REQUIRE(hk.shape()[2] == expected_nao_eff[imp]);
        REQUIRE(hk.shape()[3] == expected_nao_eff[imp]);
        REQUIRE(ar.get_attribute<std::string>("__green_version__") == "1.1.0");
        ar["HF/Fock-k"] >> fk;
        ar["HF/S-k"] >> sk;
        REQUIRE(fk.shape() == hk.shape());
        REQUIRE(sk.shape() == hk.shape());
        for (const auto& name : {"HF/H-k", "HF/Fock-k", "HF/S-k"})
          REQUIRE_FALSE(ar[name].has_attribute("__complex__"));
        green::impurity::ztensor<3> transform;
        ar["symmetry/k/k_sym_transform_ao"] >> transform;
        REQUIRE(transform.shape() == sk(0).shape());
        for (size_t is = 0; is < hk.shape()[0]; ++is)
          for (size_t i = 0; i < expected_nao_eff[imp]; ++i)
            for (size_t j = 0; j < expected_nao_eff[imp]; ++j) {
              REQUIRE(fk(is, 0, i, j) == hk(is, 0, i, j));
              REQUIRE(sk(is, 0, i, j) == std::complex<double>(i == j ? 1.0 : 0.0));
              const auto expected_transform = (i < 2 && j < 2)
                  ? impurity_transform(0, i, j) : std::complex<double>(i == j ? 1.0 : 0.0);
              REQUIRE(transform(0, i, j) == expected_transform);
            }
      }

      // Sim file: self-energy must be zero-initialized and have the right orbital dimension
      {
        green::h5pp::archive ar(prefix + ".sim.h5", "r");
        size_t iter;
        ar["iter"] >> iter;
        REQUIRE(iter == 1);
        green::impurity::ztensor<4> sigma_inf;
        ar["iter1/Sigma1"] >> sigma_inf;
        REQUIRE(sigma_inf.shape()[2] == expected_nao_eff[imp]);
        REQUIRE(sigma_inf.shape()[3] == expected_nao_eff[imp]);
        bool all_zero = true;
        for (size_t is = 0; is < sigma_inf.shape()[0] && all_zero; ++is)
          for (size_t i = 0; i < sigma_inf.shape()[2] && all_zero; ++i)
            for (size_t j = 0; j < sigma_inf.shape()[3] && all_zero; ++j)
              if (std::abs(sigma_inf(is, 0, i, j)) > 1e-15) all_zero = false;
        REQUIRE(all_zero);
      }
    }

    std::filesystem::remove_all(TEST_OUTPUT_PATH);
  }

  SECTION("Exception Handling") {
    // Unknown impurity_solver string: parse_impurity_solver_type() throws
    // incorr_impurity_solver_type from the impurity_solver constructor before
    // any child process is launched.
    REQUIRE_THROWS_AS(impurity_solver_test("XYZ"), green::impurity::incorr_impurity_solver_type);
    // Use some random executable (does not exist) to run ED solver
    // should throw an error in execution
    REQUIRE_THROWS_AS(impurity_solver_test("ED", "", "abc.exe"), green::impurity::impurity_solver_exec_error);
    // Use /bin/true
    // a legit executable that runs correctly, but does not generate output
    REQUIRE_THROWS_AS(impurity_solver_test("ED", ""), green::impurity::impurity_result_not_found);
  }
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int result = Catch::Session().run(argc, argv);
  MPI_Finalize();
  return result;
}
