#include <catch2/catch_test_macros.hpp>

#include <green/h5pp/archive.h>
#include <green/impurity/ed_impurity_solver.h>

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using green::impurity::build_ed_command;
using green::impurity::resolve_ed_grid_file;

TEST_CASE("ed command uses solver.SECTOR, not arpack.SECTOR") {
  auto c = build_ed_command("ed", "--solver.NEV=4", "in.h5", "out.h5", 8, 2, 100.0, "");
  REQUIRE(c.find("--solver.SECTOR=false") != std::string::npos);
  REQUIRE(c.find("--arpack.SECTOR") == std::string::npos);
  REQUIRE(c.find("--FREQ_FILE") == std::string::npos);  // no grid => no FREQ
  REQUIRE(c.find("--NSITES=8") != std::string::npos);
  REQUIRE(c.find("--siam.NORBITALS=2") != std::string::npos);
}

TEST_CASE("ed command injects FREQ when grid_file is set") {
  auto c = build_ed_command("ed", "", "in.h5", "out.h5", 8, 2, 100.0, "/g/1e4.h5");
  REQUIRE(c.find("--FREQ_FILE=/g/1e4.h5 --FREQ_PATH=/fermi/ngrid") != std::string::npos);
}

TEST_CASE("injected args come after user params (override wins)") {
  auto c = build_ed_command("ed", "--solver.SECTOR=true", "in.h5", "out.h5", 8, 2, 100.0, "");
  REQUIRE(c.find("--solver.SECTOR=true") < c.find("--solver.SECTOR=false"));
}

TEST_CASE("lanc.BETA is passed at full double precision") {
  const double beta = 1.0 / 0.3;  // 3.3333333333333335; std::to_string gives 3.333333
  auto         c    = build_ed_command("ed", "", "in.h5", "out.h5", 8, 2, beta, "");
  const auto   pos  = c.find("--lanc.BETA=");
  REQUIRE(pos != std::string::npos);
  const std::string value = c.substr(pos + 12, c.find(' ', pos) - pos - 12);
  REQUIRE(std::strtod(value.c_str(), nullptr) == beta);  // exact round trip
}

TEST_CASE("grid_file is resolved like green-grids before it is passed to ed_solver") {
  REQUIRE(resolve_ed_grid_file("").empty());

  // A bare name such as ir/1e4.h5 is how --grid_file is normally given; ed_solver
  // opens FREQ_FILE verbatim, so it must receive the resolved path.
  const std::string resolved = resolve_ed_grid_file("ir/1e4.h5");
  REQUIRE(std::filesystem::equivalent(resolved, std::string(GRID_PATH) + "/ir/1e4.h5"));

  // The injected FREQ_PATH must hold the Matsubara index grid ed_solver reads.
  std::vector<long> ngrid;
  green::h5pp::archive ar(resolved, "r");
  ar["/fermi/ngrid"] >> ngrid;
  ar.close();
  REQUIRE(!ngrid.empty());
  // Fermionic Matsubara indices: the sampling set is symmetric under n -> -n-1
  // (omega -> -omega), which a frequency/tau dataset would not satisfy.
  for (std::size_t i = 0; i < ngrid.size(); ++i) {
    REQUIRE(ngrid[i] == -ngrid[ngrid.size() - 1 - i] - 1);
  }
}
