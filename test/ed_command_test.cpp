#include <catch2/catch_test_macros.hpp>

#include <green/impurity/ed_impurity_solver.h>

using green::impurity::build_ed_command;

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
