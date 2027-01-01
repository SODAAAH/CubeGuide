# CubeGuide — Rust `min2phase` Solver Stress Test Report

This report documents **Phase 5**: exhaustive verification of CubeGuide's actual native Rust two-phase solver (`rust/cubeguide_solver`, MIT-licensed `min2phase` core) across **1,200 mathematically valid cube states** and **200 structured invalid cube states**, cross-verified independently in both Rust and Kotlin.

---

## Executive Summary

| Metric | Result |
| :--- | :--- |
| **Rust Crate Unit Tests (`cargo test --release`)** | **8 / 8 passed** (`2.28 s`, `cargo fmt --check` clean) |
| **Valid Legal Cube States Tested** | **1,200** (`1,191` unique canonical states) |
| **Solve Success Rate** | **100.00%** (`1,200 / 1,200`) |
| **Independent Rust Replay Verification (`apply_moves_checked == SOLVED`)** | **100.00%** (`1,200 / 1,200`) |
| **Inverse-Solution Consistency (`SOLVED · inv(sol) == start`)** | **100.00%** (`1,200 / 1,200`) |
| **Independent Kotlin Replay Verification (`CubeState.applyMoves`)** | **100.00%** (`1,200 / 1,200`) |
| **Invalid Cube States Tested** | **200** (8 defect classes × 25 each) |
| **Invalid-State Rejection Rate (Rust `validate_facelet` + solver)** | **100.00%** (`200 / 200` rejected, `0` false accepts) |
| **Invalid-State Rejection Rate (Kotlin `CubeValidator`)** | **100.00%** (`200 / 200` rejected, `0` false accepts) |
| **Pruning Table Initialization Time (host i7-7700)** | **`32 ms`** |
| **`FastPractical` Solve Latency (host i7-7700, 1 thread)** | Avg **`9.701 ms`**, Median **`4.448 ms`**, P95 **`22.197 ms`**, P99 **`130.949 ms`**, Max **`864.085 ms`** |
| **Solution Length Distribution (HTM)** | Min **`0`**, Avg **`12.856`**, P95 **`20`**, Max **`21`** (all ≤ 21 HTM!) |
| **`FewestMoves` Mode Sample (`N=30` deep scrambles, 400 ms, 2 threads)** | Improved **`19 / 30` (`63.3%`)**; avg length **`19.27 → 18.37 HTM`** (`-0.90 HTM`) |
| **Android 16 Emulator JNI Verification (`NativeSolverInstrumentedTest` + `CategorizedAndroidAcceptanceTest`)** | **6 / 6** JNI tests + **34 / 34** exact-solved acceptance cubes + **5 / 5** `e2e_500` solves (**`1.13 ms` avg**, **`1.21 ms` P95**) **PASSED** |

> **Hardware Caveat:** The `1,200`-state latency numbers above were measured on the development host (Intel Core i7-7700, Windows x86_64 release build) and must not be equated directly to POCO X6 5G (Snapdragon 7s Gen 2 ARM64). On Android 16 emulator JNI, clean 20-move solve latency was `10 ms` (verified in `SimulationAndroidE2ETest`).

---

## Category-by-Category Solve Results (`N = 1,200`)

| State Category | Tested | Solved & Verified | Pass Rate |
| :--- | ---: | ---: | ---: |
| `solved` (0 moves, `ProvenOptimal`) | 1 | 1 | 100.0% |
| `one_move` (all 18 single HTM moves) | 18 | 18 | 100.0% |
| `short_2_6` (random depth 2–6) | 272 | 272 | 100.0% |
| `medium_7_15` (random depth 7–15) | 327 | 327 | 100.0% |
| `deep_16_28` (random depth 16–28) | 491 | 491 | 100.0% |
| `inverse_and_repeat` (`M · M^{-1}` cancellation) | 12 | 12 | 100.0% |
| `repeated_order4` (`X^4 == I`) | 12 | 12 | 100.0% |
| `whole_cube_orientation` (all 24 SO(3) rotations) | 24 | 24 | 100.0% |
| `nonstandard_scheme` (Japanese & permuted centers) | 36 | 36 | 100.0% |
| `benchmark_superflip` (20 HTM God's number) | 1 | 1 | 100.0% |
| `benchmark_checkerboard` | 1 | 1 | 100.0% |
| `benchmark_cube_in_cube` | 1 | 1 | 100.0% |
| `benchmark_anaconda` | 1 | 1 | 100.0% |
| `benchmark_near_solved_rlb2` / `l2d2` / `d2r2` | 3 | 3 | 100.0% |
| **Total** | **1,200** | **1,200** | **100.0%** |

---

## Invalid-State Rejection Breakdown (`N = 200`)

Every single invalid state was rejected cleanly with a structured `SolverError` before search execution:

| Rust `SolverError` Variant | Count | Underlying Defect Classes Caught |
| :--- | ---: | :--- |
| `InvalidCentersOrCounts` (`-1`) | 75 | `duplicate_center` (25), `bad_color_count` (25), `duplicate_edge_piece` (25) |
| `InvalidParity` (`-6`) | 50 | `odd_edge_swap_parity` (25), `odd_corner_swap_parity` (25) |
| `InvalidCornerOrientation` (`-5`) | 25 | `twisted_corner` (25) |
| `InvalidEdgeOrientation` (`-3`) | 25 | `flipped_edge` (25) |
| `InvalidLength` (`-1`) | 25 | `wrong_length` (25) |
| **Total Rejected** | **200 / 200** | **0 false accepts (100.0% rejection)** |

---

## Solution Length Histogram (HTM, `N = 1,200`)

| Length (HTM) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Count** | 1 | 18 | 56 | 61 | 66 | 63 | 52 | 41 | 34 | 39 | 41 | 45 | 47 | 28 | 20 | 14 | 15 | 26 | 87 | 213 | 198 | 35 |

Every single returned solution is `<= 21 HTM`, with deep random scrambles clustering tightly at `18–20 HTM`.

---

## Tail Latency Finding (`864.085 ms` Outlier on `cube_0043`)

Inspecting the 5 slowest solves out of 1,200:
1. `cube_0043` (`benchmark_superflip` — known 20 HTM God's number worst-case antipode!): **`864.085 ms`**, `21 HTM` (`R L F U2 R2 U' D' F2 R' F B U L2 B2 D2 R2 D' L2 D B2 D`).
2. `cube_0608`: `156.822 ms`, `12 HTM`.
3. `cube_0856`: `147.172 ms`, `20 HTM`.
4. `cube_0945`: `145.390 ms`, `18 HTM`.
5. `cube_0523`: `145.238 ms`, `19 HTM`.

**Root Cause:** In `FastPractical` mode (`budget_ms = 250`), `min2phase` checks the timeout deadline only after finding at least one valid Phase 1→Phase 2 solution so it never returns `NoSolutionFound` on a valid cube. On the antipodal Superflip position, Phase 1 IDA* needs `~864 ms` on 1 host thread to reach its first ≤21-move solution — completely correct behavior, and 99% of random scrambles finish in `<= 131 ms` (median `4.45 ms`).

---

## Reproduction Command

```powershell
python sim_qa/cube_generator.py --num-valid 1200 --num-invalid 200 --out-dir sim_qa/dataset
Push-Location rust\cubeguide_solver
cargo test --release
cargo run --release --example stress_solver
Pop-Location
.\gradlew.bat :app:testDebugUnitTest --tests "com.cubeguide.app.SimulationPipelineE2ETest#phase1And5CrossVerifyAll1200LegalStates200IllegalStatesAndRustSolutionsInKotlin" --no-daemon
```
