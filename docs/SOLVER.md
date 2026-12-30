# Solver Engine

CubeGuide isolates all solving math inside a native Rust library (`rust/cubeguide_solver/`, compiled to `libcubeguide_solver.so` across `arm64-v8a`, `armeabi-v7a`, `x86_64`, and `x86`) adapted from Chen Shuang's **MIT-licensed `min2phase_rust`** implementation.

## Solving Modes (Half-Turn Metric — HTM)
In HTM, `R`, `R'`, and `R2` each count as **1 move**.

| Mode | Behavior | UI Label |
| :--- | :--- | :--- |
| **Fast Practical Solve** | Fast single-pass search targeting `<= 300 ms` P95 (avg `~20 ms` on POCO X6 5G) | `Fast Practical` |
| **Fewest Moves** | Multi-threaded iterative refinement (up to `3.5 s` budget, scaled by `DeviceCapabilityManager`) with live JNI length updates and atomic cancellation | `Shortest Found — Near-Optimal` *(only 0–1 move trivial states labeled `Proven Optimal`)* |

## Safety & Correctness Guarantees
- **Double replay verification**: Every returned solution is replayed against the input cube state in both Rust and Kotlin before leaving `CubeSolverRepository`.
- **Atomic cancellation & deadlines**: Leaving the Solve Config screen cancels background deepening safely.
- **No false optimality claims**: `min2phase` solutions are not globally proven optimal unless the state is trivially `0–1` moves; the UI explicitly distinguishes `Fast Practical`, `Shortest Found — Near-Optimal`, and `Proven Optimal`.
- **Memory footprint**: `~1.5 MB` runtime RAM for coordinate/pruning tables (well suited to entry-level devices).

See `rust/cubeguide_solver/src/` and [TEST_RESULTS.md](../TEST_RESULTS.md) for verified benchmark figures (`100` random cubes: mean `19.41 HTM`, max `<= 21 HTM`, P95 `30 ms` release host).
