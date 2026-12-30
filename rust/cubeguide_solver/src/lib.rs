pub mod jni_bridge;
pub mod min2phase_core;
pub mod solver_engine;

pub use min2phase_core::{apply_moves, from_moves, random_cube, random_moves};
pub use solver_engine::{
    apply_moves_checked, init_tables, invert_moves, parse_move_tokens, validate_facelet,
    verify_solution_replay, CubeSolver, Min2PhaseSolver, MoveMetric, OptimalityStatus,
    PuzzleDefinition, SolveMode, SolveRequest, SolveResponse, SolverBackend, SolverError,
    PUZZLE_3X3X3, SOLVED_FACELET,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Instant;

    fn solve_fast(facelet: &str) -> Result<SolveResponse, SolverError> {
        let solver = Min2PhaseSolver::new();
        solver.solve_with_progress(
            &SolveRequest {
                facelet: facelet.to_string(),
                mode: SolveMode::FastPractical,
                metric: MoveMetric::Htm,
                budget_ms: 250,
                max_threads: 1,
            },
            Arc::new(AtomicBool::new(false)),
            None,
        )
    }

    #[test]
    fn test_solved_cube_proven_optimal_zero_moves() {
        let res = solve_fast(SOLVED_FACELET).expect("solved cube must succeed");
        assert_eq!(res.move_count, 0);
        assert!(res.moves.is_empty());
        assert_eq!(res.optimality, OptimalityStatus::ProvenOptimal);
        assert!(res.verified_replay);
    }

    #[test]
    fn test_single_and_short_scrambles() {
        for scramble in ["R", "R'", "R2", "U R' F2", "R U R' U'", "F R U R' U' F'"] {
            let cube = from_moves(&scramble.to_string()).expect("valid scramble");
            let res = solve_fast(&cube).expect("must solve");
            assert!(res.verified_replay, "replay failed for {}", scramble);
            assert!(verify_solution_replay(&cube, &res.raw_moves));
            assert!(res.move_count <= 21);
        }
    }

    #[test]
    fn test_known_benchmark_states_checkerboard_and_superflip() {
        // Checkerboard: 6 HTM optimal
        let checkerboard = from_moves(&"F2 B2 U2 D2 L2 R2".to_string()).unwrap();
        let res_cb = solve_fast(&checkerboard).expect("checkerboard must solve");
        assert!(res_cb.verified_replay);
        assert!(res_cb.move_count <= 10);

        // Superflip: known 20 HTM God's number state
        let superflip_moves = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2";
        let superflip = from_moves(&superflip_moves.to_string()).unwrap();
        let res_sf = solve_fast(&superflip).expect("superflip must solve");
        assert!(res_sf.verified_replay);
        assert!(res_sf.move_count >= 20 && res_sf.move_count <= 22);
    }

    #[test]
    fn test_random_valid_scrambles_100_replay_and_latency() {
        init_tables();
        let mut latencies = Vec::with_capacity(100);
        let mut lengths = Vec::with_capacity(100);

        for _ in 0..100 {
            let cube = random_cube();
            let t0 = Instant::now();
            let res = solve_fast(&cube).expect("random valid cube must solve");
            latencies.push(t0.elapsed().as_millis() as u64);
            lengths.push(res.move_count);
            assert!(res.verified_replay);
            assert!(verify_solution_replay(&cube, &res.raw_moves));
            assert!(res.move_count <= 21, "move count {} > 21", res.move_count);
            assert_ne!(res.optimality, OptimalityStatus::ProvenOptimal);
        }

        latencies.sort_unstable();
        let p95 = latencies[94];
        let avg_len: f64 = lengths.iter().sum::<usize>() as f64 / lengths.len() as f64;
        println!(
            "FastPractical 100 random cubes: P95={}ms, avg_len={:.2} HTM",
            p95, avg_len
        );
        assert!(avg_len <= 20.5);
    }

    #[test]
    fn test_fewest_moves_improves_and_labels_honestly() {
        init_tables();
        let solver = Min2PhaseSolver::new();
        let cube =
            from_moves(&"D2 L2 B2 U' R2 D B2 L2 U' F2 U L' B D' R' F U2 B2 L F'".to_string())
                .unwrap();

        let progress_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_clone = Arc::clone(&progress_hits);
        let res = solver
            .solve_with_progress(
                &SolveRequest {
                    facelet: cube.clone(),
                    mode: SolveMode::FewestMoves,
                    metric: MoveMetric::Htm,
                    budget_ms: 800,
                    max_threads: 4,
                },
                Arc::new(AtomicBool::new(false)),
                Some(Arc::new(move |_len, _probes, _ms| {
                    hits_clone.fetch_add(1, Ordering::Relaxed);
                })),
            )
            .expect("fewest moves must solve");

        assert!(res.verified_replay);
        assert!(verify_solution_replay(&cube, &res.raw_moves));
        assert!(res.move_count <= 20);
        assert_eq!(res.optimality, OptimalityStatus::ShortestFoundNearOptimal);
        assert!(progress_hits.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn test_invalid_states_strictly_rejected() {
        // 1. Bad length
        assert_eq!(
            validate_facelet("UUUU").unwrap_err(),
            SolverError::InvalidLength
        );

        // 2. Duplicate centers (U center replaced with R)
        let mut dup_center: Vec<char> = SOLVED_FACELET.chars().collect();
        dup_center[4] = 'R';
        assert_eq!(
            validate_facelet(&dup_center.into_iter().collect::<String>()).unwrap_err(),
            SolverError::InvalidCentersOrCounts
        );

        // 3. Single twisted corner (UFR corner: U8, R0, F2 rotated)
        let mut twisted: Vec<char> = SOLVED_FACELET.chars().collect();
        let tmp = twisted[8];
        twisted[8] = twisted[9];
        twisted[9] = twisted[20];
        twisted[20] = tmp;
        assert_eq!(
            validate_facelet(&twisted.into_iter().collect::<String>()).unwrap_err(),
            SolverError::InvalidCornerOrientation
        );

        // 4. Single flipped edge (UF edge: U7=7, F1=19 swapped)
        let mut flipped: Vec<char> = SOLVED_FACELET.chars().collect();
        flipped.swap(7, 19);
        assert_eq!(
            validate_facelet(&flipped.into_iter().collect::<String>()).unwrap_err(),
            SolverError::InvalidEdgeOrientation
        );

        // 5. Parity error: swap 2 edges only (UF and UR: (7,19) <-> (5,10))
        let mut bad_parity: Vec<char> = SOLVED_FACELET.chars().collect();
        bad_parity.swap(7, 5);
        bad_parity.swap(19, 10);
        assert_eq!(
            validate_facelet(&bad_parity.into_iter().collect::<String>()).unwrap_err(),
            SolverError::InvalidParity
        );

        // 6. Duplicate piece (10/8 color counts)
        let mut dup_piece: Vec<char> = SOLVED_FACELET.chars().collect();
        dup_piece[0] = 'R';
        assert_eq!(
            validate_facelet(&dup_piece.into_iter().collect::<String>()).unwrap_err(),
            SolverError::InvalidCentersOrCounts
        );
    }

    #[test]
    fn test_inverse_and_half_turns() {
        let seq = vec![
            "R".into(),
            "U'".into(),
            "F2".into(),
            "L".into(),
            "D2".into(),
            "B'".into(),
        ];
        let inv = invert_moves(&seq);
        assert_eq!(inv, vec!["B", "D2", "L'", "F2", "U", "R'"]);
        let combined = format!("{} {}", seq.join(" "), inv.join(" "));
        assert_eq!(from_moves(&combined).unwrap(), SOLVED_FACELET);
    }

    #[test]
    fn test_pre_cancelled_solve_returns_cancelled() {
        let solver = Min2PhaseSolver::new();
        let cancel = Arc::new(AtomicBool::new(true));
        let cube = random_cube();
        let err = solver
            .solve_with_progress(
                &SolveRequest {
                    facelet: cube,
                    mode: SolveMode::FewestMoves,
                    metric: MoveMetric::Htm,
                    budget_ms: 2000,
                    max_threads: 2,
                },
                cancel,
                None,
            )
            .unwrap_err();
        assert_eq!(err, SolverError::Cancelled);
    }
}
