use crate::min2phase_core::{
    self, global_sctx, global_stbl, is_cubie_solved, parse_and_verify_cubie, Cubie, IdaContext,
};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const SOLVED_FACELET: &str = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB";

/// Declarative puzzle metadata (ready for 2x2x2 / 4x4x4 staged expansion).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PuzzleDefinition {
    pub grid_size: u8,
    pub has_fixed_centers: bool,
    pub face_count: u8,
}

pub const PUZZLE_3X3X3: PuzzleDefinition = PuzzleDefinition {
    grid_size: 3,
    has_fixed_centers: true,
    face_count: 6,
};

/// Move optimization metric. v1.0 ships HTM (OBTM on 3x3x3); QTM reserved for future expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveMetric {
    Htm = 0,
    Qtm = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveMode {
    FastPractical = 0,
    FewestMoves = 1,
}

/// Honest optimality label exposed to UI.
/// ProvenOptimal is ONLY returned when optimality is mathematically verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimalityStatus {
    FastPractical = 0,
    ShortestFoundNearOptimal = 1,
    ProvenOptimal = 2,
}

impl OptimalityStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            OptimalityStatus::FastPractical => "FAST_PRACTICAL",
            OptimalityStatus::ShortestFoundNearOptimal => "SHORTEST_FOUND_NEAR_OPTIMAL",
            OptimalityStatus::ProvenOptimal => "PROVEN_OPTIMAL",
        }
    }
}

/// Future solver backend registry (prepared for RAM-gated clean-room Rust H48 IDA* in v1.5+).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverBackend {
    Min2PhaseTwoPhase,
    #[allow(dead_code)]
    H48OptimalFuture,
}

#[derive(Debug, Clone)]
pub struct SolveRequest {
    pub facelet: String,
    pub mode: SolveMode,
    pub metric: MoveMetric,
    pub budget_ms: u64,
    pub max_threads: usize,
}

#[derive(Debug, Clone)]
pub struct SolveResponse {
    pub moves: Vec<String>,
    pub raw_moves: String,
    pub move_count: usize,
    pub optimality: OptimalityStatus,
    pub elapsed_ms: u64,
    pub total_probes: u64,
    pub verified_replay: bool,
    pub cancelled: bool,
    pub backend: SolverBackend,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolverError {
    InvalidLength,
    InvalidCentersOrCounts,
    InvalidEdgeInventory,
    InvalidEdgeOrientation,
    InvalidCornerInventory,
    InvalidCornerOrientation,
    InvalidParity,
    Cancelled,
    ReplayVerificationFailed(String),
    NoSolutionFound,
}

impl SolverError {
    pub fn code(&self) -> i32 {
        match self {
            SolverError::InvalidLength => -1,
            SolverError::InvalidCentersOrCounts => -1,
            SolverError::InvalidEdgeInventory => -2,
            SolverError::InvalidEdgeOrientation => -3,
            SolverError::InvalidCornerInventory => -4,
            SolverError::InvalidCornerOrientation => -5,
            SolverError::InvalidParity => -6,
            SolverError::Cancelled => -7,
            SolverError::NoSolutionFound => -8,
            SolverError::ReplayVerificationFailed(_) => -9,
        }
    }

    pub fn message(&self) -> String {
        match self {
            SolverError::InvalidLength => "Cube string must be exactly 54 facelets.".into(),
            SolverError::InvalidCentersOrCounts => {
                "Centers must be 6 distinct colors with exactly 9 stickers each.".into()
            }
            SolverError::InvalidEdgeInventory => {
                "Invalid edge inventory: duplicate or missing edge piece.".into()
            }
            SolverError::InvalidEdgeOrientation => {
                "Edge orientation sum is odd (flipped edge).".into()
            }
            SolverError::InvalidCornerInventory => {
                "Invalid corner inventory: duplicate or missing corner piece.".into()
            }
            SolverError::InvalidCornerOrientation => {
                "Corner orientation sum is not divisible by 3 (twisted corner).".into()
            }
            SolverError::InvalidParity => {
                "Corner and edge permutation parities do not match.".into()
            }
            SolverError::Cancelled => "Solve cancelled.".into(),
            SolverError::NoSolutionFound => "No valid solution found within budget.".into(),
            SolverError::ReplayVerificationFailed(m) => {
                format!("Internal replay verification failed: {}", m)
            }
        }
    }
}

/// Puzzle-agnostic solver trait enabling drop-in H48 IDA* (v1.5+), 2x2x2, or 4x4x4 solvers.
pub trait CubeSolver: Send + Sync {
    fn puzzle(&self) -> PuzzleDefinition;
    fn backend(&self) -> SolverBackend;
    fn init(&self);
    fn solve_with_progress(
        &self,
        request: &SolveRequest,
        cancel: Arc<AtomicBool>,
        on_progress: Option<Arc<dyn Fn(usize, u64, u64) + Send + Sync>>,
    ) -> Result<SolveResponse, SolverError>;
}

pub struct Min2PhaseSolver;

impl Min2PhaseSolver {
    pub fn new() -> Self {
        Self
    }
}

pub fn init_tables() -> u64 {
    let start = Instant::now();
    min2phase_core::init_static_tables();
    start.elapsed().as_millis() as u64
}

pub fn validate_facelet(facelet: &str) -> Result<Cubie, SolverError> {
    if facelet.len() != 54 {
        return Err(SolverError::InvalidLength);
    }
    // Verify 6 distinct center stickers explicitly before cubie conversion
    let bytes = facelet.as_bytes();
    let centers = [
        bytes[4], bytes[13], bytes[22], bytes[31], bytes[40], bytes[49],
    ];
    for i in 0..6 {
        for j in (i + 1)..6 {
            if centers[i] == centers[j] {
                return Err(SolverError::InvalidCentersOrCounts);
            }
        }
    }
    parse_and_verify_cubie(facelet).map_err(|rc| match rc {
        -1 => SolverError::InvalidCentersOrCounts,
        -2 => SolverError::InvalidEdgeInventory,
        -3 => SolverError::InvalidEdgeOrientation,
        -4 => SolverError::InvalidCornerInventory,
        -5 => SolverError::InvalidCornerOrientation,
        -6 => SolverError::InvalidParity,
        _ => SolverError::InvalidCentersOrCounts,
    })
}

/// Normalize whitespace and tokenize HTM moves.
pub fn parse_move_tokens(raw: &str) -> Vec<String> {
    raw.split_whitespace()
        .filter(|tok| !tok.is_empty() && *tok != ".")
        .map(|s| s.to_string())
        .collect()
}

/// Replay moves on a facelet string using min2phase's exact Cubie group algebra.
pub fn apply_moves_checked(facelet: &str, moves: &str) -> Option<String> {
    let facelet_owned = facelet.to_string();
    let moves_owned = moves.to_string();
    min2phase_core::apply_moves(&facelet_owned, &moves_owned)
}

/// Verify that applying `moves` to `facelet` produces the canonical solved cube.
pub fn verify_solution_replay(facelet: &str, moves: &str) -> bool {
    // Normalize input facelet colors to canonical U,R,F,D,L,B based on centers
    if facelet.len() != 54 {
        return false;
    }
    let Some(result) = apply_moves_checked(facelet, moves) else {
        return false;
    };
    result == SOLVED_FACELET
}

/// Compute exact inverse of a move sequence.
pub fn invert_moves(moves: &[String]) -> Vec<String> {
    moves
        .iter()
        .rev()
        .map(|m| {
            let trimmed = m.trim();
            if trimmed.ends_with('\'') {
                trimmed[..trimmed.len() - 1].to_string()
            } else if trimmed.ends_with('2') {
                trimmed.to_string()
            } else {
                format!("{}'", trimmed)
            }
        })
        .collect()
}

impl CubeSolver for Min2PhaseSolver {
    fn puzzle(&self) -> PuzzleDefinition {
        PUZZLE_3X3X3
    }

    fn backend(&self) -> SolverBackend {
        SolverBackend::Min2PhaseTwoPhase
    }

    fn init(&self) {
        min2phase_core::init_static_tables();
    }

    fn solve_with_progress(
        &self,
        request: &SolveRequest,
        cancel: Arc<AtomicBool>,
        on_progress: Option<Arc<dyn Fn(usize, u64, u64) + Send + Sync>>,
    ) -> Result<SolveResponse, SolverError> {
        let started = Instant::now();
        min2phase_core::init_static_tables();
        let cc = validate_facelet(&request.facelet)?;

        if cancel.load(Ordering::Relaxed) {
            return Err(SolverError::Cancelled);
        }

        // Trivial solved cube: mathematically proven optimal at 0 moves.
        if is_cubie_solved(&cc) {
            return Ok(SolveResponse {
                moves: Vec::new(),
                raw_moves: String::new(),
                move_count: 0,
                optimality: OptimalityStatus::ProvenOptimal,
                elapsed_ms: started.elapsed().as_millis() as u64,
                total_probes: 0,
                verified_replay: true,
                cancelled: false,
                backend: SolverBackend::Min2PhaseTwoPhase,
            });
        }

        match request.mode {
            SolveMode::FastPractical => self.solve_fast_practical(
                &request.facelet,
                &cc,
                request.budget_ms,
                started,
                cancel,
                on_progress,
            ),
            SolveMode::FewestMoves => self.solve_fewest_moves(
                &request.facelet,
                &cc,
                request.budget_ms,
                request.max_threads,
                started,
                cancel,
                on_progress,
            ),
        }
    }
}

impl Min2PhaseSolver {
    fn solve_fast_practical(
        &self,
        facelet: &str,
        cc: &Cubie,
        budget_ms: u64,
        started: Instant,
        cancel: Arc<AtomicBool>,
        on_progress: Option<Arc<dyn Fn(usize, u64, u64) + Send + Sync>>,
    ) -> Result<SolveResponse, SolverError> {
        let budget = if budget_ms == 0 { 250 } else { budget_ms };
        let soft_deadline = Some(started + Duration::from_millis(budget));
        let hard_deadline = Some(started + Duration::from_millis(std::cmp::max(budget * 6, 3000)));
        let shared_best = AtomicU8::new(u8::MAX);
        let mut ctx = IdaContext::new();
        let out = ctx.solve_cubie_controlled(
            &global_sctx,
            &global_stbl,
            cc,
            21,
            120,
            &[0, 1, 2, 3, 4, 5],
            soft_deadline,
            hard_deadline,
            &cancel,
            &shared_best,
            |len, _moves, probes| {
                if let Some(ref cb) = on_progress {
                    cb(len as usize, probes, started.elapsed().as_millis() as u64);
                }
            },
        );

        if out.cancelled && out.moves.is_none() {
            return Err(SolverError::Cancelled);
        }

        let raw = out.moves.ok_or(SolverError::NoSolutionFound)?;
        let tokens = parse_move_tokens(&raw);
        let clean = tokens.join(" ");
        if !verify_solution_replay(facelet, &clean) {
            return Err(SolverError::ReplayVerificationFailed(clean));
        }

        let optimality = if tokens.len() <= 1 {
            OptimalityStatus::ProvenOptimal
        } else {
            OptimalityStatus::FastPractical
        };

        Ok(SolveResponse {
            move_count: tokens.len(),
            moves: tokens,
            raw_moves: clean,
            optimality,
            elapsed_ms: started.elapsed().as_millis() as u64,
            total_probes: out.probes,
            verified_replay: true,
            cancelled: out.cancelled,
            backend: SolverBackend::Min2PhaseTwoPhase,
        })
    }

    fn solve_fewest_moves(
        &self,
        facelet: &str,
        cc: &Cubie,
        budget_ms: u64,
        max_threads: usize,
        started: Instant,
        cancel: Arc<AtomicBool>,
        on_progress: Option<Arc<dyn Fn(usize, u64, u64) + Send + Sync>>,
    ) -> Result<SolveResponse, SolverError> {
        let budget = if budget_ms == 0 { 3500 } else { budget_ms };
        let soft_deadline = started + Duration::from_millis(budget);
        let hard_deadline = started + Duration::from_millis(std::cmp::max(budget + 1000, 5000));

        // Stage 1: Instant upper bound (<50ms typical) to guarantee valid fallback & clamp ceiling.
        let shared_best = Arc::new(AtomicU8::new(u8::MAX));
        let best_moves: Arc<Mutex<Option<(u8, String)>>> = Arc::new(Mutex::new(None));
        let mut total_probes: u64 = 0;

        {
            let mut stage1_ctx = IdaContext::new();
            let s1 = stage1_ctx.solve_cubie_controlled(
                &global_sctx,
                &global_stbl,
                cc,
                21,
                40,
                &[0, 1, 2, 3, 4, 5],
                Some(started + Duration::from_millis(200)),
                Some(hard_deadline),
                &cancel,
                &shared_best,
                |len, moves, probes| {
                    if let Some(ref cb) = on_progress {
                        cb(len as usize, probes, started.elapsed().as_millis() as u64);
                    }
                    let _ = moves;
                },
            );
            total_probes += s1.probes;
            if let Some(m) = s1.moves {
                let len = s1.move_count;
                shared_best.fetch_min(len, Ordering::AcqRel);
                if let Ok(mut guard) = best_moves.lock() {
                    *guard = Some((len, m));
                }
            } else if s1.cancelled {
                return Err(SolverError::Cancelled);
            }
        }

        // If Stage 1 already solved in <= 1 move, it is provably optimal.
        let current_len = shared_best.load(Ordering::Acquire);
        if current_len <= 1 || cancel.load(Ordering::Relaxed) || Instant::now() >= soft_deadline {
            return self.finalize_fewest_moves(
                facelet,
                &best_moves,
                total_probes,
                started,
                cancel.load(Ordering::Relaxed),
                current_len <= 1,
            );
        }

        // Stage 2: Multi-threaded iterative two-phase deepening across complementary URF orientations
        // and inverse cube (urf 0..3 forward, urf 3..6 inverse).
        // POCO X6 5G has 4x Cortex-A78 performance cores; thermal governance may cap max_threads to 2.
        let thread_count = max_threads.clamp(1, 4);
        let partitions: Vec<Vec<u8>> = match thread_count {
            1 => vec![vec![0, 1, 2, 3, 4, 5]],
            2 => vec![vec![0, 1, 2], vec![3, 4, 5]],
            3 => vec![vec![0, 3], vec![1, 4], vec![2, 5]],
            _ => vec![vec![0, 3], vec![1], vec![2], vec![4, 5]],
        };

        let cc_copy = *cc;
        let worker_probes = Arc::new(Mutex::new(0u64));
        let all_exhausted = Arc::new(AtomicBool::new(true));

        thread::scope(|scope| {
            for urf_slice in partitions {
                let cancel_ref = Arc::clone(&cancel);
                let shared_best_ref = Arc::clone(&shared_best);
                let best_moves_ref = Arc::clone(&best_moves);
                let on_progress_ref = on_progress.clone();
                let probes_ref = Arc::clone(&worker_probes);
                let exhausted_ref = Arc::clone(&all_exhausted);

                scope.spawn(move || {
                    let mut ctx = IdaContext::new();
                    let cur_cap = shared_best_ref.load(Ordering::Acquire).saturating_sub(1);
                    if cur_cap == 0 {
                        return;
                    }
                    let out = ctx.solve_cubie_controlled(
                        &global_sctx,
                        &global_stbl,
                        &cc_copy,
                        std::cmp::min(cur_cap, 20) as i8,
                        u64::MAX,
                        &urf_slice,
                        Some(soft_deadline),
                        Some(hard_deadline),
                        &cancel_ref,
                        &shared_best_ref,
                        |len, sol, probes| {
                            if let Ok(mut guard) = best_moves_ref.lock() {
                                let should_replace = match *guard {
                                    Some((prev_len, _)) => len < prev_len,
                                    None => true,
                                };
                                if should_replace {
                                    *guard = Some((len, sol.to_string()));
                                }
                            }
                            if let Some(ref cb) = on_progress_ref {
                                cb(len as usize, probes, started.elapsed().as_millis() as u64);
                            }
                        },
                    );
                    if let Some(sol) = out.moves {
                        if let Ok(mut guard) = best_moves_ref.lock() {
                            let should_replace = match *guard {
                                Some((prev_len, _)) => out.move_count < prev_len,
                                None => true,
                            };
                            if should_replace {
                                *guard = Some((out.move_count, sol));
                            }
                        }
                    }
                    if out.timed_out || out.cancelled {
                        exhausted_ref.store(false, Ordering::Release);
                    }
                    if let Ok(mut p) = probes_ref.lock() {
                        *p = p.saturating_add(out.probes);
                    }
                });
            }
        });

        if let Ok(p) = worker_probes.lock() {
            total_probes = total_probes.saturating_add(*p);
        }

        // Strict honesty mandate: min2phase's MAX_DEPTH2=13 cap and two-phase pruning mean
        // general searches do NOT mathematically prove global optimality even if timed out;
        // only trivial <= 1 move states are marked ProvenOptimal in v1.0 (H48 IDA* in v1.5+
        // will provide general mathematical optimality proofs).
        let _ = all_exhausted;
        self.finalize_fewest_moves(
            facelet,
            &best_moves,
            total_probes,
            started,
            cancel.load(Ordering::Relaxed),
            false,
        )
    }

    fn finalize_fewest_moves(
        &self,
        facelet: &str,
        best_moves: &Mutex<Option<(u8, String)>>,
        total_probes: u64,
        started: Instant,
        cancelled: bool,
        proven: bool,
    ) -> Result<SolveResponse, SolverError> {
        let maybe_sol = best_moves.lock().ok().and_then(|g| g.clone());
        let Some((_len, raw)) = maybe_sol else {
            return if cancelled {
                Err(SolverError::Cancelled)
            } else {
                Err(SolverError::NoSolutionFound)
            };
        };

        let tokens = parse_move_tokens(&raw);
        let clean = tokens.join(" ");
        if !verify_solution_replay(facelet, &clean) {
            return Err(SolverError::ReplayVerificationFailed(clean));
        }

        let optimality = if proven || tokens.len() <= 1 {
            OptimalityStatus::ProvenOptimal
        } else {
            OptimalityStatus::ShortestFoundNearOptimal
        };

        Ok(SolveResponse {
            move_count: tokens.len(),
            moves: tokens,
            raw_moves: clean,
            optimality,
            elapsed_ms: started.elapsed().as_millis() as u64,
            total_probes,
            verified_replay: true,
            cancelled,
            backend: SolverBackend::Min2PhaseTwoPhase,
        })
    }
}
