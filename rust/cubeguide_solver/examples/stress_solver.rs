use cubeguide_solver::{
    apply_moves_checked, init_tables, invert_moves, parse_move_tokens, validate_facelet,
    CubeSolver, Min2PhaseSolver, MoveMetric, OptimalityStatus, SolveMode, SolveRequest,
    SOLVED_FACELET,
};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let input_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("../../sim_qa/dataset/cube_states.tsv");
    let out_json = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("../../sim_qa/results/solver_stress_results.json");
    let out_solutions = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("../../sim_qa/results/solver_solutions.tsv");

    if let Some(parent) = Path::new(out_json).parent() {
        fs::create_dir_all(parent).expect("create results dir");
    }

    let init_ms = init_tables();
    let solver = Min2PhaseSolver::new();

    let file = File::open(input_path).expect("open cube_states.tsv");
    let reader = BufReader::new(file);

    let mut sol_writer = File::create(out_solutions).expect("create solver_solutions.tsv");

    let mut valid_total = 0usize;
    let mut valid_solved = 0usize;
    let mut valid_replay_ok = 0usize;
    let mut valid_inverse_ok = 0usize;
    let mut valid_failed: Vec<(String, String, String)> = Vec::new();

    let mut invalid_total = 0usize;
    let mut invalid_rejected = 0usize;
    let mut invalid_false_accepts: Vec<(String, String)> = Vec::new();
    let mut invalid_error_codes: BTreeMap<String, usize> = BTreeMap::new();

    let mut latencies_ms: Vec<f64> = Vec::new();
    let mut lengths: Vec<usize> = Vec::new();
    let mut length_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cat_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    // Also benchmark FewestMoves mode on first 30 deep scrambles
    let mut fm_latencies_ms: Vec<f64> = Vec::new();
    let mut fm_lengths: Vec<usize> = Vec::new();
    let mut fm_fast_lengths: Vec<usize> = Vec::new();
    let mut fm_improved = 0usize;

    let cancel = Arc::new(AtomicBool::new(false));

    for line_res in reader.lines() {
        let line = line_res.expect("read line");
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let id = cols[0];
        let is_valid = cols[1] == "1";
        let category = cols[2];
        let facelet = cols[3];

        if is_valid {
            valid_total += 1;
            let entry = cat_counts.entry(category.to_string()).or_insert((0, 0));
            entry.0 += 1;

            let t0 = Instant::now();
            let req = SolveRequest {
                facelet: facelet.to_string(),
                mode: SolveMode::FastPractical,
                metric: MoveMetric::Htm,
                budget_ms: 250,
                max_threads: 1,
            };
            match solver.solve_with_progress(&req, cancel.clone(), None) {
                Ok(resp) => {
                    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    latencies_ms.push(dt_ms);
                    lengths.push(resp.move_count);
                    *length_hist.entry(resp.move_count).or_insert(0) += 1;

                    let tokens = parse_move_tokens(&resp.raw_moves);
                    let replayed = apply_moves_checked(facelet, &resp.raw_moves);
                    let replay_ok =
                        replayed.as_deref() == Some(SOLVED_FACELET) && resp.verified_replay;

                    let inv_tokens = invert_moves(&tokens);
                    let inv_str = inv_tokens.join(" ");
                    let inv_replayed = apply_moves_checked(SOLVED_FACELET, &inv_str);
                    let inverse_ok = inv_replayed.as_deref() == Some(facelet);

                    if replay_ok && inverse_ok {
                        valid_solved += 1;
                        valid_replay_ok += 1;
                        valid_inverse_ok += 1;
                        entry.1 += 1;
                    } else {
                        valid_failed.push((
                            id.to_string(),
                            category.to_string(),
                            format!(
                                "replay_ok={} inverse_ok={} raw_moves={}",
                                replay_ok, inverse_ok, resp.raw_moves
                            ),
                        ));
                    }

                    writeln!(
                        sol_writer,
                        "{}\t{}\t{}\t{}\t{:.3}\t{}",
                        id,
                        facelet,
                        resp.move_count,
                        resp.optimality.as_str(),
                        dt_ms,
                        resp.raw_moves
                    )
                    .expect("write solution row");

                    if category == "deep_16_28" && fm_latencies_ms.len() < 30 {
                        let t_fm = Instant::now();
                        let fm_req = SolveRequest {
                            facelet: facelet.to_string(),
                            mode: SolveMode::FewestMoves,
                            metric: MoveMetric::Htm,
                            budget_ms: 400,
                            max_threads: 2,
                        };
                        if let Ok(fm_resp) =
                            solver.solve_with_progress(&fm_req, cancel.clone(), None)
                        {
                            let fm_dt = t_fm.elapsed().as_secs_f64() * 1000.0;
                            let fm_ok = apply_moves_checked(facelet, &fm_resp.raw_moves).as_deref()
                                == Some(SOLVED_FACELET);
                            assert!(fm_ok, "FewestMoves replay failed on {}", id);
                            assert_ne!(
                                fm_resp.optimality,
                                OptimalityStatus::ProvenOptimal,
                                "Deep scramble must not falsely claim ProvenOptimal"
                            );
                            fm_latencies_ms.push(fm_dt);
                            fm_lengths.push(fm_resp.move_count);
                            fm_fast_lengths.push(resp.move_count);
                            if fm_resp.move_count < resp.move_count {
                                fm_improved += 1;
                            }
                        }
                    }
                }
                Err(err) => {
                    valid_failed.push((
                        id.to_string(),
                        category.to_string(),
                        format!("solver_error={:?} ({})", err, err.message()),
                    ));
                }
            }
        } else {
            invalid_total += 1;
            let val_res = validate_facelet(facelet);
            let req = SolveRequest {
                facelet: facelet.to_string(),
                mode: SolveMode::FastPractical,
                metric: MoveMetric::Htm,
                budget_ms: 250,
                max_threads: 1,
            };
            let solve_res = solver.solve_with_progress(&req, cancel.clone(), None);
            if val_res.is_err() && solve_res.is_err() {
                invalid_rejected += 1;
                let code_key = format!("{:?}", solve_res.unwrap_err());
                *invalid_error_codes.entry(code_key).or_insert(0) += 1;
            } else {
                invalid_false_accepts.push((id.to_string(), category.to_string()));
            }
        }
    }

    latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    lengths.sort_unstable();
    fm_latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let avg_ms = if latencies_ms.is_empty() {
        0.0
    } else {
        latencies_ms.iter().sum::<f64>() / latencies_ms.len() as f64
    };
    let p50_ms = percentile(&latencies_ms, 0.50);
    let p95_ms = percentile(&latencies_ms, 0.95);
    let p99_ms = percentile(&latencies_ms, 0.99);
    let max_ms = latencies_ms.last().copied().unwrap_or(0.0);

    let avg_len = if lengths.is_empty() {
        0.0
    } else {
        lengths.iter().sum::<usize>() as f64 / lengths.len() as f64
    };
    let min_len = lengths.first().copied().unwrap_or(0);
    let max_len = lengths.last().copied().unwrap_or(0);
    let p95_len = if lengths.is_empty() {
        0
    } else {
        lengths[((lengths.len() - 1) as f64 * 0.95).round() as usize]
    };

    let fm_avg_ms = if fm_latencies_ms.is_empty() {
        0.0
    } else {
        fm_latencies_ms.iter().sum::<f64>() / fm_latencies_ms.len() as f64
    };
    let fm_avg_len = if fm_lengths.is_empty() {
        0.0
    } else {
        fm_lengths.iter().sum::<usize>() as f64 / fm_lengths.len() as f64
    };
    let fm_fast_avg_len = if fm_fast_lengths.is_empty() {
        0.0
    } else {
        fm_fast_lengths.iter().sum::<usize>() as f64 / fm_fast_lengths.len() as f64
    };

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"table_init_ms\": {},\n", init_ms));
    json.push_str(&format!("  \"valid_total\": {},\n", valid_total));
    json.push_str(&format!("  \"valid_solved\": {},\n", valid_solved));
    json.push_str(&format!("  \"valid_replay_ok\": {},\n", valid_replay_ok));
    json.push_str(&format!("  \"valid_inverse_ok\": {},\n", valid_inverse_ok));
    json.push_str(&format!(
        "  \"solve_success_rate\": {:.6},\n",
        if valid_total > 0 {
            valid_solved as f64 / valid_total as f64
        } else {
            0.0
        }
    ));
    json.push_str(&format!("  \"invalid_total\": {},\n", invalid_total));
    json.push_str(&format!("  \"invalid_rejected\": {},\n", invalid_rejected));
    json.push_str(&format!(
        "  \"invalid_rejection_rate\": {:.6},\n",
        if invalid_total > 0 {
            invalid_rejected as f64 / invalid_total as f64
        } else {
            0.0
        }
    ));
    json.push_str(&format!("  \"fast_avg_ms\": {:.3},\n", avg_ms));
    json.push_str(&format!("  \"fast_p50_ms\": {:.3},\n", p50_ms));
    json.push_str(&format!("  \"fast_p95_ms\": {:.3},\n", p95_ms));
    json.push_str(&format!("  \"fast_p99_ms\": {:.3},\n", p99_ms));
    json.push_str(&format!("  \"fast_max_ms\": {:.3},\n", max_ms));
    json.push_str(&format!("  \"solution_len_min\": {},\n", min_len));
    json.push_str(&format!("  \"solution_len_avg\": {:.3},\n", avg_len));
    json.push_str(&format!("  \"solution_len_p95\": {},\n", p95_len));
    json.push_str(&format!("  \"solution_len_max\": {},\n", max_len));
    json.push_str("  \"solution_length_histogram\": {");
    for (idx, (k, v)) in length_hist.iter().enumerate() {
        if idx > 0 {
            json.push_str(", ");
        }
        json.push_str(&format!("\"{}\": {}", k, v));
    }
    json.push_str("},\n");
    json.push_str("  \"category_breakdown\": {\n");
    for (idx, (k, (tot, pass))) in cat_counts.iter().enumerate() {
        let comma = if idx + 1 < cat_counts.len() { "," } else { "" };
        json.push_str(&format!(
            "    \"{}\": {{\"total\": {}, \"passed\": {}}}{}\n",
            json_escape(k),
            tot,
            pass,
            comma
        ));
    }
    json.push_str("  },\n");
    json.push_str("  \"invalid_error_codes\": {\n");
    for (idx, (k, v)) in invalid_error_codes.iter().enumerate() {
        let comma = if idx + 1 < invalid_error_codes.len() {
            ","
        } else {
            ""
        };
        json.push_str(&format!("    \"{}\": {}{}\n", json_escape(k), v, comma));
    }
    json.push_str("  },\n");
    json.push_str(&format!(
        "  \"fewest_moves_sample\": {{\"count\": {}, \"avg_ms\": {:.3}, \"p95_ms\": {:.3}, \"fast_avg_len\": {:.3}, \"fewest_avg_len\": {:.3}, \"improved_count\": {}}},\n",
        fm_latencies_ms.len(),
        fm_avg_ms,
        percentile(&fm_latencies_ms, 0.95),
        fm_fast_avg_len,
        fm_avg_len,
        fm_improved
    ));
    json.push_str(&format!(
        "  \"failed_valid_count\": {},\n",
        valid_failed.len()
    ));
    json.push_str(&format!(
        "  \"false_accept_invalid_count\": {}\n",
        invalid_false_accepts.len()
    ));
    json.push_str("}\n");

    fs::write(out_json, &json).expect("write solver_stress_results.json");
    println!("{}", json);

    assert!(
        valid_failed.is_empty(),
        "Valid cube solve failures: {:?}",
        &valid_failed[..valid_failed.len().min(5)]
    );
    assert!(
        invalid_false_accepts.is_empty(),
        "Invalid cube false accepts: {:?}",
        &invalid_false_accepts[..invalid_false_accepts.len().min(5)]
    );
}
