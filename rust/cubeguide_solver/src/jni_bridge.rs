#![cfg(target_os = "android")]

use crate::solver_engine::{
    apply_moves_checked, init_tables, validate_facelet, CubeSolver, Min2PhaseSolver, MoveMetric,
    SolveMode, SolveRequest,
};
use jni::objects::{GlobalRef, JClass, JObject, JString, JValue};
use jni::sys::{jboolean, jint, jlong, jstring};
use jni::JNIEnv;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

lazy_static::lazy_static! {
    static ref ACTIVE_TOKENS: Mutex<HashMap<u64, Arc<AtomicBool>>> = Mutex::new(HashMap::new());
    static ref NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);
}

fn register_cancel_token(request_id: u64) -> Arc<AtomicBool> {
    let token = Arc::new(AtomicBool::new(false));
    if let Ok(mut map) = ACTIVE_TOKENS.lock() {
        map.insert(request_id, Arc::clone(&token));
    }
    token
}

fn unregister_cancel_token(request_id: u64) {
    if let Ok(mut map) = ACTIVE_TOKENS.lock() {
        map.remove(&request_id);
    }
}

fn to_jstring(env: &mut JNIEnv, s: &str) -> jstring {
    env.new_string(s)
        .map(|js| js.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_com_cubeguide_app_solver_NativeSolverBridge_nativeInitTables(
    _env: JNIEnv,
    _class: JClass,
) -> jlong {
    init_tables() as jlong
}

#[no_mangle]
pub extern "system" fn Java_com_cubeguide_app_solver_NativeSolverBridge_nativeNextRequestId(
    _env: JNIEnv,
    _class: JClass,
) -> jlong {
    NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed) as jlong
}

#[no_mangle]
pub extern "system" fn Java_com_cubeguide_app_solver_NativeSolverBridge_nativeCancelSolve(
    _env: JNIEnv,
    _class: JClass,
    request_id: jlong,
) {
    if let Ok(map) = ACTIVE_TOKENS.lock() {
        if request_id <= 0 {
            for token in map.values() {
                token.store(true, Ordering::Release);
            }
        } else if let Some(token) = map.get(&(request_id as u64)) {
            token.store(true, Ordering::Release);
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_cubeguide_app_solver_NativeSolverBridge_nativeValidateCube(
    mut env: JNIEnv,
    _class: JClass,
    facelet: JString,
) -> jint {
    let Ok(s) = env.get_string(&facelet) else {
        return -1;
    };
    let s_str: String = s.into();
    match validate_facelet(&s_str) {
        Ok(_) => 0,
        Err(e) => e.code(),
    }
}

#[no_mangle]
pub extern "system" fn Java_com_cubeguide_app_solver_NativeSolverBridge_nativeApplyMoves(
    mut env: JNIEnv,
    _class: JClass,
    facelet: JString,
    moves: JString,
) -> jstring {
    let Ok(f) = env.get_string(&facelet) else {
        return std::ptr::null_mut();
    };
    let Ok(m) = env.get_string(&moves) else {
        return std::ptr::null_mut();
    };
    let f_str: String = f.into();
    let m_str: String = m.into();
    match apply_moves_checked(&f_str, &m_str) {
        Some(res) => to_jstring(&mut env, &res),
        None => std::ptr::null_mut(),
    }
}

/// Returns a pipe-delimited wire payload to avoid JSON parser dependency overhead:
/// OK|<optimality>|<elapsed_ms>|<probes>|<verified_replay>|<cancelled>|<moves>
/// ERR|<code>|<message>
#[no_mangle]
pub extern "system" fn Java_com_cubeguide_app_solver_NativeSolverBridge_nativeSolve(
    mut env: JNIEnv,
    _class: JClass,
    request_id: jlong,
    facelet: JString,
    mode_id: jint,
    budget_ms: jlong,
    max_threads: jint,
    progress_callback: JObject,
) -> jstring {
    let Ok(f_jstr) = env.get_string(&facelet) else {
        return to_jstring(&mut env, "ERR|-1|Failed to read facelet JNI string");
    };
    let f_str: String = f_jstr.into();
    let req_id = if request_id > 0 {
        request_id as u64
    } else {
        NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed)
    };
    let cancel_token = register_cancel_token(req_id);

    let mode = if mode_id == 1 {
        SolveMode::FewestMoves
    } else {
        SolveMode::FastPractical
    };

    let progress_fn: Option<Arc<dyn Fn(usize, u64, u64) + Send + Sync>> =
        if !progress_callback.is_null() {
            match (env.get_java_vm(), env.new_global_ref(&progress_callback)) {
                (Ok(vm), Ok(cb_ref)) => {
                    let cb_arc: Arc<GlobalRef> = Arc::new(cb_ref);
                    Some(Arc::new(
                        move |best_len: usize, probes: u64, elapsed_ms: u64| {
                            if let Ok(mut thread_env) = vm.attach_current_thread() {
                                let _ = thread_env.call_method(
                                    cb_arc.as_obj(),
                                    "onBestLengthFound",
                                    "(IJJ)V",
                                    &[
                                        JValue::Int(best_len as jint),
                                        JValue::Long(probes as jlong),
                                        JValue::Long(elapsed_ms as jlong),
                                    ],
                                );
                            }
                        },
                    ))
                }
                _ => None,
            }
        } else {
            None
        };

    let solver = Min2PhaseSolver::new();
    let request = SolveRequest {
        facelet: f_str,
        mode,
        metric: MoveMetric::Htm,
        budget_ms: budget_ms.max(50) as u64,
        max_threads: max_threads.clamp(1, 4) as usize,
    };

    let result = solver.solve_with_progress(&request, cancel_token, progress_fn);
    unregister_cancel_token(req_id);

    match result {
        Ok(res) => {
            let payload = format!(
                "OK|{}|{}|{}|{}|{}|{}",
                res.optimality.as_str(),
                res.elapsed_ms,
                res.total_probes,
                if res.verified_replay { 1 } else { 0 },
                if res.cancelled { 1 } else { 0 },
                res.raw_moves
            );
            to_jstring(&mut env, &payload)
        }
        Err(err) => {
            let payload = format!("ERR|{}|{}", err.code(), err.message());
            to_jstring(&mut env, &payload)
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_cubeguide_app_solver_NativeSolverBridge_nativeIsLoaded(
    _env: JNIEnv,
    _class: JClass,
) -> jboolean {
    1
}
