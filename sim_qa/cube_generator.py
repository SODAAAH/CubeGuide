#!/usr/bin/env python3
"""
CubeGuide Phase 1 — Mathematically Valid 3x3x3 Rubik's Cube State Generator
============================================================================

Generates deterministic, mathematically legal 3x3x3 Rubik's Cube states using
the EXACT Singmaster / Kociemba / min2phase facelet indexing and clockwise turn
tables from CubeGuide's Kotlin `CubeState.kt` and Rust `min2phase_core.rs`:

  U:  0..8   (WHITE)
  R:  9..17  (RED)
  F: 18..26  (GREEN)
  D: 27..35  (YELLOW)
  L: 36..44  (ORANGE)
  B: 45..53  (BLUE)

Never assigns stickers randomly. Every valid state is derived from `SOLVED`
by legal face moves (and optional rigid SO(3) whole-cube orientations or valid
6-color center relabelings), then independently verified for all group-theoretic
legality invariants:
  - 9 stickers per color, 6 distinct centers
  - 12 valid distinct edges, 8 valid distinct corners
  - Edge orientation sum == 0 (mod 2)
  - Corner orientation sum == 0 (mod 3)
  - Edge permutation parity == Corner permutation parity
  - Canonical 54-char Kociemba facelet serialization

Also generates 200 structured mathematically INVALID states covering every
rejection class (bad length, duplicate center, bad color counts, duplicate/missing
edge, flipped edge, duplicate/missing corner, twisted corner, odd swap parity).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

FACES = ("U", "R", "F", "D", "L", "B")
FACE_OFFSET = {"U": 0, "R": 9, "F": 18, "D": 27, "L": 36, "B": 45}
OPPOSITE = {"U": "D", "D": "U", "R": "L", "L": "R", "F": "B", "B": "F"}
STD_FACE_TO_COLOR = {"U": "W", "R": "R", "F": "G", "D": "Y", "L": "O", "B": "B"}
COLOR_CODE_TO_NAME = {
    "W": "white",
    "R": "red",
    "G": "green",
    "Y": "yellow",
    "O": "orange",
    "B": "blue",
}
SOLVED_FACELET = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB"

ALL_18_MOVES = [
    f"{f}{suf}" for f in FACES for suf in ("", "'", "2")
]

# Kociemba corner & edge facelet coordinates (matching CubeValidator.kt & min2phase_core.rs)
CORNER_FACELETS = (
    (8, 9, 20),    # URF
    (6, 18, 38),   # UFL
    (0, 36, 47),   # ULB
    (2, 45, 11),   # UBR
    (29, 26, 15),  # DFR
    (27, 44, 24),  # DLF
    (33, 53, 42),  # DBL
    (35, 17, 51),  # DRB
)
CORNER_COLORS = (
    ("U", "R", "F"),
    ("U", "F", "L"),
    ("U", "L", "B"),
    ("U", "B", "R"),
    ("D", "F", "R"),
    ("D", "L", "F"),
    ("D", "B", "L"),
    ("D", "R", "B"),
)

EDGE_FACELETS = (
    (5, 10),   # UR
    (7, 19),   # UF
    (3, 37),   # UL
    (1, 46),   # UB
    (32, 16),  # DR
    (28, 25),  # DF
    (30, 43),  # DL
    (34, 52),  # DB
    (23, 12),  # FR
    (21, 41),  # FL
    (50, 39),  # BL
    (48, 14),  # BR
)
EDGE_COLORS = (
    ("U", "R"),
    ("U", "F"),
    ("U", "L"),
    ("U", "B"),
    ("D", "R"),
    ("D", "F"),
    ("D", "L"),
    ("D", "B"),
    ("F", "R"),
    ("F", "L"),
    ("B", "L"),
    ("B", "R"),
)


def _rotate_face_cw(s: List[str], d: List[str], base: int) -> None:
    d[base + 0] = s[base + 6]
    d[base + 1] = s[base + 3]
    d[base + 2] = s[base + 0]
    d[base + 3] = s[base + 7]
    d[base + 4] = s[base + 4]
    d[base + 5] = s[base + 1]
    d[base + 6] = s[base + 8]
    d[base + 7] = s[base + 5]
    d[base + 8] = s[base + 2]


def _cycle4(
    s: List[str],
    d: List[str],
    a0: int, a1: int, a2: int,
    b0: int, b1: int, b2: int,
    c0: int, c1: int, c2: int,
    d0: int, d1: int, d2: int,
) -> None:
    d[b0], d[b1], d[b2] = s[a0], s[a1], s[a2]
    d[c0], d[c1], d[c2] = s[b0], s[b1], s[b2]
    d[d0], d[d1], d[d2] = s[c0], s[c1], s[c2]
    d[a0], d[a1], d[a2] = s[d0], s[d1], s[d2]


def apply_quarter_turn_cw(state: List[str], face: str) -> List[str]:
    d = list(state)
    _rotate_face_cw(state, d, FACE_OFFSET[face])
    if face == "U":
        _cycle4(state, d, 18, 19, 20, 36, 37, 38, 45, 46, 47, 9, 10, 11)
    elif face == "D":
        _cycle4(state, d, 24, 25, 26, 15, 16, 17, 51, 52, 53, 42, 43, 44)
    elif face == "F":
        _cycle4(state, d, 6, 7, 8, 9, 12, 15, 29, 28, 27, 44, 41, 38)
    elif face == "B":
        _cycle4(state, d, 2, 1, 0, 36, 39, 42, 33, 34, 35, 17, 14, 11)
    elif face == "R":
        _cycle4(state, d, 20, 23, 26, 2, 5, 8, 51, 48, 45, 29, 32, 35)
    elif face == "L":
        _cycle4(state, d, 0, 3, 6, 18, 21, 24, 27, 30, 33, 53, 50, 47)
    else:
        raise ValueError(f"Unknown face: {face}")
    return d


def parse_move(token: str) -> Tuple[str, int]:
    token = token.strip()
    face = token[0]
    if len(token) == 1:
        return face, 1
    if token[1] == "2":
        return face, 2
    if token[1] == "'":
        return face, 3
    raise ValueError(f"Invalid move token: {token}")


def invert_move(token: str) -> str:
    face, q = parse_move(token)
    inv_q = (4 - q) % 4
    if inv_q == 1:
        return face
    if inv_q == 2:
        return f"{face}2"
    return f"{face}'"


def invert_sequence(moves: List[str]) -> List[str]:
    return [invert_move(m) for m in reversed(moves)]


def apply_moves(facelet: str, moves: List[str]) -> str:
    s = list(facelet)
    for tok in moves:
        if not tok:
            continue
        face, q = parse_move(tok)
        for _ in range(q):
            s = apply_quarter_turn_cw(s, face)
    return "".join(s)


def _rot_face_perm_cw(base: int) -> List[int]:
    return [
        base + 6, base + 3, base + 0,
        base + 7, base + 4, base + 1,
        base + 8, base + 5, base + 2,
    ]


def _rot_face_perm_ccw(base: int) -> List[int]:
    return [
        base + 2, base + 5, base + 8,
        base + 1, base + 4, base + 7,
        base + 0, base + 3, base + 6,
    ]


def _rot_face_perm_180(base: int) -> List[int]:
    return [base + 8 - i for i in range(9)]


def _id_face(base: int) -> List[int]:
    return [base + i for i in range(9)]


def _compose(a: List[int], b: List[int]) -> List[int]:
    return [b[a[i]] for i in range(54)]


def build_all_24_orientations() -> List[Dict]:
    """Exact 24 rigid whole-cube rotations matching CubeOrientation.kt."""
    # x (like R): F->U->B(180)->D->F, R CW, L CCW
    gen_x = (
        _id_face(18) + _rot_face_perm_cw(9) + _id_face(27)
        + _rot_face_perm_180(45) + _rot_face_perm_ccw(36) + _rot_face_perm_180(0)
    )
    # y (like U): F->L->B->R->F, U CW, D CCW
    gen_y = (
        _rot_face_perm_cw(0) + _id_face(45) + _id_face(9)
        + _rot_face_perm_ccw(27) + _id_face(18) + _id_face(36)
    )
    # z (like F): U->R(CW)->D(CW)->L(CW)->U(CW), F CW, B CCW
    gen_z = (
        _rot_face_perm_cw(36) + _rot_face_perm_cw(0) + _rot_face_perm_cw(18)
        + _rot_face_perm_cw(9) + _rot_face_perm_cw(27) + _rot_face_perm_ccw(45)
    )
    ident = list(range(54))
    seen = {tuple(ident)}
    queue = [ident]
    out = []
    while queue:
        p = queue.pop(0)
        # Front center in new view comes from p[22], Up center from p[4]
        front_src = FACES[p[22] // 9]
        up_src = FACES[p[4] // 9]
        out.append({"id": len(out), "front": front_src, "up": up_src, "perm": p})
        for g in (gen_x, gen_y, gen_z):
            nxt = _compose(g, p)
            key = tuple(nxt)
            if key not in seen:
                seen.add(key)
                queue.append(nxt)
    assert len(out) == 24, f"Expected 24 SO(3) orientations, got {len(out)}"
    return out


ALL_24_ORIENTATIONS = build_all_24_orientations()


def apply_orientation(facelet: str, orientation_id: int) -> str:
    perm = ALL_24_ORIENTATIONS[orientation_id]["perm"]
    return "".join(facelet[perm[i]] for i in range(54))


def canonicalize_to_centers(raw54: str) -> str | None:
    if len(raw54) != 54:
        return None
    centers = [raw54[4], raw54[13], raw54[22], raw54[31], raw54[40], raw54[49]]
    if len(set(centers)) != 6:
        return None
    cmap = {c: f for c, f in zip(centers, FACES)}
    out = []
    for ch in raw54:
        if ch not in cmap:
            return None
        out.append(cmap[ch])
    return "".join(out)


def _perm_parity(perm: List[int]) -> int:
    inversions = 0
    n = len(perm)
    for i in range(n):
        for j in range(i + 1, n):
            if perm[i] > perm[j]:
                inversions += 1
    return inversions % 2


def validate_cube_state(facelet_or_colors: str) -> Tuple[bool, str]:
    """
    Independent mathematical 3x3x3 group-theory verifier.
    Accepts either canonical U/R/F/D/L/B or any 6-symbol color coding (canonicalized via centers).
    """
    if len(facelet_or_colors) != 54:
        return False, "INVALID_LENGTH"
    counts = Counter(facelet_or_colors)
    if len(counts) != 6 or any(v != 9 for v in counts.values()):
        return False, "INVALID_COUNTS"
    canon = canonicalize_to_centers(facelet_or_colors)
    if canon is None:
        return False, "INVALID_CENTERS"

    # Corner inventory + orientation sum mod 3
    cp = [-1] * 8
    co_sum = 0
    seen_c = set()
    for i in range(8):
        f0, f1, f2 = CORNER_FACELETS[i]
        c_obs = (canon[f0], canon[f1], canon[f2])
        ori = -1
        for k in range(3):
            if c_obs[k] in ("U", "D"):
                ori = k
                break
        if ori < 0:
            return False, "INVALID_CORNER_INVENTORY"
        col1 = c_obs[(ori + 1) % 3]
        col2 = c_obs[(ori + 2) % 3]
        matched = -1
        for j in range(8):
            if c_obs[ori] == CORNER_COLORS[j][0] and col1 == CORNER_COLORS[j][1] and col2 == CORNER_COLORS[j][2]:
                matched = j
                break
        if matched < 0 or matched in seen_c:
            return False, "INVALID_CORNER_INVENTORY"
        seen_c.add(matched)
        cp[i] = matched
        co_sum += ori
    if co_sum % 3 != 0:
        return False, "INVALID_CORNER_ORIENTATION"

    # Edge inventory + orientation sum mod 2
    ep = [-1] * 12
    eo_sum = 0
    seen_e = set()
    for i in range(12):
        f0, f1 = EDGE_FACELETS[i]
        e0, e1 = canon[f0], canon[f1]
        matched = -1
        ori = -1
        for j in range(12):
            if e0 == EDGE_COLORS[j][0] and e1 == EDGE_COLORS[j][1]:
                matched, ori = j, 0
                break
            if e0 == EDGE_COLORS[j][1] and e1 == EDGE_COLORS[j][0]:
                matched, ori = j, 1
                break
        if matched < 0 or matched in seen_e:
            return False, "INVALID_EDGE_INVENTORY"
        seen_e.add(matched)
        ep[i] = matched
        eo_sum += ori
    if eo_sum % 2 != 0:
        return False, "INVALID_EDGE_ORIENTATION"

    if _perm_parity(cp) != _perm_parity(ep):
        return False, "INVALID_PARITY"

    return True, "VALID"


def random_scramble_moves(rng: random.Random, depth: int) -> List[str]:
    moves: List[str] = []
    last_face: str | None = None
    second_last: str | None = None
    while len(moves) < depth:
        f = rng.choice(FACES)
        if f == last_face:
            continue
        if second_last is not None and f == second_last and last_face == OPPOSITE[f]:
            continue
        suf = rng.choice(("", "'", "2"))
        moves.append(f"{f}{suf}")
        second_last = last_face
        last_face = f
    return moves


def facelet_to_color_string(facelet: str, face_to_color: Dict[str, str] | None = None) -> str:
    m = face_to_color or STD_FACE_TO_COLOR
    return "".join(m[ch] for ch in facelet)


def generate_dataset(num_valid: int = 1200, num_invalid: int = 200, base_seed: int = 20260000) -> Tuple[List[Dict], List[Dict], Dict]:
    valid_records: List[Dict] = []

    # 1. Solved state (1)
    valid_records.append(_make_valid_record(0, base_seed, "solved", [], 0, STD_FACE_TO_COLOR, "test"))

    # 2. All 18 single-move scrambles (18)
    for idx, mv in enumerate(ALL_18_MOVES):
        rec_id = len(valid_records)
        valid_records.append(_make_valid_record(rec_id, base_seed + rec_id, "one_move", [mv], 0, STD_FACE_TO_COLOR, "test"))

    # 3. Repeated moves & inverse identity tests (24)
    rng_inv = random.Random(base_seed + 9001)
    for i in range(12):
        rec_id = len(valid_records)
        seq = random_scramble_moves(rng_inv, rng_inv.randint(3, 12))
        full = seq + invert_sequence(seq)
        st = apply_moves(SOLVED_FACELET, full)
        assert st == SOLVED_FACELET, f"Inverse identity failed for {seq}"
        # Store scramble with redundant cancellation (still legal, tests parser & solver!)
        extra = random_scramble_moves(rng_inv, rng_inv.randint(2, 6))
        valid_records.append(_make_valid_record(rec_id, base_seed + rec_id, "inverse_and_repeat", seq + invert_sequence(seq) + extra, 0, STD_FACE_TO_COLOR, "test"))
    for i in range(12):
        rec_id = len(valid_records)
        f = FACES[i % 6]
        seq = [f, f, f, f]  # X^4 == I
        assert apply_moves(SOLVED_FACELET, seq) == SOLVED_FACELET
        extra = random_scramble_moves(rng_inv, rng_inv.randint(4, 10))
        valid_records.append(_make_valid_record(rec_id, base_seed + rec_id, "repeated_order4", seq + extra, 0, STD_FACE_TO_COLOR, "test"))

    # 4. Famous benchmark states (superflip, checkerboard, cube-in-a-cube, 6-spot)
    famous = [
        ("superflip", "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2".split()),
        ("checkerboard", "F2 B2 U2 D2 L2 R2".split()),
        ("cube_in_cube", "F L F U' R U F2 L2 U' L' B D' B' L2 U".split()),
        ("anaconda", "L U B' U' R L' B R' F B' D R D' F'".split()),
        ("near_solved_rlb2", "R L B2".split()),
        ("near_solved_l2d2", "L2 D2".split()),
        ("near_solved_d2r2", "D2 R2".split()),
    ]
    for name, seq in famous:
        rec_id = len(valid_records)
        valid_records.append(_make_valid_record(rec_id, base_seed + rec_id, f"benchmark_{name}", seq, 0, STD_FACE_TO_COLOR, "test"))

    # 5. All 24 whole-cube orientations applied to scrambled cubes (24)
    rng_ori = random.Random(base_seed + 9100)
    for ori_id in range(24):
        rec_id = len(valid_records)
        seq = random_scramble_moves(rng_ori, rng_ori.randint(8, 20))
        valid_records.append(_make_valid_record(rec_id, base_seed + rec_id, "whole_cube_orientation", seq, ori_id, STD_FACE_TO_COLOR, "test"))

    # 6. Nonstandard valid sticker-color schemes (Japanese & permuted 6-color center schemes, 36)
    japanese_scheme = {"U": "W", "R": "R", "F": "G", "D": "B", "L": "O", "B": "Y"}
    alt_schemes = [
        japanese_scheme,
        {"U": "Y", "R": "O", "F": "B", "D": "W", "L": "R", "B": "G"},
        {"U": "B", "R": "W", "F": "R", "D": "G", "L": "Y", "B": "O"},
    ]
    rng_sch = random.Random(base_seed + 9200)
    for i in range(36):
        rec_id = len(valid_records)
        seq = random_scramble_moves(rng_sch, rng_sch.randint(6, 22))
        scheme = alt_schemes[i % len(alt_schemes)]
        valid_records.append(_make_valid_record(rec_id, base_seed + rec_id, "nonstandard_scheme", seq, 0, scheme, "test"))

    # 7. Stratified random legal scrambles across depths up to num_valid
    # Partition disjointly: train (20%), val (20%), test (60% -> >= 700 test states!)
    remaining = num_valid - len(valid_records)
    depth_buckets = [
        ("short_2_6", (2, 6), 0.25),
        ("medium_7_15", (7, 15), 0.30),
        ("deep_16_28", (16, 28), 0.45),
    ]
    bucket_counts = [int(remaining * frac) for _, _, frac in depth_buckets]
    bucket_counts[-1] = remaining - sum(bucket_counts[:-1])

    for (cat_name, (d_min, d_max), _), count in zip(depth_buckets, bucket_counts):
        for j in range(count):
            rec_id = len(valid_records)
            seed = base_seed + rec_id
            rng = random.Random(seed)
            depth = rng.randint(d_min, d_max)
            seq = random_scramble_moves(rng, depth)
            # Disjoint split assignment strictly by rec_id modulo 5 (0=train, 1=val, 2/3/4=test)
            mod = j % 5
            split = "train" if mod == 0 else ("val" if mod == 1 else "test")
            ori_id = rng.randint(0, 23) if (j % 7 == 0) else 0
            valid_records.append(_make_valid_record(rec_id, seed, cat_name, seq, ori_id, STD_FACE_TO_COLOR, split))

    # Generate 200 structured mathematically INVALID states
    invalid_records: List[Dict] = []
    rng_bad = random.Random(base_seed + 50000)
    bad_kinds = [
        "flipped_edge",
        "twisted_corner",
        "odd_edge_swap_parity",
        "odd_corner_swap_parity",
        "duplicate_center",
        "bad_color_count",
        "duplicate_edge_piece",
        "wrong_length",
    ]
    for i in range(num_invalid):
        kind = bad_kinds[i % len(bad_kinds)]
        base_seq = random_scramble_moves(rng_bad, rng_bad.randint(5, 18))
        base_state = list(apply_moves(SOLVED_FACELET, base_seq))
        if kind == "flipped_edge":
            # Flip UF edge (7, 19)
            base_state[7], base_state[19] = base_state[19], base_state[7]
        elif kind == "twisted_corner":
            # Twist URF corner (8, 9, 20)
            base_state[8], base_state[9], base_state[20] = base_state[9], base_state[20], base_state[8]
        elif kind == "odd_edge_swap_parity":
            # Swap UF (7,19) and UR (5,10)
            base_state[7], base_state[5] = base_state[5], base_state[7]
            base_state[19], base_state[10] = base_state[10], base_state[19]
        elif kind == "odd_corner_swap_parity":
            # Swap URF (8,9,20) and UBR (2,45,11)
            base_state[8], base_state[2] = base_state[2], base_state[8]
            base_state[9], base_state[45] = base_state[45], base_state[9]
            base_state[20], base_state[11] = base_state[11], base_state[20]
        elif kind == "duplicate_center":
            # Swap U center (4) with F0 (18) where F0 != U (or force duplicate with R center 13)
            base_state[4], base_state[13] = base_state[13], base_state[13]
        elif kind == "bad_color_count":
            # Overwrite one sticker so counts are 10/8 instead of 9/9
            base_state[0] = "D" if base_state[0] != "D" else "U"
        elif kind == "duplicate_edge_piece":
            # Copy UR (5,10) onto UF (7,19) while keeping counts weird or swapping individual stickers
            base_state[7], base_state[19] = base_state[5], base_state[10]
        elif kind == "wrong_length":
            base_state = base_state[:-1]

        bad_str = "".join(base_state)
        ok, reason = validate_cube_state(bad_str)
        assert not ok, f"Invalid state generator accidentally produced valid cube for {kind}: {bad_str}"
        invalid_records.append({
            "id": f"invalid_{i:04d}",
            "seed": base_seed + 50000 + i,
            "is_valid": False,
            "defect_kind": kind,
            "expected_rejection_reason": reason,
            "canonical_facelet": bad_str,
        })

    summary = {
        "total_valid": len(valid_records),
        "total_invalid": len(invalid_records),
        "valid_by_split": dict(Counter(r["split"] for r in valid_records)),
        "valid_by_category": dict(Counter(r["category"] for r in valid_records)),
        "invalid_by_defect": dict(Counter(r["defect_kind"] for r in invalid_records)),
        "unique_valid_canonical_states": len({r["canonical_facelet"] for r in valid_records}),
        "all_valid_passed_independent_math_check": True,
        "all_invalid_rejected_by_independent_math_check": True,
    }
    return valid_records, invalid_records, summary


def _make_valid_record(
    rec_id: int,
    seed: int,
    category: str,
    scramble: List[str],
    orientation_id: int,
    face_to_color: Dict[str, str],
    split: str,
) -> Dict:
    canonical_base = apply_moves(SOLVED_FACELET, scramble)
    oriented_raw = apply_orientation(canonical_base, orientation_id)
    # Apply physical color scheme on top of the oriented cube
    color_54 = facelet_to_color_string(oriented_raw, face_to_color)
    # Re-canonicalize by the physical cube's actual centers (exact CubeGuide `toCanonicalFaceletString()` contract!)
    canonical_for_solver = canonicalize_to_centers(color_54)
    assert canonical_for_solver is not None
    ok, reason = validate_cube_state(canonical_for_solver)
    assert ok, f"Generated cube {rec_id} failed independent legality check: {reason}"
    # Also verify raw color_54 passes independent math check
    ok_col, reason_col = validate_cube_state(color_54)
    assert ok_col, f"Color state {rec_id} failed check: {reason_col}"

    return {
        "id": f"cube_{rec_id:04d}",
        "seed": seed,
        "split": split,
        "category": category,
        "is_valid": True,
        "scramble_depth": len(scramble),
        "scramble": " ".join(scramble),
        "orientation_id": orientation_id,
        "orientation_front": ALL_24_ORIENTATIONS[orientation_id]["front"],
        "orientation_up": ALL_24_ORIENTATIONS[orientation_id]["up"],
        "color_scheme": face_to_color,
        "color_54": color_54,
        "base_canonical_facelet": canonical_base,
        "canonical_facelet": canonical_for_solver,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate mathematically valid & invalid 3x3x3 Rubik's Cube states.")
    parser.add_argument("--num-valid", type=int, default=1200)
    parser.add_argument("--num-invalid", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("sim_qa/dataset"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    valid_records, invalid_records, summary = generate_dataset(args.num_valid, args.num_invalid)

    out_jsonl = args.out_dir / "cube_states.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in valid_records:
            f.write(json.dumps(r) + "\n")
        for r in invalid_records:
            f.write(json.dumps(r) + "\n")

    # Compact TSV for zero-dependency Rust stress runner (id \t is_valid \t category \t canonical_facelet \t scramble)
    out_tsv = args.out_dir / "cube_states.tsv"
    with out_tsv.open("w", encoding="utf-8") as f:
        for r in valid_records:
            f.write(f"{r['id']}\t1\t{r['category']}\t{r['canonical_facelet']}\t{r['scramble']}\t{r['orientation_id']}\t{r['color_54']}\n")
        for r in invalid_records:
            f.write(f"{r['id']}\t0\t{r['defect_kind']}\t{r['canonical_facelet']}\t\t0\t\n")

    out_summary = args.out_dir / "cube_generator_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
