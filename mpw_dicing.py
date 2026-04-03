"""
Multi-Project Reticle Floorplanning and Wafer Dicing
====================================================

Implementation of algorithms from:
    "Multi-Project Reticle Floorplanning and Wafer Dicing"
    Andrew B. Kahng, Ion Mandoiu, Qinke Wang, Xu Xu, Alex Z. Zelikovsky
    ISPD 2004

Algorithms implemented:
    1. SSWDP (Side-to-Side Wafer Dicing Problem):
       - Conflict graph construction (Section 2)
       - Maximal independent set enumeration via Bron-Kerbosch
       - IASA: Iterative Augment and Search Algorithm (Figure 7)

    2. RFWDP (Reticle Floorplanning and Wafer Dicing Problem):
       - Shelf-packing and shifting (Figure 8)
       - Simulated annealing placement (Figure 9)

Usage:
    python mpw_dicing.py
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Die:
    """A die design to be placed on the reticle.

    Attributes:
        id: Unique identifier.
        width, height: Physical dimensions.
        required_volume: N(D), required production volume.
        margin_left/right/top/bottom: Maximum allowable dicing margins.
        x, y: Placement coordinates (lower-left corner).
        rotated: True if rotated 90 degrees.
    """

    id: int
    width: float
    height: float
    required_volume: int
    margin_left: float = 0.0
    margin_right: float = 0.0
    margin_top: float = 0.0
    margin_bottom: float = 0.0
    x: float = 0.0
    y: float = 0.0
    rotated: bool = False

    @property
    def placed_width(self) -> float:
        return self.height if self.rotated else self.width

    @property
    def placed_height(self) -> float:
        return self.width if self.rotated else self.height

    def copy(self) -> "Die":
        return copy.copy(self)


@dataclass
class DicingPlan:
    """Wafer dicing plan: assignment of independent sets to rows/columns.

    row_sets[r] = set of die IDs legally diced in wafer row r.
    col_sets[c] = set of die IDs legally diced in wafer column c.
    """

    row_sets: List[FrozenSet[int]]
    col_sets: List[FrozenSet[int]]
    yield_z: float = 0.0


# ---------------------------------------------------------------------------
# 1. Conflict Graph Construction  (Section 2)
# ---------------------------------------------------------------------------

def _interval_conflict(
    a_lo: float, a_hi: float, a_mlo: float, a_mhi: float,
    b_lo: float, b_hi: float, b_mlo: float, b_mhi: float,
) -> bool:
    """Check 1-D dicing conflict between two dies along one axis.

    Two dies conflict if any required-cut margin zone of one die falls
    entirely within the open interior of the other die.  Four checks
    (left/right of each die) are performed.
    """
    # A's low-margin zone [a_lo - a_mlo, a_lo] inside (b_lo, b_hi)?
    if a_lo - a_mlo > b_lo and a_lo < b_hi:
        return True
    # A's high-margin zone [a_hi, a_hi + a_mhi] inside (b_lo, b_hi)?
    if a_hi > b_lo and a_hi + a_mhi < b_hi:
        return True
    # B's low-margin zone inside (a_lo, a_hi)?
    if b_lo - b_mlo > a_lo and b_lo < a_hi:
        return True
    # B's high-margin zone inside (a_lo, a_hi)?
    if b_hi > a_lo and b_hi + b_mhi < a_hi:
        return True
    return False


def check_vertical_conflict(d1: Die, d2: Die) -> bool:
    """True if d1 and d2 are in vertical (x-direction) dicing conflict."""
    return _interval_conflict(
        d1.x, d1.x + d1.placed_width, d1.margin_left, d1.margin_right,
        d2.x, d2.x + d2.placed_width, d2.margin_left, d2.margin_right,
    )


def check_horizontal_conflict(d1: Die, d2: Die) -> bool:
    """True if d1 and d2 are in horizontal (y-direction) dicing conflict."""
    return _interval_conflict(
        d1.y, d1.y + d1.placed_height, d1.margin_bottom, d1.margin_top,
        d2.y, d2.y + d2.placed_height, d2.margin_bottom, d2.margin_top,
    )


def build_conflict_graphs(
    dies: List[Die],
) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]]]:
    """Build vertical and horizontal reticle conflict graphs.

    Returns (adj_v, adj_h) where adj_v[id] is the set of die IDs in
    vertical conflict with *id*.
    """
    ids = [d.id for d in dies]
    adj_v: Dict[int, Set[int]] = {did: set() for did in ids}
    adj_h: Dict[int, Set[int]] = {did: set() for did in ids}

    for i in range(len(dies)):
        for j in range(i + 1, len(dies)):
            d1, d2 = dies[i], dies[j]
            if check_vertical_conflict(d1, d2):
                adj_v[d1.id].add(d2.id)
                adj_v[d2.id].add(d1.id)
            if check_horizontal_conflict(d1, d2):
                adj_h[d1.id].add(d2.id)
                adj_h[d2.id].add(d1.id)

    return adj_v, adj_h


# ---------------------------------------------------------------------------
# 2. Maximal Independent Set Enumeration  (Bron-Kerbosch on complement)
# ---------------------------------------------------------------------------

def find_all_maximal_independent_sets(
    adj: Dict[int, Set[int]],
) -> List[FrozenSet[int]]:
    """Enumerate every maximal independent set (MIS) of the given graph.

    Uses a Bron-Kerbosch variant operating on the complement graph:
    finding maximal cliques in the complement is equivalent to finding
    MIS in the original graph.
    """
    results: List[FrozenSet[int]] = []
    vertices = set(adj.keys())

    def _bk(R: Set[int], P: Set[int], X: Set[int]) -> None:
        if not P and not X:
            results.append(frozenset(R))
            return
        if not P:
            return
        # Pivot: vertex in P|X whose *original-graph* neighbours cover
        # the fewest candidates — minimises the branch set.
        pivot = min(P | X, key=lambda u: len(P & adj[u]))
        # Branch on (P ∩ N_G(pivot)) ∪ {pivot if in P}
        branch = (P & adj[pivot]) | ({pivot} if pivot in P else set())
        for v in list(branch):
            new_P = P - adj[v] - {v}
            new_X = X - adj[v]
            _bk(R | {v}, new_P, new_X)
            P = P - {v}
            X = X | {v}

    _bk(set(), set(vertices), set())
    return results


# ---------------------------------------------------------------------------
# 3. Graph Colouring  (greedy, largest-degree-first)
# ---------------------------------------------------------------------------

def greedy_coloring(
    adj: Dict[int, Set[int]],
) -> Tuple[int, Dict[int, int]]:
    """Greedy graph colouring.  Returns (num_colors, vertex -> color)."""
    vertices = sorted(adj.keys(), key=lambda v: len(adj[v]), reverse=True)
    color_map: Dict[int, int] = {}
    for v in vertices:
        used = {color_map[u] for u in adj[v] if u in color_map}
        c = 0
        while c in used:
            c += 1
        color_map[v] = c
    num_colors = (max(color_map.values()) + 1) if color_map else 0
    return num_colors, color_map


def _coloring_to_independent_sets(
    color_map: Dict[int, int],
) -> List[FrozenSet[int]]:
    """Convert colouring into a list of independent sets (one per colour)."""
    if not color_map:
        return []
    num_c = max(color_map.values()) + 1
    sets: List[Set[int]] = [set() for _ in range(num_c)]
    for v, c in color_map.items():
        sets[c].add(v)
    return [frozenset(s) for s in sets]


def _extend_to_maximal(
    s: FrozenSet[int], adj: Dict[int, Set[int]]
) -> FrozenSet[int]:
    """Greedily extend an independent set to a maximal one."""
    result = set(s)
    for v in adj:
        if v not in result and not (adj[v] & result):
            result.add(v)
    return frozenset(result)


# ---------------------------------------------------------------------------
# 4. Wafer Dicing Yield
# ---------------------------------------------------------------------------

def compute_yield(
    row_sets: List[Optional[FrozenSet[int]]],
    col_sets: List[Optional[FrozenSet[int]]],
    dies: List[Die],
) -> float:
    """Wafer-dicing yield z = min_D copies(D)/N(D).

    copies(D) = |{rows containing D}| * |{cols containing D}|.
    """
    if not dies:
        return 0.0
    z = float("inf")
    for d in dies:
        r_cnt = sum(1 for rs in row_sets if rs is not None and d.id in rs)
        c_cnt = sum(1 for cs in col_sets if cs is not None and d.id in cs)
        z = min(z, (r_cnt * c_cnt) / d.required_volume)
    return z if z != float("inf") else 0.0


# ---------------------------------------------------------------------------
# 5. IASA — Iterative Augment and Search Algorithm  (Figure 7)
# ---------------------------------------------------------------------------

def iasa(
    mhis: List[FrozenSet[int]],
    mvis: List[FrozenSet[int]],
    R: int,
    T: int,
    dies: List[Die],
    adj_h: Dict[int, Set[int]],
    adj_v: Dict[int, Set[int]],
) -> DicingPlan:
    """IASA heuristic for the Side-to-Side Wafer Dicing Problem.

    Parameters
    ----------
    mhis : maximal independent sets of the horizontal conflict graph.
    mvis : maximal independent sets of the vertical conflict graph.
    R, T : wafer grid dimensions (rows x columns of reticles).
    dies : list of Die objects (placement already fixed).
    adj_h, adj_v : conflict-graph adjacency dicts.

    Returns
    -------
    DicingPlan with the best yield found.
    """
    if not mhis:
        mhis = [frozenset()]
    if not mvis:
        mvis = [frozenset()]

    # --- Step 01: initialise c_h rows and c_v columns via graph colouring ---
    ch, color_h = greedy_coloring(adj_h)
    cv, color_v = greedy_coloring(adj_v)

    h_init = [_extend_to_maximal(s, adj_h)
              for s in _coloring_to_independent_sets(color_h)]
    v_init = [_extend_to_maximal(s, adj_v)
              for s in _coloring_to_independent_sets(color_v)]

    row_sets: List[Optional[FrozenSet[int]]] = [None] * R
    col_sets: List[Optional[FrozenSet[int]]] = [None] * T

    for i, hs in enumerate(h_init):
        if i < R:
            row_sets[i] = hs
    for j, vs in enumerate(v_init):
        if j < T:
            col_sets[j] = vs

    assigned_rows: Set[int] = set(range(min(ch, R)))
    assigned_cols: Set[int] = set(range(min(cv, T)))

    z = compute_yield(row_sets, col_sets, dies)

    # --- Steps 03-15: iteratively assign remaining rows / columns ----------
    remaining = R + T - len(assigned_rows) - len(assigned_cols)

    for _ in range(max(0, remaining)):
        # Lines 04-11: local improvement on already-assigned rows / cols
        improved = True
        while improved:
            improved = False
            for r in list(assigned_rows):
                best_z, best_s = z, row_sets[r]
                for h in mhis:
                    row_sets[r] = h
                    nz = compute_yield(row_sets, col_sets, dies)
                    if nz > best_z:
                        best_z, best_s = nz, h
                        improved = True
                row_sets[r] = best_s
                z = best_z

            for c in list(assigned_cols):
                best_z, best_s = z, col_sets[c]
                for v in mvis:
                    col_sets[c] = v
                    nz = compute_yield(row_sets, col_sets, dies)
                    if nz > best_z:
                        best_z, best_s = nz, v
                        improved = True
                col_sets[c] = best_s
                z = best_z

        # Lines 12-15: pick best plan for one unassigned row or column
        un_r = set(range(R)) - assigned_rows
        un_c = set(range(T)) - assigned_cols
        if not un_r and not un_c:
            break

        best_z_new = z
        best_choice: Optional[Tuple[str, int, FrozenSet[int]]] = None

        for r in un_r:
            for h in mhis:
                row_sets[r] = h
                nz = compute_yield(row_sets, col_sets, dies)
                if nz > best_z_new or best_choice is None:
                    best_z_new, best_choice = nz, ("row", r, h)
            row_sets[r] = None

        for c in un_c:
            for v in mvis:
                col_sets[c] = v
                nz = compute_yield(row_sets, col_sets, dies)
                if nz > best_z_new or best_choice is None:
                    best_z_new, best_choice = nz, ("col", c, v)
            col_sets[c] = None

        if best_choice is not None:
            kind, idx, chosen = best_choice
            if kind == "row":
                row_sets[idx] = chosen
                assigned_rows.add(idx)
            else:
                col_sets[idx] = chosen
                assigned_cols.add(idx)
            z = best_z_new

    # Fill any remaining with empty sets
    row_sets_final = [rs if rs is not None else frozenset() for rs in row_sets]
    col_sets_final = [cs if cs is not None else frozenset() for cs in col_sets]
    return DicingPlan(row_sets=row_sets_final, col_sets=col_sets_final, yield_z=z)


# ---------------------------------------------------------------------------
# 6. Shelf-Packing and Shifting  (Figure 8)
# ---------------------------------------------------------------------------

def _do_shelf_pack(
    dies: List[Die], shelf_w: float, max_h: float
) -> Optional[List[Die]]:
    """Pack dies into shelves of width *shelf_w*, tallest first."""
    placed = sorted([d.copy() for d in dies],
                    key=lambda d: d.placed_height, reverse=True)
    # Each shelf: [y_start, shelf_height, current_x_fill]
    shelves: List[List[float]] = []

    for d in placed:
        inserted = False
        for shelf in shelves:
            if shelf[2] + d.placed_width <= shelf_w + 1e-9:
                d.x = shelf[2]
                d.y = shelf[0]
                shelf[2] += d.placed_width
                inserted = True
                break
        if not inserted:
            new_y = sum(s[1] for s in shelves)
            if new_y + d.placed_height > max_h + 1e-9:
                return None
            shelves.append([new_y, d.placed_height, d.placed_width])
            d.x = 0.0
            d.y = new_y
    return placed


def _do_shifting(placed: List[Die], shelf_w: float) -> None:
    """Align dies across shelves with the widest shelf (reduce conflicts)."""
    if not placed:
        return

    # Group by shelf (same y base)
    shelf_map: Dict[float, List[Die]] = {}
    for d in placed:
        key = round(d.y, 6)
        shelf_map.setdefault(key, []).append(d)

    # Widest shelf = maximum total die width
    widest_y = max(shelf_map,
                   key=lambda y: sum(dd.placed_width for dd in shelf_map[y]))
    ref_dies = sorted(shelf_map[widest_y], key=lambda d: d.x)

    # Reference edges from widest shelf
    ref_edges: List[float] = []
    for d in ref_dies:
        ref_edges.append(round(d.x, 6))
        ref_edges.append(round(d.x + d.placed_width, 6))
    ref_edges = sorted(set(ref_edges))

    for y_key, shelf_dies in shelf_map.items():
        if y_key == round(ref_dies[0].y, 6):
            continue

        # Re-sort by width, re-place left-to-right  (step 7)
        shelf_dies.sort(key=lambda d: d.placed_width, reverse=True)
        cur_x = 0.0
        for d in shelf_dies:
            d.x = cur_x
            cur_x += d.placed_width

        slack = shelf_w - sum(d.placed_width for d in shelf_dies)
        if slack < 1e-9:
            continue

        # Shift dies to align with reference edges  (steps 9-12)
        shelf_dies.sort(key=lambda d: d.x)
        for d in shelf_dies:
            if slack < 1e-9:
                break
            d_left = round(d.x, 6)
            # Already aligned?
            if any(abs(d_left - re) < 1e-6 for re in ref_edges):
                continue
            # Find nearest ref edge to the right
            for re in ref_edges:
                shift = re - d_left
                if shift > 1e-9 and shift <= slack + 1e-9:
                    # Shift this die and everything to its right
                    for d2 in shelf_dies:
                        if d2.x >= d.x - 1e-9:
                            d2.x += shift
                    slack -= shift
                    break


def shelf_packing_and_shifting(
    dies: List[Die],
    reticle_w: float,
    reticle_h: float,
    R: int,
    T: int,
) -> Tuple[List[Die], DicingPlan]:
    """Shelf-packing + shifting algorithm for RFWDP (Figure 8).

    Tries multiple shelf widths and returns the placement with best yield.
    """
    max_die_w = max(d.placed_width for d in dies)
    min_w = max(max_die_w, 1.0)

    # Candidate shelf widths: die-width multiples up to reticle width
    widths: Set[float] = {reticle_w}
    die_ws = sorted(set(d.placed_width for d in dies))
    for w in die_ws:
        acc = w
        while acc <= reticle_w + 1e-9:
            if acc >= min_w:
                widths.add(round(acc, 6))
            acc += w
    # Also try sums of distinct die widths
    for i in range(len(die_ws)):
        s = 0.0
        for j in range(i, len(die_ws)):
            s += die_ws[j]
            if min_w <= s <= reticle_w + 1e-9:
                widths.add(round(s, 6))

    best_yield = -1.0
    best_dies: Optional[List[Die]] = None
    best_plan: Optional[DicingPlan] = None

    for sw in sorted(widths):
        packed = _do_shelf_pack(dies, sw, reticle_h)
        if packed is None:
            continue
        _do_shifting(packed, sw)

        # Bounds check
        mx = max(d.x + d.placed_width for d in packed)
        my = max(d.y + d.placed_height for d in packed)
        if mx > reticle_w + 1e-9 or my > reticle_h + 1e-9:
            continue

        adj_v, adj_h = build_conflict_graphs(packed)
        mhis = find_all_maximal_independent_sets(adj_h)
        mvis = find_all_maximal_independent_sets(adj_v)
        plan = iasa(mhis, mvis, R, T, packed, adj_h, adj_v)

        if plan.yield_z > best_yield:
            best_yield = plan.yield_z
            best_dies = [d.copy() for d in packed]
            best_plan = plan

    if best_dies is None:
        # Fallback: just use reticle_w
        packed = _do_shelf_pack(dies, reticle_w, reticle_h)
        if packed is None:
            packed = [d.copy() for d in dies]
        adj_v, adj_h = build_conflict_graphs(packed)
        mhis = find_all_maximal_independent_sets(adj_h)
        mvis = find_all_maximal_independent_sets(adj_v)
        best_plan = iasa(mhis, mvis, R, T, packed, adj_h, adj_v)
        best_dies = packed

    return best_dies, best_plan


# ---------------------------------------------------------------------------
# 7. Simulated Annealing Placement  (Figure 9)
# ---------------------------------------------------------------------------

def _reticle_area(placement: List[Die]) -> float:
    if not placement:
        return 0.0
    return (max(d.x + d.placed_width for d in placement)
            * max(d.y + d.placed_height for d in placement))


def _placement_valid(dies: List[Die], max_w: float, max_h: float) -> bool:
    """No overlaps, all dies within reticle bounds."""
    for d in dies:
        if d.x < -1e-9 or d.y < -1e-9:
            return False
        if d.x + d.placed_width > max_w + 1e-9:
            return False
        if d.y + d.placed_height > max_h + 1e-9:
            return False
    for i in range(len(dies)):
        for j in range(i + 1, len(dies)):
            a, b = dies[i], dies[j]
            if (a.x < b.x + b.placed_width - 1e-9
                    and a.x + a.placed_width > b.x + 1e-9
                    and a.y < b.y + b.placed_height - 1e-9
                    and a.y + a.placed_height > b.y + 1e-9):
                return False
    return True


def _make_move(dies: List[Die], max_w: float, max_h: float) -> None:
    """Apply a random SA move in-place."""
    kind = random.choices(["xy", "rotate", "swap"], weights=[5, 2, 3])[0]

    if kind == "xy":
        d = random.choice(dies)
        d.x = max(0.0, min(d.x + random.uniform(-max_w * 0.15, max_w * 0.15),
                           max_w - d.placed_width))
        d.y = max(0.0, min(d.y + random.uniform(-max_h * 0.15, max_h * 0.15),
                           max_h - d.placed_height))

    elif kind == "rotate":
        d = random.choice(dies)
        d.rotated = not d.rotated
        # Clamp
        if d.x + d.placed_width > max_w:
            d.x = max(0.0, max_w - d.placed_width)
        if d.y + d.placed_height > max_h:
            d.y = max(0.0, max_h - d.placed_height)

    elif kind == "swap" and len(dies) >= 2:
        a, b = random.sample(dies, 2)
        a.x, b.x = b.x, a.x
        a.y, b.y = b.y, a.y


def _sa_single_run(
    dies: List[Die],
    reticle_w: float,
    reticle_h: float,
    R: int,
    T: int,
    alpha: float,
    move_limit: int,
    beta: float,
    temp: float,
) -> Tuple[List[Die], DicingPlan]:
    """One SA run with a fixed alpha value."""
    current = [d.copy() for d in dies]

    def _eval(pl: List[Die]) -> Tuple[float, float, DicingPlan]:
        area = _reticle_area(pl)
        av, ah = build_conflict_graphs(pl)
        mh = find_all_maximal_independent_sets(ah)
        mv = find_all_maximal_independent_sets(av)
        plan = iasa(mh, mv, R, T, pl, ah, av)
        obj = (1 - alpha) * area + alpha * (R * T - plan.yield_z)
        return obj, plan.yield_z, plan

    cur_obj, cur_y, cur_plan = _eval(current)
    best_dies = [d.copy() for d in current]
    best_y = cur_y
    best_plan = cur_plan

    for _ in range(move_limit):
        candidate = [d.copy() for d in current]
        _make_move(candidate, reticle_w, reticle_h)
        if not _placement_valid(candidate, reticle_w, reticle_h):
            temp *= beta
            continue

        new_obj, new_y, new_plan = _eval(candidate)
        delta = new_obj - cur_obj

        if delta < 0 or random.random() < math.exp(-delta / max(temp, 1e-15)):
            current = candidate
            cur_obj, cur_y, cur_plan = new_obj, new_y, new_plan
            if cur_y > best_y:
                best_dies = [d.copy() for d in current]
                best_y = cur_y
                best_plan = cur_plan

        temp *= beta
        if temp < 1e-12:
            break

    return best_dies, best_plan


def simulated_annealing(
    dies: List[Die],
    reticle_w: float,
    reticle_h: float,
    R: int,
    T: int,
    move_limit: int = 2000,
    beta: float = 0.97,
    initial_temp: float = 50.0,
    alphas: Optional[List[float]] = None,
    seed: Optional[int] = None,
) -> Tuple[List[Die], DicingPlan]:
    """Simulated annealing for RFWDP (Figure 9).

    Runs SA with several alpha values and returns the best result.
    Objective: (1-alpha)*area + alpha*(R*T - z).
    """
    if seed is not None:
        random.seed(seed)
    if alphas is None:
        alphas = [i / 10 for i in range(10)]

    best_y = -1.0
    best_dies: Optional[List[Die]] = None
    best_plan: Optional[DicingPlan] = None

    for alpha in alphas:
        rd, rp = _sa_single_run(
            dies, reticle_w, reticle_h, R, T,
            alpha, move_limit, beta, initial_temp,
        )
        if rp.yield_z > best_y:
            best_y = rp.yield_z
            best_dies = rd
            best_plan = rp

    assert best_dies is not None and best_plan is not None
    return best_dies, best_plan


# ---------------------------------------------------------------------------
# High-level solvers
# ---------------------------------------------------------------------------

def solve_sswdp(dies: List[Die], R: int, T: int) -> DicingPlan:
    """Solve SSWDP for a fixed reticle floorplan using IASA."""
    adj_v, adj_h = build_conflict_graphs(dies)
    mhis = find_all_maximal_independent_sets(adj_h)
    mvis = find_all_maximal_independent_sets(adj_v)
    return iasa(mhis, mvis, R, T, dies, adj_h, adj_v)


def solve_rfwdp(
    dies: List[Die],
    reticle_w: float,
    reticle_h: float,
    R: int,
    T: int,
    use_sa: bool = True,
    sa_move_limit: int = 2000,
    seed: Optional[int] = None,
) -> Tuple[List[Die], DicingPlan]:
    """Solve RFWDP: find reticle floorplan + dicing plan.

    Phase 1: shelf-packing and shifting.
    Phase 2 (optional): simulated annealing refinement.
    """
    shelf_dies, shelf_plan = shelf_packing_and_shifting(
        dies, reticle_w, reticle_h, R, T
    )
    if not use_sa:
        return shelf_dies, shelf_plan

    sa_dies, sa_plan = simulated_annealing(
        shelf_dies, reticle_w, reticle_h, R, T,
        move_limit=sa_move_limit, seed=seed,
    )
    if sa_plan.yield_z >= shelf_plan.yield_z:
        return sa_dies, sa_plan
    return shelf_dies, shelf_plan


# ---------------------------------------------------------------------------
# Random test-case generation  (matches paper Section 5 parameters)
# ---------------------------------------------------------------------------

def generate_testcase(
    num_dies: int,
    dim_range: Tuple[int, int] = (1, 8),
    required_volume: int = 40,
    margin: float = 1.0,
    seed: Optional[int] = None,
) -> List[Die]:
    """Generate a random set of dies (dimensions only, no placement)."""
    if seed is not None:
        random.seed(seed)
    dies: List[Die] = []
    for i in range(num_dies):
        w = random.randint(*dim_range)
        h = random.randint(*dim_range)
        dies.append(Die(
            id=i, width=w, height=h,
            required_volume=required_volume,
            margin_left=margin, margin_right=margin,
            margin_top=margin, margin_bottom=margin,
        ))
    return dies


# ---------------------------------------------------------------------------
# Visualization  (optional — requires matplotlib)
# ---------------------------------------------------------------------------

def plot_reticle(
    dies: List[Die],
    reticle_w: float,
    reticle_h: float,
    title: str = "Reticle Floorplan",
    save_path: Optional[str] = None,
) -> None:
    """Plot the reticle layout with die placements."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except ImportError:
        print("[plot_reticle] matplotlib not available — skipping plot.")
        return

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.set_xlim(-0.5, reticle_w + 0.5)
    ax.set_ylim(-0.5, reticle_h + 0.5)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # Reticle boundary
    ax.add_patch(patches.Rectangle(
        (0, 0), reticle_w, reticle_h,
        linewidth=2, edgecolor="black", facecolor="lightyellow",
    ))

    cmap = plt.colormaps["tab10"]
    for d in dies:
        color = cmap(d.id % 10)
        ax.add_patch(patches.Rectangle(
            (d.x, d.y), d.placed_width, d.placed_height,
            linewidth=1.5, edgecolor="black", facecolor=color, alpha=0.6,
        ))
        cx = d.x + d.placed_width / 2
        cy = d.y + d.placed_height / 2
        label = f"D{d.id}\n{d.placed_width}x{d.placed_height}"
        ax.text(cx, cy, label, ha="center", va="center", fontsize=7,
                fontweight="bold")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved plot to {save_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_wafer_dicing(
    dies: List[Die],
    plan: DicingPlan,
    R: int,
    T: int,
    title: str = "Wafer Dicing Yield",
    save_path: Optional[str] = None,
) -> None:
    """Visualise which dies are diced at each wafer position."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except ImportError:
        print("[plot_wafer_dicing] matplotlib not available — skipping plot.")
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    ax.set_xlim(-0.5, T + 0.5)
    ax.set_ylim(-0.5, R + 0.5)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("Column (reticle)")
    ax.set_ylabel("Row (reticle)")

    cmap = plt.colormaps["tab10"]
    for r in range(R):
        for c in range(T):
            diced = plan.row_sets[r] & plan.col_sets[c]
            n = len(diced)
            color = "white" if n == 0 else cmap(n % 10)
            ax.add_patch(patches.Rectangle(
                (c, r), 1, 1,
                linewidth=0.5, edgecolor="gray", facecolor=color, alpha=0.5,
            ))
            ax.text(c + 0.5, r + 0.5, str(n), ha="center", va="center",
                    fontsize=6)

    ax.invert_yaxis()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved plot to {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _print_separator(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def demo() -> None:
    """Run a demonstration of all algorithms."""

    # ------------------------------------------------------------------
    # Demo 1: SSWDP — fixed placement, find optimal dicing plan
    # ------------------------------------------------------------------
    _print_separator("Demo 1: SSWDP (fixed placement)")

    # 6 dies placed on a 20x15 reticle (manually arranged)
    dies_fixed = [
        Die(0, 5, 4, 40, 1, 1, 1, 1, x=0,  y=0),
        Die(1, 4, 4, 40, 1, 1, 1, 1, x=5,  y=0),
        Die(2, 6, 3, 40, 1, 1, 1, 1, x=0,  y=4),
        Die(3, 3, 3, 40, 1, 1, 1, 1, x=6,  y=4),
        Die(4, 5, 5, 40, 1, 1, 1, 1, x=9,  y=0),
        Die(5, 4, 6, 40, 1, 1, 1, 1, x=14, y=0),
    ]

    R, T = 10, 10
    print(f"\n  Reticle: 20 x 15,  Wafer grid: {R} x {T}")
    print(f"  Dies: {len(dies_fixed)},  Required volume: 40 each")
    print(f"  Margins: 1 on all sides\n")

    for d in dies_fixed:
        print(f"    D{d.id}: {d.width}x{d.height}  at ({d.x}, {d.y})")

    # Build conflict graphs
    adj_v, adj_h = build_conflict_graphs(dies_fixed)
    print(f"\n  Vertical conflicts:   {sum(len(v) for v in adj_v.values()) // 2}")
    print(f"  Horizontal conflicts: {sum(len(v) for v in adj_h.values()) // 2}")

    mhis = find_all_maximal_independent_sets(adj_h)
    mvis = find_all_maximal_independent_sets(adj_v)
    print(f"  |MHIS| = {len(mhis)},  |MVIS| = {len(mvis)}")

    ch, _ = greedy_coloring(adj_h)
    cv, _ = greedy_coloring(adj_v)
    print(f"  c_h = {ch},  c_v = {cv}")

    plan = solve_sswdp(dies_fixed, R, T)
    min_copies = int(plan.yield_z * 40)
    print(f"\n  IASA result:")
    print(f"    Wafer-dicing yield z = {plan.yield_z:.4f}")
    print(f"    Min copies (40z)     = {min_copies}")

    # Per-die breakdown
    print(f"\n  Per-die copies:")
    for d in dies_fixed:
        rc = sum(1 for rs in plan.row_sets if d.id in rs)
        cc = sum(1 for cs in plan.col_sets if d.id in cs)
        print(f"    D{d.id}: {rc} rows x {cc} cols = {rc * cc} copies")

    # Optional plots
    plot_reticle(dies_fixed, 20, 15, "Demo 1: Fixed Reticle Layout",
                 save_path="/home/yz/Documents/paper/demo1_reticle.png")
    plot_wafer_dicing(dies_fixed, plan, R, T,
                      f"Demo 1: Wafer Dicing (40z={min_copies})",
                      save_path="/home/yz/Documents/paper/demo1_wafer.png")

    # ------------------------------------------------------------------
    # Demo 2: RFWDP — find placement + dicing plan
    # ------------------------------------------------------------------
    _print_separator("Demo 2: RFWDP (shelf-packing + SA)")

    reticle_w, reticle_h = 20.0, 15.0
    dies_rfwdp = generate_testcase(8, dim_range=(2, 6), required_volume=40,
                                   margin=1.0, seed=42)
    print(f"\n  Reticle: {reticle_w} x {reticle_h},  Wafer grid: {R} x {T}")
    print(f"  Dies: {len(dies_rfwdp)}")
    for d in dies_rfwdp:
        print(f"    D{d.id}: {d.width}x{d.height}")

    # Phase 1: Shelf-packing only
    print("\n  Phase 1: Shelf-packing and shifting...")
    shelf_dies, shelf_plan = shelf_packing_and_shifting(
        dies_rfwdp, reticle_w, reticle_h, R, T
    )
    shelf_copies = int(shelf_plan.yield_z * 40)
    area_shelf = _reticle_area(shelf_dies)
    print(f"    yield z = {shelf_plan.yield_z:.4f},  40z = {shelf_copies}")
    print(f"    bounding-box area = {area_shelf:.1f}")

    plot_reticle(shelf_dies, reticle_w, reticle_h,
                 f"Demo 2a: Shelf-Packing (40z={shelf_copies})",
                 save_path="/home/yz/Documents/paper/demo2a_shelf.png")

    # Phase 2: Simulated annealing refinement
    print("\n  Phase 2: Simulated annealing (this may take a moment)...")
    sa_dies, sa_plan = simulated_annealing(
        shelf_dies, reticle_w, reticle_h, R, T,
        move_limit=500, beta=0.97, initial_temp=50.0,
        alphas=[0.0, 0.3, 0.6, 0.9],
        seed=123,
    )
    sa_copies = int(sa_plan.yield_z * 40)
    area_sa = _reticle_area(sa_dies)
    print(f"    yield z = {sa_plan.yield_z:.4f},  40z = {sa_copies}")
    print(f"    bounding-box area = {area_sa:.1f}")

    plot_reticle(sa_dies, reticle_w, reticle_h,
                 f"Demo 2b: After SA (40z={sa_copies})",
                 save_path="/home/yz/Documents/paper/demo2b_sa.png")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    _print_separator("Summary")
    print(f"  Demo 1 (SSWDP): yield = {plan.yield_z:.4f}  "
          f"(min copies = {min_copies})")
    print(f"  Demo 2 shelf:   yield = {shelf_plan.yield_z:.4f}  "
          f"(min copies = {shelf_copies}, area = {area_shelf:.1f})")
    print(f"  Demo 2 SA:      yield = {sa_plan.yield_z:.4f}  "
          f"(min copies = {sa_copies}, area = {area_sa:.1f})")
    if sa_copies > shelf_copies:
        pct = (sa_copies - shelf_copies) / max(shelf_copies, 1) * 100
        print(f"\n  SA improved yield by {pct:.1f}% over shelf-packing.")
    print()


if __name__ == "__main__":
    demo()
