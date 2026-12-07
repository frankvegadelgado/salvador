"""car/ almost-bipartite study: how does Salvador degrade as a graph moves away from bipartite?

A graph is *almost bipartite* when removing a small modulator X (an odd cycle
transversal) leaves a bipartite graph. Two scales matter:

* a constant modulator, |X| = k: Minimum Vertex Cover is then solvable exactly
  (guess which vertices of X enter the cover; the rest is bipartite, Koenig);
* a modulator of delta * n vertices for a small constant delta > 0, the regime of
  the Unique Games hardness of 2 - eps (the graph has an independent set of size
  about (1/2 - delta) n).

car_bipartite.py shows that Salvador is exact when delta = 0; this script sweeps
k and delta upward from 0 and reports where, and by how much, the final cover c17
leaves the optimum.  By default the label-remapped X is supplied to c0; use
``--without-modulator`` to reproduce the ensemble without this certificate.

Families (every graph has a known modulator X with G - X bipartite; labels are
shuffled before Salvador sees the graph):

* ``OCT modulator k``       a random bipartite graph plus k extra vertices, each
                            joined to 2 * d random vertices of the bipartite part
                            and to the other extra vertices with probability 1/2;
* ``odd-cycle edges q``     a random bipartite graph plus q random edges inside
                            one side (each closes odd cycles); X holds one endpoint
                            of every added edge;
* ``delta-almost-bipartite`` a random bipartite graph on (1 - delta) n vertices plus
                            delta n extra vertices, each joined to 2 * d random
                            vertices of the bipartite part and to about 2 other
                            extra vertices;
* ``planted near-half``     an independent set I of (1/2 - delta) n vertices, the
                            rest J of (1/2 + delta) n vertices, random I-J edges and
                            random J-J edges (average degree d_in): the planted
                            cover J has weight about 1/2 + delta and the J-J edges
                            make the graph non-bipartite, the shape of the YES
                            instances of the Khot-Regev reduction.

Reference values
------------------------------------------
The planted modulator is passed only to c0 (after the same label permutation
applied to the graph).  The exact optimum and all other reference values below
are never given to the solver.
* ``tau`` exact, when |X| <= ``--exact-max-k`` (default 8): for every independent
  set S of G[X] left out of the cover, the neighbours of S are forced into it and
  the rest is bipartite, so tau = min over S of (|X| - |S|) + |N(S)| + nu(G - X - N(S)),
  with nu the maximum matching (Koenig). Otherwise, when the graph has at most
  ``--exact-max-n`` vertices, an integer program (scipy ``milp`` / HiGHS, time limit
  ``--exact-time``) is tried; if scipy is missing this step is skipped.
* ``planted`` = |X| + nu(G - X): a certified upper bound on tau.
* ``lower`` = the LP relaxation, ceil(nu(double cover) / 2) (and the integer-program
  dual bound when available): a certified lower bound on tau.

Per instance ``ratio_tau`` = c17 / tau is exact when tau is known;
``ratio_planted`` = c17 / planted is a lower bound on the true ratio and
``ratio_upper`` = c17 / lower an upper bound on it. ``base_best`` is the best of
the base strategies c1..c13 and ``improver_gain`` = base_best - c17 (what c14..c17
remove); ``attains`` lists the strategies that reach the smallest of the 17 covers.

Run from the repository root:

    python car/car_almost_bipartite.py                # sizes 200, 1000, 5000, 20000
    python car/car_almost_bipartite.py --quick        # sizes 200 and 1000 only
    python car/car_almost_bipartite.py --max-n 5000
    python car/car_almost_bipartite.py --exact-max-k 10
    python car/car_almost_bipartite.py --timeout 60   # skip instances taking more than 60 s

Every instance is built and evaluated in a worker process with a time limit
(``--timeout``, default 120 s, 0 = no limit); each instance has its own random
generator, derived from SEED and its name.

Outputs (in car/): car_almost_bipartite.json, car_almost_bipartite.csv (one row per
instance) and car_almost_bipartite_summary.csv (one row per family).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import networkx as nx

import car_common as cc
from salvador.algorithm import CANDIDATE_NAMES, DEFAULT_EDS_BUDGET, DEFAULT_EDS_MAX_WIDTH, FINAL_NAME, final_candidates

SEED = 20261207
NAMES = list(CANDIDATE_NAMES)  # c0..c17
BASE_NAMES = NAMES[:14]        # c0..c13: the base strategies, before the improvers c14..c17


# ----------------------------------------------------------------------------
# Generators: each returns (G, X) with integer labels and G - X bipartite
# ----------------------------------------------------------------------------
def random_bipartite(n: int, avg_deg: float, rng: random.Random) -> nx.Graph:
    n1 = n // 2
    n2 = n - n1
    p = min(1.0, avg_deg * n / (2.0 * n1 * n2))
    return nx.bipartite.random_graph(n1, n2, p, seed=rng.randrange(2**31))


def add_modulator(G: nx.Graph, k: int, dx: int, p_in: float, rng: random.Random) -> tuple[nx.Graph, list[int]]:
    """Add k vertices, each joined to dx random existing vertices and to each other with probability p_in."""
    n0 = G.number_of_nodes()
    X = list(range(n0, n0 + k))
    G.add_nodes_from(X)
    for x in X:
        for u in rng.sample(range(n0), min(dx, n0)):
            G.add_edge(x, u)
    for i in range(k):
        for j in range(i + 1, k):
            if rng.random() < p_in:
                G.add_edge(X[i], X[j])
    return G, X


def oct_modulator(n: int, deg: int, k: int, rng: random.Random):
    G = random_bipartite(n - k, deg, rng)
    return add_modulator(G, k, 2 * deg, 0.5, rng)


def odd_cycle_edges(n: int, deg: int, q: int, rng: random.Random):
    G = random_bipartite(n, deg, rng)
    n1 = n // 2
    sides = (range(0, n1), range(n1, n))
    X: set[int] = set()
    added = 0
    while added < q:
        side = sides[rng.randrange(2)]
        u, v = rng.sample(side, 2)
        if G.has_edge(u, v):
            continue
        G.add_edge(u, v)
        X.add(u)
        added += 1
    return G, sorted(X)


def delta_almost_bipartite(n: int, deg: int, delta: float, rng: random.Random):
    k = max(1, round(delta * n))
    G = random_bipartite(n - k, deg, rng)
    p_in = min(1.0, 2.0 / (k - 1)) if k > 1 else 0.0
    return add_modulator(G, k, 2 * deg, p_in, rng)


def planted_near_half(n: int, delta: float, d_cross: float, d_in: float, rng: random.Random):
    n_i = round((0.5 - delta) * n)
    n_j = n - n_i
    p = min(1.0, d_cross * n / (2.0 * n_i * n_j))
    B = nx.bipartite.random_graph(n_i, n_j, p, seed=rng.randrange(2**31))
    G = nx.Graph(B)
    p_in = min(1.0, d_in / max(1, n_j - 1))
    J = list(range(n_i, n))
    for a in range(n_j):
        for b in range(a + 1, n_j):
            if rng.random() < p_in:
                G.add_edge(J[a], J[b])
    return G, J


def instances(max_n: int, quick: bool):
    """Yield (name, group, build) where build(rng) returns (G, X)."""
    sizes = [n for n in ((200, 1000) if quick else (200, 1000, 5000, 20_000)) if n <= max_n]
    for n in sizes:
        reps = 2 if n <= 1000 else 1
        for r in range(reps):
            for deg in (3, 8):
                for k in (0, 1, 2, 4, 8, 12, 16):
                    yield f"oct_n{n}_d{deg}_k{k}_r{r}", f"OCT modulator k={k:02d}", \
                        lambda rng, n=n, deg=deg, k=k: oct_modulator(n, deg, k, rng)
                for q in (1, 2, 4, 8, 20, 60):
                    yield f"oddedges_n{n}_d{deg}_q{q}_r{r}", f"odd-cycle edges q={q:02d}", \
                        lambda rng, n=n, deg=deg, q=q: odd_cycle_edges(n, deg, q, rng)
                for delta in (0.01, 0.02, 0.05, 0.1, 0.2):
                    yield f"delta_n{n}_d{deg}_delta{delta}_r{r}", f"delta-almost-bipartite delta={delta:.2f}", \
                        lambda rng, n=n, deg=deg, delta=delta: delta_almost_bipartite(n, deg, delta, rng)
            for delta in (0.02, 0.05, 0.1):
                for d_in in (0.5, 2.0):
                    yield f"planted_n{n}_delta{delta}_din{d_in}_r{r}", \
                        f"planted near-half delta={delta:.2f} d_in={d_in}", \
                        lambda rng, n=n, delta=delta, d_in=d_in: planted_near_half(n, delta, 6.0, d_in, rng)


# ----------------------------------------------------------------------------
# Reference values (never given to Salvador)
# ----------------------------------------------------------------------------
def bipartite_matching_number(H: nx.Graph, color: dict) -> int:
    """Maximum matching of the bipartite graph H; ``color`` is a 2-colouring covering its vertices."""
    top = {v for v in H if color[v] == 0}
    return len(nx.bipartite.hopcroft_karp_matching(H, top_nodes=top)) // 2


def exact_tau_modulator(G: nx.Graph, X: list[int]) -> int:
    """tau(G) when G - X is bipartite: enumerate the independent sets S of G[X] left out of the cover.

    The neighbours of S (outside X) are forced into the cover; X - S is in the cover; the remaining
    bipartite graph is solved by Koenig's theorem."""
    Xs = set(X)
    Gb = G.subgraph([v for v in G if v not in Xs]).copy()
    color = nx.bipartite.color(Gb)
    k = len(X)
    nbr_b = [{u for u in G[x] if u not in Xs} for x in X]
    nbr_x = [{j for j, y in enumerate(X) if y in G[x]} for x in X]
    cache: dict[frozenset, int] = {}
    best = [k + Gb.number_of_nodes()]

    def leaf(S: list[int], forced: set[int]) -> None:
        key = frozenset(forced)
        if key not in cache:
            keep = [v for v in Gb if v not in forced]
            cache[key] = bipartite_matching_number(Gb.subgraph(keep), color)
        best[0] = min(best[0], (k - len(S)) + len(forced) + cache[key])

    def rec(i: int, S: list[int], forced: set[int]) -> None:
        if i == k:
            leaf(S, forced)
            return
        rec(i + 1, S, forced)                                   # X[i] in the cover
        if not any(j in nbr_x[i] for j in S):                   # X[i] left out: S stays independent
            rec(i + 1, S + [i], forced | nbr_b[i])

    rec(0, [], set())
    return best[0]


def planted_upper_bound(G: nx.Graph, X: list[int]) -> int:
    """|X| + nu(G - X): X plus a minimum cover of the bipartite rest (certified upper bound on tau)."""
    Xs = set(X)
    Gb = G.subgraph([v for v in G if v not in Xs]).copy()
    return len(X) + bipartite_matching_number(Gb, nx.bipartite.color(Gb))


def lp_lower_bound(G: nx.Graph) -> int:
    """ceil of the LP relaxation, which is half the maximum matching of the bipartite double cover."""
    H = nx.Graph()
    H.add_nodes_from((v, s) for v in G for s in (0, 1))
    for u, v in G.edges():
        H.add_edge((u, 0), (v, 1))
        H.add_edge((v, 0), (u, 1))
    M = len(nx.bipartite.hopcroft_karp_matching(H, top_nodes={(v, 0) for v in G})) // 2
    return math.ceil(M / 2.0 - 1e-9)


def milp_reference(G: nx.Graph, time_limit: float):
    """Integer program for tau(G) with scipy; returns (lower, upper, proved) or None when unavailable."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError:
        return None
    nodes = list(G)
    index = {v: i for i, v in enumerate(nodes)}
    edges = list(G.edges())
    if not edges:
        return 0, 0, True
    rows = np.repeat(np.arange(len(edges)), 2)
    cols = np.array([index[x] for e in edges for x in e])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(edges), len(nodes))).tocsr()
    res = milp(c=np.ones(len(nodes)), constraints=LinearConstraint(A, lb=1, ub=np.inf),
               integrality=np.ones(len(nodes)), bounds=Bounds(0, 1), options={"time_limit": time_limit})
    if res.status == 0:
        v = int(round(res.fun))
        return v, v, True
    dual = getattr(res, "mip_dual_bound", None)
    lower = math.ceil(dual - 1e-6) if dual is not None and math.isfinite(dual) else None
    upper = int(round(res.fun)) if res.x is not None else None
    return lower, upper, False


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def shuffle_labels(G: nx.Graph, rng: random.Random) -> tuple[nx.Graph, dict]:
    nodes = list(G.nodes())
    perm = list(range(len(nodes)))
    rng.shuffle(perm)
    mapping = {v: perm[i] for i, v in enumerate(nodes)}
    return nx.relabel_nodes(G, mapping), mapping


def run_instance(name: str, group: str, G: nx.Graph, X: list[int], rng: random.Random, args) -> dict:
    G.remove_edges_from(nx.selfloop_edges(G))
    n, m = G.number_of_nodes(), G.number_of_edges()
    assert nx.is_bipartite(G.subgraph([v for v in G if v not in set(X)])), name  # X is a modulator
    bipartite = nx.is_bipartite(G)

    ub = planted_upper_bound(G, X)
    lb = lp_lower_bound(G)
    tau, how = None, ""
    if len(X) <= args.exact_max_k:
        tau, how = exact_tau_modulator(G, X), "modulator enumeration"
    elif lb == ub:
        tau, how = ub, "LP = planted"
    elif n <= args.exact_max_n:
        ref = milp_reference(G, args.exact_time)
        if ref is not None:
            lo, hi, proved = ref
            if lo is not None:
                lb = max(lb, lo)
            if hi is not None:
                ub = min(ub, hi)
            if proved:
                tau, how = lo, "integer program"
            elif lb == ub:
                tau, how = ub, "integer program bounds meet"
    if tau is not None:
        lb = ub = tau
    assert lb <= ub, f"{name}: lower bound {lb} above upper bound {ub}"

    H, mapping = shuffle_labels(G, rng)
    H_X = {mapping[x] for x in X}
    supplied_modulator = None if args.without_modulator else H_X
    info: dict = {}
    t0 = time.perf_counter()
    cands, refined = final_candidates(H, epsilon=cc.DEFAULT_EPSILON, info=info,
                                      eds_max_width=args.eds_max_width, eds_budget=args.eds_budget,
                                      modulator=supplied_modulator, return_refined=True)
    elapsed = time.perf_counter() - t0
    sizes = {k: len(cands[k]) for k in NAMES}
    for k in NAMES:
        C = cands[k]
        if not all(u in C or v in C for u, v in H.edges()):
            raise AssertionError(f"{name}: strategy {k} is not a vertex cover")
        if len(C) < lb:
            raise AssertionError(f"{name}: strategy {k} is below a certified lower bound -- impossible")
    final = sizes[FINAL_NAME]
    c0_refined = len(refined["c0"])
    if supplied_modulator is not None:
        assert nx.is_bipartite(H.subgraph(set(H) - H_X)), f"{name}: shuffled X is not a modulator"
        assert final <= c0_refined <= sizes["c0"], f"{name}: c17 lost the c0 certificate"
    best = min(sizes.values())
    base_best = min(sizes[k] for k in BASE_NAMES)
    row = {
        "group": group, "name": name, "n": n, "m": m, "modulator": len(X), "delta": len(X) / n,
        "bipartite": bipartite, "used_modulator": supplied_modulator is not None,
        "sizes": sizes, "c0_refined": c0_refined, "final": final,
        "tau": tau, "tau_how": how, "planted": ub, "lower": lb,
        "ratio_tau": (final / tau if tau else 1.0) if tau is not None else None,
        "excess_tau": (final - tau) if tau is not None else None,
        "optimal": (final == tau) if tau is not None else None,
        "ratio_planted": final / ub if ub else 1.0,
        "ratio_upper": final / lb if lb else 1.0,
        "beats_planted": final < ub,
        "base_best": base_best, "improver_gain": base_best - final,
        "base_ratio_planted": base_best / ub if ub else 1.0,
        "attains": [k for k in NAMES if sizes[k] == best],
        "c9_exact": bool(info.get("c9_exact", False)),
        "c10_exact": bool(info.get("c10_exact", True)),
        "c12_exact": bool(info.get("c12_exact", True)),
        "elapsed_seconds": elapsed,
    }
    ref_txt = f"tau={tau:>6,} ({how})" if tau is not None else f"tau in [{lb:,}, {ub:,}]"
    print(f"  [almost-bip] {group[:36]:36} {name:34} n={n:>6,} |X|={len(X):>5,} {'bip' if bipartite else 'non'}"
          f" c0={sizes['c0']:>6,} c17={final:>6,} {ref_txt:34} ratio_planted={row['ratio_planted']:.5f}"
          f" ratio_upper={row['ratio_upper']:.5f} gain={row['improver_gain']:<4} {elapsed:6.2f}s", flush=True)
    return row


def _instance_job(name: str, args) -> dict:
    """Build instance ``name`` (with its own generator) and evaluate it; runs in the worker process."""
    for nm, group, build in instances(args.max_n, args.quick):
        if nm == name:
            rng = cc.instance_rng(SEED, name)
            G, X = build(rng)
            return run_instance(name, group, G, X, rng, args)
    raise KeyError(name)


def summarise(rows: list[dict]) -> dict:
    groups: list[str] = []
    for r in rows:
        if r["group"] not in groups:
            groups.append(r["group"])
    out = {}
    for g in groups + ["ALL"]:
        grows = rows if g == "ALL" else [r for r in rows if r["group"] == g]
        k = len(grows)
        known = [r for r in grows if r["tau"] is not None]
        out[g] = {
            "instances": k,
            "non_bipartite": sum(not r["bipartite"] for r in grows),
            "tau_known": len(known),
            "optimal": sum(r["optimal"] for r in known),
            "max_ratio_tau": max((r["ratio_tau"] for r in known), default=None),
            "mean_ratio_tau": (sum(r["ratio_tau"] for r in known) / len(known)) if known else None,
            "total_excess_tau": sum(r["excess_tau"] for r in known),
            "max_ratio_planted": max(r["ratio_planted"] for r in grows),
            "mean_ratio_planted": sum(r["ratio_planted"] for r in grows) / k,
            "beats_planted": sum(r["beats_planted"] for r in grows),
            "max_ratio_upper": max(r["ratio_upper"] for r in grows),
            "mean_ratio_upper": sum(r["ratio_upper"] for r in grows) / k,
            "mean_base_ratio_planted": sum(r["base_ratio_planted"] for r in grows) / k,
            "mean_improver_gain": sum(r["improver_gain"] for r in grows) / k,
            "attains_best": {s: sum(s in r["attains"] for r in grows) for s in NAMES},
            "seconds": sum(r["elapsed_seconds"] for r in grows),
        }
    return out


def fmt(x, spec: str = ".6f") -> str:
    return "" if x is None else format(x, spec)


def print_table(summary: dict) -> None:
    header = (f"{'family':46} {'inst':>5} {'nonbip':>6} {'tau?':>5} {'opt':>4} {'max r/tau':>10} {'max r/plant':>11}"
              f" {'beat':>4} {'max r/lower':>11} {'base r/plant':>12} {'gain':>6}  attains best (" + " ".join(NAMES) + ")")
    print("\nAlmost-bipartite graphs: final cover c17 against the exact optimum (tau?), the planted cover and the certified lower bound")
    print(header)
    print("-" * len(header))
    for g, s in summary.items():
        by = " ".join(f"{s['attains_best'][k]:>4}" for k in NAMES)
        mt = f"{s['max_ratio_tau']:.6f}" if s["max_ratio_tau"] is not None else "-"
        print(f"{g[:46]:46} {s['instances']:>5} {s['non_bipartite']:>6} {s['tau_known']:>5} {s['optimal']:>4} {mt:>10}"
              f" {s['max_ratio_planted']:11.6f} {s['beats_planted']:>4} {s['max_ratio_upper']:11.6f}"
              f" {s['mean_base_ratio_planted']:12.6f} {s['mean_improver_gain']:6.1f}  {by}")
    print("r/tau = c17 / exact optimum (only where tau is known); r/plant = c17 / planted cover (a lower bound on the true ratio);")
    print("r/lower = c17 / certified lower bound (an upper bound on the true ratio); beat = instances where c17 is smaller than the planted cover;")
    print("base r/plant = mean (best of c0..c13) / planted; gain = mean of (best of c0..c13) - c17, the part removed by c14..c17")
    print("\nLegend: " + "; ".join(f"{k} = {v}" for k, v in CANDIDATE_NAMES.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="sizes 200 and 1000 only")
    ap.add_argument("--max-n", type=int, default=20_000, help="largest instance size (default 20000)")
    ap.add_argument("--exact-max-k", type=int, default=8,
                    help="exact optimum by enumeration when the modulator has at most this many vertices (default 8)")
    ap.add_argument("--exact-max-n", type=int, default=1300,
                    help="try the integer program on graphs with at most this many vertices (default 1300)")
    ap.add_argument("--exact-time", type=float, default=60.0, help="integer program time limit in seconds (default 60)")
    ap.add_argument("--eds-max-width", type=int, default=DEFAULT_EDS_MAX_WIDTH,
                    help=f"c10: largest elimination bag minus one (default {DEFAULT_EDS_MAX_WIDTH})")
    ap.add_argument("--eds-budget", type=float, default=DEFAULT_EDS_BUDGET,
                    help=f"c10: DP table budget in units of (n + m) (default {DEFAULT_EDS_BUDGET})")
    ap.add_argument("--without-modulator", action="store_true",
                    help="do not pass the planted odd-cycle transversal to c0")
    cc.add_timeout_argument(ap)
    args = ap.parse_args()

    started = time.time()
    rows = []
    skipped = []
    names = [(name, group) for name, group, _ in instances(args.max_n, args.quick)]
    with cc.InstanceRunner(args.timeout) as runner:
        for name, group in names:
            row = runner.run(_instance_job, name, args)
            if row is None:
                print(f"  [almost-bip] {group[:36]:36} {name:34} skipped (more than {args.timeout:g} s)", flush=True)
                skipped.append(name)
            else:
                rows.append(row)
    summary = summarise(rows)

    out = cc.OUT_DIR
    with (out / "car_almost_bipartite.csv").open("w", encoding="utf-8") as fh:
        fh.write("group,name,n,m,modulator,delta,bipartite,used_modulator," + ",".join(NAMES)
                 + ",c0_refined,final,tau,tau_how,planted,lower,ratio_tau,excess_tau,optimal,ratio_planted,ratio_upper,beats_planted,"
                   "base_best,improver_gain,attains,c9_exact,c10_exact,c12_exact,elapsed_seconds\n")
        for r in rows:
            fh.write(f"\"{r['group']}\",{r['name']},{r['n']},{r['m']},{r['modulator']},{r['delta']:.5f},{r['bipartite']},{r['used_modulator']},"
                     + ",".join(str(r["sizes"][k]) for k in NAMES)
                     + f",{r['c0_refined']},{r['final']},{'' if r['tau'] is None else r['tau']},{r['tau_how']},{r['planted']},{r['lower']},"
                     + f"{fmt(r['ratio_tau'])},{'' if r['excess_tau'] is None else r['excess_tau']},"
                     + f"{'' if r['optimal'] is None else r['optimal']},{r['ratio_planted']:.6f},{r['ratio_upper']:.6f},"
                     + f"{r['beats_planted']},{r['base_best']},{r['improver_gain']},{'+'.join(r['attains'])},"
                     + f"{r['c9_exact']},{r['c10_exact']},{r['c12_exact']},{r['elapsed_seconds']:.3f}\n")
    with (out / "car_almost_bipartite_summary.csv").open("w", encoding="utf-8") as fh:
        fh.write("group,instances,non_bipartite,tau_known,optimal,max_ratio_tau,mean_ratio_tau,total_excess_tau,"
                 "max_ratio_planted,mean_ratio_planted,beats_planted,max_ratio_upper,mean_ratio_upper,"
                 "mean_base_ratio_planted,mean_improver_gain," + ",".join(f"attains_{k}" for k in NAMES) + ",seconds\n")
        for g, s in summary.items():
            fh.write(f"\"{g}\",{s['instances']},{s['non_bipartite']},{s['tau_known']},{s['optimal']},"
                     f"{fmt(s['max_ratio_tau'])},{fmt(s['mean_ratio_tau'])},{s['total_excess_tau']},"
                     f"{s['max_ratio_planted']:.6f},{s['mean_ratio_planted']:.6f},{s['beats_planted']},"
                     f"{s['max_ratio_upper']:.6f},{s['mean_ratio_upper']:.6f},{s['mean_base_ratio_planted']:.6f},"
                     f"{s['mean_improver_gain']:.3f}," + ",".join(str(s["attains_best"][k]) for k in NAMES)
                     + f",{s['seconds']:.2f}\n")
    (out / "car_almost_bipartite.json").write_text(json.dumps(
        {"salvador_version": cc.__version__, "environment": cc.environment(), "seed": SEED,
         "candidates": CANDIDATE_NAMES, "exact_max_k": args.exact_max_k, "exact_max_n": args.exact_max_n,
         "exact_time": args.exact_time, "eds_max_width": args.eds_max_width, "eds_budget": args.eds_budget,
         "timeout": args.timeout, "skipped_instances": skipped,
         "summary": summary, "rows": rows, "elapsed_seconds": time.time() - started},
        indent=2, default=str), encoding="utf-8")
    print_table(summary)


if __name__ == "__main__":
    main()
