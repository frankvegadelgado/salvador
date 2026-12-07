"""car/ core-optimal improvement of the cover of c9 on almost-bipartite graphs.

The Lean module ``AlmostBip.CoreOptimal`` (repository ``perfect``) takes the exact step of c12
(``salvador.treewidth_dp``) and applies it to the cover ``T`` of c9. The vertices that the
bounded-treewidth elimination cannot remove (the core ``R``) keep their value in ``T``; the rest is
solved exactly. The statements are:

* ``exists_core_optimal``  the result ``S`` is a cover, agrees with ``T`` on ``R``, has no more
                           vertices than ``T`` and no more vertices than any cover agreeing with ``T`` on ``R``;
* ``core_optimal_empty``   with ``R`` empty, ``S`` is a minimum vertex cover;
* ``core_optimal_erase``   no vertex of ``S`` outside ``R`` can be removed from ``S``;
* ``c9_defect``            ``|T| <= tau + (t - 1)(|X| + |W|)`` when ``W`` covers the edges of ``G - X``
                           that are not in layer 0 of c9 (``t`` layers, exact bipartite solves).

This script measures them on the instances of car_almost_bipartite.py (same generators, same seed,
same shuffled labels). Salvador is never given X. Two covers are used as the reference ``T``: the
cover of the natural order of the layers (layer 0 first, no pruning; the one of the Lean statement)
and the cover returned by ``salvador.algorithm.c9_cover`` (best order, pruned). For each one:

* ``size_T``, ``size_S``   sizes of the reference cover and of the result of the exact step;
* ``cover``, ``agree``, ``not_larger``, ``no_removable``   the first three statements above, checked
                           on the result (``no_removable``: every vertex of ``S`` outside ``R`` has a
                           neighbour outside ``S``);
* ``core``, ``width``      size of the core and the largest bag minus one;
* ``exact``                the core is empty, so ``S`` is a minimum cover (``core_optimal_empty``).

and, for the natural order, ``missing`` (edges of G - X not in layer 0), ``W`` (the ends of the
maximal matching of the missing edges, a vertex cover of them, NetworkX
``min_maximal_matching``), ``t`` (the largest number of layers of a component), ``bound``
``= (t - 1)(|X| + |W|)`` and ``holds_tau`` / ``holds_planted``: ``size_S <= tau + bound`` (tau known when
``|X| <= --exact-max-k``) and ``size_S <= planted + bound`` with ``planted = |X| + nu(G - X)``; both
are evaluated only when every bipartite solve of the natural order ended with a maximum matching.

The other algorithm of the Lean code and the paper, the cover ``D u X`` of Theorem 1 (strategy c0 with the
supplied modulator, ``salvador.algorithm.almost_bipartite_cover``, linear time), is measured on the same
instances: ``size_c0`` (and ``c0_exact``: the Hopcroft--Karp phases ended with a maximum matching, so
``D`` is a minimum cover of ``G - X``), ``holds_additive`` (``|D u X| <= tau + |X|``, ``additive_bound``),
``holds_ratio`` (``|D u X| <= (1 + |X| / |D|) tau``, ``ratio_bound_cert``; both evaluated only when
``c0_exact`` and tau is known), and the same four checks of the exact step with ``T`` = the cover of c0
(``*_c0``). The corollary ``c9_exact_single_layer`` is measured by ``single_layer_optimal`` (``X`` empty,
``G`` bipartite, one layer, exact solves: the natural-order cover has ``|X| + nu(G - X)`` vertices).

Run from the repository root:

    python car/car_c9_core_optimal.py                # sizes 200, 1000, 5000, 20000
    python car/car_c9_core_optimal.py --quick        # sizes 200 and 1000 only
    python car/car_c9_core_optimal.py --max-n 5000
    python car/car_c9_core_optimal.py --timeout 60   # skip instances taking more than 60 s

Outputs (in car/): car_c9_core_optimal.json, car_c9_core_optimal.csv (one row per instance) and
car_c9_core_optimal_summary.csv (one row per family).
"""

from __future__ import annotations

import argparse
import json
import time

import networkx as nx

import car_common as cc
import car_almost_bipartite as cab
from salvador import bipartite_peel, treewidth_dp
from salvador.algorithm import DEFAULT_LAYER_PHASES, almost_bipartite_cover, c9_cover


def shuffled(G: nx.Graph, X: list[int], rng) -> tuple[nx.Graph, set[int]]:
    """The relabelling of car_almost_bipartite.shuffle_labels, with the modulator carried along."""
    nodes = list(G.nodes())
    perm = list(range(len(nodes)))
    rng.shuffle(perm)
    mapping = {v: perm[i] for i, v in enumerate(nodes)}
    return nx.relabel_nodes(G, mapping), {mapping[x] for x in X}


def core_of(adj: dict) -> set:
    """The core of the elimination of c12 (same call as treewidth_dp.treewidth_vertex_cover)."""
    n_plus_m = len(adj) + sum(len(set(a)) for a in adj.values()) // 2
    _, _, core = treewidth_dp._elimination_order(adj, treewidth_dp.DEFAULT_MAX_WIDTH,
                                                 treewidth_dp.DEFAULT_DP_BUDGET * max(n_plus_m, 1))
    return core


def exact_step(adj: dict, T: set, core: set) -> tuple[set, dict]:
    """The result S of the exact step with reference T, and the checks of the Lean statements."""
    info: dict = {}
    S = treewidth_dp.treewidth_vertex_cover(adj, T, treewidth_dp.DEFAULT_MAX_WIDTH,
                                            treewidth_dp.DEFAULT_DP_BUDGET, info)
    is_cover = all(u in S or v in S for u in adj for v in adj[u])
    agree = all((r in S) == (r in T) for r in core)
    removable = sum(1 for v in S if v not in core and all(u in S for u in adj[v]))
    return S, {"size_T": len(T), "size_S": len(S), "cover": is_cover, "agree": agree,
               "not_larger": len(S) <= len(T), "no_removable": removable == 0,
               "core": info["core_size"], "width": info["width"], "exact": info["exact"]}


def run_instance(name: str, group: str, G: nx.Graph, X: list[int], rng, args) -> dict:
    G.remove_edges_from(nx.selfloop_edges(G))
    n, m = G.number_of_nodes(), G.number_of_edges()
    Xs = set(X)
    assert nx.is_bipartite(G.subgraph([v for v in G if v not in Xs])), name  # X is a modulator

    planted = cab.planted_upper_bound(G, X)
    tau = cab.exact_tau_modulator(G, X) if len(X) <= args.exact_max_k else None

    H, HX = shuffled(G, X, rng)
    adj = {v: set(H[v]) for v in H}
    comps = [comp for comp in nx.connected_components(H) if len(comp) >= 2]
    comp_of = {v: i for i, comp in enumerate(comps) for v in comp}
    comp_orders: list[list] = [[] for _ in comps]
    for v in adj:
        i = comp_of.get(v)
        if i is not None:
            comp_orders[i].append(v)

    missing_edges = nx.Graph()
    max_layers = 0
    nat: set = set()           # cover of the natural order of the layers (layer 0 first), not pruned
    exact_solves = True
    for comp, comp_order in zip(comps, comp_orders):
        layers = bipartite_peel.bipartite_layers(adj, comp, comp_order)
        L = len(layers)
        max_layers = max(max_layers, L)
        layer0 = layers[0][0] if layers else {}
        for u in comp:
            if u in HX:
                continue
            for v in adj[u]:
                if v in HX or u > v:
                    continue
                if v not in layer0.get(u, ()):
                    missing_edges.add_edge(u, v)
        st = {"exact": True}
        nat |= bipartite_peel._solve_order(layers, tuple(range(L)), DEFAULT_LAYER_PHASES, st)
        exact_solves = exact_solves and st["exact"]
    assert all(u in nat or v in nat for u, v in H.edges()), f"{name}: natural order is not a cover"

    # W: the ends of a maximal matching of the edges of G - X missing from layer 0 (a vertex cover of them).
    W: set = set()
    if missing_edges.number_of_edges():
        W = {x for e in nx.approximation.min_maximal_matching(missing_edges) for x in e}
    bound = max(0, max_layers - 1) * (len(X) + len(W))

    c0_info: dict = {}
    c0 = almost_bipartite_cover(H, HX, info=c0_info)
    assert all(u in c0 or v in c0 for u, v in H.edges()), f"{name}: c0 is not a cover"
    d0 = len(c0 - HX)                       # |D|: the cover of G - X inside c0
    c0_exact = bool(c0_info.get("exact", False))
    core = core_of(adj)
    S_nat, res_nat = exact_step(adj, nat, core)
    c9 = c9_cover(adj)
    S_c9, res_c9 = exact_step(adj, c9, core)
    assert all(u in c9 or v in c9 for u, v in H.edges()), f"{name}: c9 is not a cover"
    S_c0, res_c0 = exact_step(adj, c0, core)
    bip = nx.is_bipartite(G)

    row = {
        "group": group, "name": name, "n": n, "m": m, "modulator": len(X), "tau": tau, "planted": planted,
        "missing": missing_edges.number_of_edges(), "W": len(W), "t": max_layers, "bound": bound,
        "exact_solves": exact_solves,
        "holds_tau": (res_nat["size_S"] <= tau + bound) if (tau is not None and exact_solves) else None,
        "holds_planted": (res_nat["size_S"] <= planted + bound) if exact_solves else None,
        "size_c0": len(c0), "c0_exact": c0_exact, "c0_D": d0,
        "holds_additive": (len(c0) <= tau + len(X)) if (tau is not None and c0_exact) else None,
        "holds_ratio": (len(c0) * d0 <= (d0 + len(X)) * tau) if (tau is not None and c0_exact and d0 > 0) else None,
        "bipartite": bip,
        "single_layer_optimal": (len(nat) == planted) if (not X and bip and max_layers <= 1 and exact_solves) else None,
    }
    for key, res in (("nat", res_nat), ("c9", res_c9), ("c0", res_c0)):
        for k, v in res.items():
            row[f"{k}_{key}"] = v
    print(f"  [c9-core] {group[:36]:36} {name:34} n={n:>6,} |X|={len(X):>5,} core={res_c9['core']:>6,}"
          f" width={res_c9['width']:>2} T={res_c9['size_T']:>6,} S={res_c9['size_S']:>6,}"
          f" natT={res_nat['size_T']:>6,} natS={res_nat['size_S']:>6,} c0={len(c0):>6,} c0S={res_c0['size_S']:>6,} planted={planted:>6,}"
          f" tau={'-' if tau is None else format(tau, ',')}"
          f" ok={'yes' if all(res[k] for res in (res_nat, res_c9, res_c0) for k in ('cover', 'agree', 'not_larger', 'no_removable')) else 'NO '}",
          flush=True)
    return row


def _instance_job(name: str, args) -> dict:
    """Build instance ``name`` (with its own generator, as in car_almost_bipartite.py) and evaluate it."""
    for nm, group, build in cab.instances(args.max_n, args.quick):
        if nm == name:
            rng = cc.instance_rng(cab.SEED, name)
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
        known = [r for r in grows if r["tau"] is not None]
        out[g] = {
            "instances": len(grows),
            "checks_ok": sum(all(r[f"{k}_{key}"] for key in ("nat", "c9", "c0")
                                 for k in ("cover", "agree", "not_larger", "no_removable")) for r in grows),
            "core_empty": sum(r["exact_c9"] for r in grows),
            "max_core": max(r["core_c9"] for r in grows),
            "max_width": max(r["width_c9"] for r in grows),
            "improved_c9": sum(r["size_S_c9"] < r["size_T_c9"] for r in grows),
            "saved_c9": sum(r["size_T_c9"] - r["size_S_c9"] for r in grows),
            "improved_nat": sum(r["size_S_nat"] < r["size_T_nat"] for r in grows),
            "saved_nat": sum(r["size_T_nat"] - r["size_S_nat"] for r in grows),
            "tau_known": len(known),
            "optimal_c9": sum(r["size_S_c9"] == r["tau"] for r in known),
            "max_ratio_tau_c9": max((r["size_S_c9"] / r["tau"] for r in known if r["tau"]), default=1.0),
            "below_planted_c9": sum(r["size_S_c9"] < r["planted"] for r in grows),
            "max_ratio_planted_c9": max(r["size_S_c9"] / r["planted"] for r in grows if r["planted"]),
            "c0_exact": sum(r["c0_exact"] for r in grows),
            "c0_opt": sum(r["size_c0"] == r["tau"] for r in known),
            "max_ratio_tau_c0": max((r["size_c0"] / r["tau"] for r in known if r["tau"]), default=1.0),
            "improved_c0": sum(r["size_S_c0"] < r["size_T_c0"] for r in grows),
            "saved_c0": sum(r["size_T_c0"] - r["size_S_c0"] for r in grows),
            "holds_additive": sum(bool(r["holds_additive"]) for r in grows if r["holds_additive"] is not None),
            "eval_additive": sum(r["holds_additive"] is not None for r in grows),
            "holds_ratio": sum(bool(r["holds_ratio"]) for r in grows if r["holds_ratio"] is not None),
            "eval_ratio": sum(r["holds_ratio"] is not None for r in grows),
            "single_layer_optimal": sum(bool(r["single_layer_optimal"]) for r in grows if r["single_layer_optimal"] is not None),
            "eval_single_layer": sum(r["single_layer_optimal"] is not None for r in grows),
            "exact_solves": sum(r["exact_solves"] for r in grows),
            "holds_planted": sum(bool(r["holds_planted"]) for r in grows if r["exact_solves"]),
            "holds_tau": sum(bool(r["holds_tau"]) for r in known if r["exact_solves"]),
            "tau_known_exact": sum(1 for r in known if r["exact_solves"]),
        }
    return out


def print_table(summary: dict) -> None:
    header = (f"{'family':46} {'inst':>5} {'ok':>4} {'empty':>6} {'maxcore':>8} {'width':>6} {'impr':>5} {'saved':>6}"
              f" {'tau?':>5} {'opt':>5} {'max S/tau':>10} {'<plant':>7} {'max S/pl':>9} {'exact':>6} {'hold(pl)':>9}"
              f" {'tau?':>5} {'hold(tau)':>10}")
    print("\nCore-optimal step (c12) applied to the cover of c9")
    print(header)
    print("-" * len(header))
    for g, s in summary.items():
        print(f"{g[:46]:46} {s['instances']:>5} {s['checks_ok']:>4} {s['core_empty']:>6} {s['max_core']:>8} {s['max_width']:>6}"
              f" {s['improved_c9']:>5} {s['saved_c9']:>6} {s['tau_known']:>5} {s['optimal_c9']:>5} {s['max_ratio_tau_c9']:10.4f}"
              f" {s['below_planted_c9']:>7} {s['max_ratio_planted_c9']:9.4f} {s['exact_solves']:>6} {s['holds_planted']:>9}"
              f" {s['tau_known_exact']:>5} {s['holds_tau']:>10}")
    print("\nCover D u X of Theorem 1 (c0 with the supplied modulator, linear time) and the exact step applied to it")
    h2 = (f"{'family':46} {'inst':>5} {'exact':>6} {'tau?':>5} {'opt':>5} {'max c0/tau':>11} {'impr':>5} {'saved':>6}"
          f" {'add':>9} {'ratio':>9} {'single':>7}")
    print(h2)
    print("-" * len(h2))
    for g, s in summary.items():
        print(f"{g[:46]:46} {s['instances']:>5} {s['c0_exact']:>6} {s['tau_known']:>5} {s['c0_opt']:>5} {s['max_ratio_tau_c0']:11.4f}"
              f" {s['improved_c0']:>5} {s['saved_c0']:>6} {s['holds_additive']:>4}/{s['eval_additive']:<4} {s['holds_ratio']:>4}/{s['eval_ratio']:<4}"
              f" {s['single_layer_optimal']:>3}/{s['eval_single_layer']:<3}")
    print("exact = instances where the Hopcroft-Karp phases of c0 ended with a maximum matching (D minimum); opt, max c0/tau = among the instances")
    print("with tau known; impr/saved = the exact step on the cover of c0; add = |D u X| <= tau + |X|, ratio = |D u X| <= (1 + |X|/|D|) tau")
    print("(both among the exact instances with tau known); single = X empty, G bipartite, one layer: the natural order has |X| + nu(G - X) vertices")
    print("\nok = instances where S is a cover, agrees with T on the core, is not larger than T and has no removable vertex outside the core")
    print("(for both references); empty = instances with an empty core (S minimum); impr/saved = instances where S is smaller than the")
    print("cover of c9 and the vertices saved; opt, max S/tau = among the instances with tau known; <plant = |S| < |X| + nu(G - X);")
    print("exact = instances whose bipartite solves of the natural order all ended with a maximum matching; hold(pl), hold(tau) = among")
    print("those, |S| <= planted + (t - 1)(|X| + |W|) and |S| <= tau + (t - 1)(|X| + |W|) for the natural-order reference")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="sizes 200 and 1000 only")
    ap.add_argument("--max-n", type=int, default=20_000, help="largest instance size (default 20000)")
    ap.add_argument("--exact-max-k", type=int, default=8,
                    help="exact optimum by enumeration when the modulator has at most this many vertices (default 8)")
    cc.add_timeout_argument(ap)
    args = ap.parse_args()

    started = time.time()
    rows: list[dict] = []
    skipped: list[str] = []
    names = [(name, group) for name, group, _ in cab.instances(args.max_n, args.quick)]
    with cc.InstanceRunner(args.timeout) as runner:
        for name, group in names:
            row = runner.run(_instance_job, name, args)
            if row is None:
                print(f"  [c9-core] {group[:36]:36} {name:34} skipped (more than {args.timeout:g} s)", flush=True)
                skipped.append(name)
            else:
                rows.append(row)
    summary = summarise(rows)

    out = cc.OUT_DIR
    cols = list(rows[0].keys()) if rows else []
    with (out / "car_c9_core_optimal.csv").open("w", encoding="utf-8") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(f"\"{r[c]}\"" if c == "group" else ("" if r[c] is None else str(r[c])) for c in cols) + "\n")
    scols = list(next(iter(summary.values())).keys()) if summary else []
    with (out / "car_c9_core_optimal_summary.csv").open("w", encoding="utf-8") as fh:
        fh.write("group," + ",".join(scols) + "\n")
        for g, s in summary.items():
            fh.write(f"\"{g}\"," + ",".join(str(s[c]) for c in scols) + "\n")
    (out / "car_c9_core_optimal.json").write_text(json.dumps(
        {"salvador_version": cc.__version__, "environment": cc.environment(), "seed": cab.SEED,
         "phases": DEFAULT_LAYER_PHASES, "max_width": treewidth_dp.DEFAULT_MAX_WIDTH,
         "dp_budget": treewidth_dp.DEFAULT_DP_BUDGET, "exact_max_k": args.exact_max_k, "timeout": args.timeout,
         "skipped_instances": skipped, "summary": summary, "rows": rows,
         "elapsed_seconds": time.time() - started}, indent=2, default=str), encoding="utf-8")
    print_table(summary)


if __name__ == "__main__":
    main()
