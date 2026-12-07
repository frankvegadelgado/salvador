"""car/ colouring agreement of the bipartite layers (c9) on almost-bipartite graphs.

The Lean statement ``c9_almost_bip`` (repository ``perfect``, module ``AlmostBip.Layers``) bounds the
cover of c9 by ``tau + (t - 1) |X|`` when layer 0 contains every edge of ``G - X``, layer 0 is solved
first, and every layer is solved exactly. Whether layer 0 contains every edge of ``G - X`` depends on
the breadth-first majority colouring of c9; this script measures it, on the instances of
car_almost_bipartite.py (same generators, same seed, same shuffled labels).

For every instance the layers of every connected component are built exactly as c9 builds them
(``salvador.bipartite_peel.bipartite_layers``, the vertex order of the shuffled graph) and:

* ``agree_all``        every component has all its edges of ``G - X`` in layer 0;
* ``missing``          number of edges of ``G - X`` that are not in layer 0;
* ``frac_layer0``      fraction of the edges of ``G - X`` that lie in layer 0;
* ``max_layers``       the largest number of layers of a component (t in the Lean bound);
* ``exact_natural``    every bipartite solve of the natural order (layer 0 first) ended with a
                       maximum matching (the exactness hypothesis of the Lean statement);
* ``size_natural``     size of the cover of the natural order, taken with the layers of all
                       components (not pruned);
* ``bound``            ``(max_layers - 1) |X|``; ``holds_tau`` is ``size_natural <= tau + bound``
                       (only where tau is known: |X| <= --exact-max-k) and ``holds_planted`` is
                       ``size_natural <= planted + bound`` with the certified upper bound
                       ``planted = |X| + nu(G - X)`` on tau.

Salvador is never given X. Run from the repository root:

    python car/car_c9_agreement.py                # sizes 200, 1000, 5000, 20000
    python car/car_c9_agreement.py --quick        # sizes 200 and 1000 only
    python car/car_c9_agreement.py --max-n 5000
    python car/car_c9_agreement.py --timeout 60   # skip instances taking more than 60 s

Outputs (in car/): car_c9_agreement.json, car_c9_agreement.csv (one row per instance) and
car_c9_agreement_summary.csv (one row per family).
"""

from __future__ import annotations

import argparse
import json
import time

import networkx as nx

import car_common as cc
import car_almost_bipartite as cab
from salvador import bipartite_peel
from salvador.algorithm import DEFAULT_LAYER_PHASES


def shuffled(G: nx.Graph, X: list[int], rng) -> tuple[nx.Graph, set[int]]:
    """The relabelling of car_almost_bipartite.shuffle_labels, with the modulator carried along."""
    nodes = list(G.nodes())
    perm = list(range(len(nodes)))
    rng.shuffle(perm)
    mapping = {v: perm[i] for i, v in enumerate(nodes)}
    return nx.relabel_nodes(G, mapping), {mapping[x] for x in X}


def run_instance(name: str, group: str, G: nx.Graph, X: list[int], rng, args) -> dict:
    G.remove_edges_from(nx.selfloop_edges(G))
    n, m = G.number_of_nodes(), G.number_of_edges()
    Xs = set(X)
    assert nx.is_bipartite(G.subgraph([v for v in G if v not in Xs])), name  # X is a modulator

    planted = cab.planted_upper_bound(G, X)
    tau = cab.exact_tau_modulator(G, X) if len(X) <= args.exact_max_k else None

    H, HX = shuffled(G, X, rng)
    adj = {v: set(H[v]) for v in H}
    order = list(adj)
    comps = [comp for comp in nx.connected_components(H) if len(comp) >= 2]
    comp_of = {v: i for i, comp in enumerate(comps) for v in comp}
    comp_orders: list[list] = [[] for _ in comps]
    for v in order:
        i = comp_of.get(v)
        if i is not None:
            comp_orders[i].append(v)

    gmx_edges = 0          # edges of G - X
    missing = 0            # edges of G - X not in layer 0
    layer0_edges = 0
    comps_with_gmx = 0
    comps_agree = 0
    max_layers = 0
    layers_total = 0
    cover: set = set()
    exact = True
    for comp, comp_order in zip(comps, comp_orders):
        layers = bipartite_peel.bipartite_layers(adj, comp, comp_order)
        L = len(layers)
        max_layers = max(max_layers, L)
        layers_total += L
        layer0 = layers[0][0] if layers else {}
        layer0_edges += sum(len(nb) for nb in layer0.values()) // 2
        c_gmx = c_missing = 0
        for u in comp:
            if u in HX:
                continue
            for v in adj[u]:
                if v in HX or u > v:
                    continue
                c_gmx += 1
                if v not in layer0.get(u, ()):
                    c_missing += 1
        gmx_edges += c_gmx
        missing += c_missing
        if c_gmx:
            comps_with_gmx += 1
            comps_agree += c_missing == 0
        st = {"exact": True}
        cover |= bipartite_peel._solve_order(layers, tuple(range(L)), DEFAULT_LAYER_PHASES, st)
        exact = exact and st["exact"]
    assert all(u in cover or v in cover for u, v in H.edges()), f"{name}: natural order is not a cover"

    bound = max(0, max_layers - 1) * len(X)
    size = len(cover)
    row = {
        "group": group, "name": name, "n": n, "m": m, "modulator": len(X),
        "components": len(comps), "components_with_gmx": comps_with_gmx, "components_agree": comps_agree,
        "gmx_edges": gmx_edges, "missing": missing,
        "frac_layer0": (1.0 - missing / gmx_edges) if gmx_edges else 1.0,
        "agree_all": missing == 0, "layer0_edges": layer0_edges,
        "max_layers": max_layers, "layers_total": layers_total,
        "exact_natural": exact, "size_natural": size, "tau": tau, "planted": planted, "bound": bound,
        "holds_tau": (size <= tau + bound) if tau is not None else None,
        "holds_planted": size <= planted + bound,
        "applicable": (missing == 0) and exact,
    }
    print(f"  [c9-agree] {group[:36]:36} {name:34} n={n:>6,} |X|={len(X):>5,} layers<={max_layers}"
          f" missing={missing:>5,}/{gmx_edges:<7,} agree={'yes' if missing == 0 else 'no '}"
          f" exact={'yes' if exact else 'no '} size={size:>6,} planted={planted:>6,}"
          f" tau={'-' if tau is None else format(tau, ',')}", flush=True)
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
        known = [r for r in grows if r["holds_tau"] is not None]
        out[g] = {
            "instances": len(grows),
            "agree_all": sum(r["agree_all"] for r in grows),
            "min_frac_layer0": min(r["frac_layer0"] for r in grows),
            "total_missing": sum(r["missing"] for r in grows),
            "max_layers": max(r["max_layers"] for r in grows),
            "exact_natural": sum(r["exact_natural"] for r in grows),
            "applicable": sum(r["applicable"] for r in grows),
            "applicable_holds_planted": sum(r["holds_planted"] for r in grows if r["applicable"]),
            "tau_known": len(known),
            "tau_known_applicable": sum(r["applicable"] for r in known),
            "applicable_holds_tau": sum(r["holds_tau"] for r in known if r["applicable"]),
            "holds_tau_all": sum(r["holds_tau"] for r in known),
            "seconds": 0.0,
        }
    return out


def print_table(summary: dict) -> None:
    header = (f"{'family':46} {'inst':>5} {'agree':>6} {'min frac0':>10} {'missing':>8} {'t max':>6} {'exact':>6}"
              f" {'applic.':>8} {'holds(pl)':>10} {'tau?':>5} {'holds(tau)':>11}")
    print("\nColouring agreement of c9: is every edge of G - X in layer 0?")
    print(header)
    print("-" * len(header))
    for g, s in summary.items():
        print(f"{g[:46]:46} {s['instances']:>5} {s['agree_all']:>6} {s['min_frac_layer0']:10.6f} {s['total_missing']:>8}"
              f" {s['max_layers']:>6} {s['exact_natural']:>6} {s['applicable']:>8} {s['applicable_holds_planted']:>10}"
              f" {s['tau_known_applicable']:>5} {s['applicable_holds_tau']:>11}")
    print("agree = instances with every edge of G - X in layer 0; frac0 = fraction of the edges of G - X in layer 0;")
    print("exact = every bipartite solve of the natural order ended with a maximum matching; applic. = agree and exact;")
    print("holds(pl) = size <= planted + (t - 1)|X| among the applicable instances; tau? = applicable instances with tau known,")
    print("holds(tau) = size <= tau + (t - 1)|X| among those")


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
                print(f"  [c9-agree] {group[:36]:36} {name:34} skipped (more than {args.timeout:g} s)", flush=True)
                skipped.append(name)
            else:
                rows.append(row)
    summary = summarise(rows)

    out = cc.OUT_DIR
    cols = ["group", "name", "n", "m", "modulator", "components", "components_with_gmx", "components_agree",
            "gmx_edges", "missing", "frac_layer0", "agree_all", "layer0_edges", "max_layers", "layers_total",
            "exact_natural", "size_natural", "tau", "planted", "bound", "holds_tau", "holds_planted", "applicable"]
    with (out / "car_c9_agreement.csv").open("w", encoding="utf-8") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(f"\"{r[c]}\"" if c == "group" else ("" if r[c] is None else str(r[c])) for c in cols) + "\n")
    scols = list(next(iter(summary.values())).keys())
    with (out / "car_c9_agreement_summary.csv").open("w", encoding="utf-8") as fh:
        fh.write("group," + ",".join(scols) + "\n")
        for g, s in summary.items():
            fh.write(f"\"{g}\"," + ",".join(str(s[c]) for c in scols) + "\n")
    (out / "car_c9_agreement.json").write_text(json.dumps(
        {"salvador_version": cc.__version__, "environment": cc.environment(), "seed": cab.SEED,
         "phases": DEFAULT_LAYER_PHASES, "exact_max_k": args.exact_max_k, "timeout": args.timeout,
         "skipped_instances": skipped, "summary": summary, "rows": rows,
         "elapsed_seconds": time.time() - started}, indent=2, default=str), encoding="utf-8")
    print_table(summary)


if __name__ == "__main__":
    main()
