"""car/ first layer of c9 built from a proper colouring of G - X (the modulator X supplied).

Theorem ``thm:c9`` of the paper (Lean: ``AlmostBip.c9_almost_bip``) needs the first layer to contain every
edge of ``G - X``. The breadth-first majority colouring of c9 does not guarantee that. With the modulator
supplied, ``salvador.bipartite_peel.bipartite_layers(..., modulator=X)`` builds the first layer from a
breadth-first parity colouring of every component of ``G - X`` (so that, ``G - X`` being bipartite, it
contains every edge of ``G - X``), and the later layers by the majority colouring.

For every instance of car_almost_bipartite.py (same generators, same seed) this script runs the layers of
every component in the natural order, solved with ``bipartite_cover`` (8 phases), with the modulator
(seeded) and without it (majority), and reports:

* ``miss_seeded``, ``miss_majority``  number of edges of ``G - X`` that are not in the first layer;
* ``t``                               largest number of layers of a component (seeded);
* ``S``                               size of the cover of the natural order (seeded); ``valid`` if it covers ``G``;
* ``exact``                           every bipartite solve ended with a maximum matching;
* ``holds``                           (exact runs) ``|S| <= |X| + nu(G - X) + (t - 1) |X|``, the bound of
                                      Theorem thm:c9 with the cover ``D u X`` of ``G`` in place of ``C``.

Run from the repository root:

    python car/car_seeded_layers.py
    python car/car_seeded_layers.py --quick

Outputs (in car/): car_seeded_layers.json and car_seeded_layers.csv.
"""

from __future__ import annotations

import argparse
import json
import time

import networkx as nx

import car_common as cc
import car_almost_bipartite as cab
from salvador import bipartite_peel

PHASES = 8


def _natural(adj, modulator):
    G = nx.Graph()
    G.add_nodes_from(adj)
    G.add_edges_from((u, v) for u, nb in adj.items() for v in nb)
    selected: set = set()
    t = 0
    exact = True
    layer0_edges: set = set()
    order = list(adj)
    for comp in nx.connected_components(G):
        if len(comp) < 2:
            continue
        comp_order = [v for v in order if v in comp]
        layers = bipartite_peel.bipartite_layers(adj, comp, comp_order, modulator)
        t = max(t, len(layers))
        if layers:
            lay0 = layers[0][0]
            layer0_edges |= {frozenset((u, v)) for u, nb in lay0.items() for v in nb}
        st = {"exact": True}
        selected |= bipartite_peel._solve_order(layers, tuple(range(len(layers))), PHASES, st)
        exact = exact and st["exact"]
    return selected, t, exact, layer0_edges


def run_instance(name: str, group: str, G: nx.Graph, X: list[int], args) -> dict:
    G.remove_edges_from(nx.selfloop_edges(G))
    Xs = set(X)
    H = G.subgraph([v for v in G if v not in Xs])
    assert nx.is_bipartite(H), name
    adj = {v: set(G[v]) for v in G}
    hedges = {frozenset(e) for e in H.edges}
    side = {}
    for comp in nx.connected_components(H):
        side.update(nx.bipartite.color(H.subgraph(comp)))
    nu = len(nx.bipartite.maximum_matching(H, top_nodes=[v for v in H if side[v] == 0 and H[v]])) // 2 \
        if H.number_of_edges() else 0
    S, t, exact, l0 = _natural(adj, Xs)
    _, t_maj, _, l0_maj = _natural(adj, None)
    valid = all(u in S or v in S for u, v in G.edges)
    return {
        "instance": name, "group": group, "n": G.number_of_nodes(), "X": len(X), "nu": nu,
        "miss_seeded": len(hedges - l0), "miss_majority": len(hedges - l0_maj),
        "t": t, "t_majority": t_maj, "S": len(S), "valid": valid, "exact": exact,
        "holds": (len(S) <= len(X) + nu + (t - 1) * len(X)) if exact else None,
    }


def _instance_job(name: str, args) -> dict:
    for nm, group, build in cab.instances(args.max_n, args.quick):
        if nm == name:
            rng = cc.instance_rng(cab.SEED, name)
            G, X = build(rng)
            return run_instance(name, group, G, X, args)
    raise KeyError(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="sizes 200 and 1000 only")
    ap.add_argument("--max-n", type=int, default=20_000, help="largest instance size (default 20000)")
    cc.add_timeout_argument(ap)
    args = ap.parse_args()

    started = time.time()
    rows: list[dict] = []
    skipped: list[str] = []
    names = [(name, group) for name, group, _ in cab.instances(args.max_n, args.quick)]
    with cc.InstanceRunner(args.timeout) as runner:
        for name, group in names:
            res = runner.run(_instance_job, name, args)
            if res is None:
                print(f"  [seeded] {name:34} skipped (more than {args.timeout:g} s)", flush=True)
                skipped.append(name)
            else:
                rows.append(res)
    ex = [r for r in rows if r["exact"]]
    print("\nFirst layer of c9 with the modulator supplied (seeded) and without it (majority)")
    print(f"instances                              {len(rows)}")
    print(f"valid covers                           {sum(r['valid'] for r in rows)}")
    print(f"first layer has all of G - X, seeded   {sum(r['miss_seeded'] == 0 for r in rows)}")
    print(f"first layer has all of G - X, majority {sum(r['miss_majority'] == 0 for r in rows)}")
    print(f"largest number of edges of G - X missing from the first layer, seeded   "
          f"{max((r['miss_seeded'] for r in rows), default=0)}")
    print(f"largest number of edges of G - X missing from the first layer, majority "
          f"{max((r['miss_majority'] for r in rows), default=0)}")
    print(f"exact runs                             {len(ex)}")
    print(f"bound of thm:c9 holds on exact runs    {sum(bool(r['holds']) for r in ex)} / {len(ex)}")

    out = cc.OUT_DIR
    cols = list(rows[0].keys()) if rows else []
    with (out / "car_seeded_layers.csv").open("w", encoding="utf-8") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(f"\"{r[c]}\"" if c in ("group", "instance") else str(r[c]) for c in cols) + "\n")
    (out / "car_seeded_layers.json").write_text(json.dumps(
        {"salvador_version": cc.__version__, "environment": cc.environment(), "seed": cab.SEED,
         "phases": PHASES, "timeout": args.timeout, "skipped_instances": skipped, "rows": rows,
         "elapsed_seconds": time.time() - started}, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
