"""car/ capped matching routine of c0 and c9: the bound of the truncated Koenig cover.

The Lean module ``AlmostBip.Certified`` (repository ``perfect``) states, for a matching ``M`` of
``G - X`` and a cover ``D`` of ``G - X``:

* ``certified_ratio``     ``|D| <= rho |M|``  gives  ``|D u X| <= rho |C| + |X|`` for every cover ``C``
                          (``|M|`` is a lower bound on ``|C \\ X|``);
* ``truncated_ratio``     if ``M`` has no augmenting path with at most ``2k - 1`` edges, the covers
                          ``K_j = (tops outside T_0..T_j) u B_1..B_j u T_j``, ``j = 1..k``, of Koenig's
                          construction cut at depth ``j`` are covers with ``|K_j| = |M| + |B_j|``, the
                          layers ``B_j`` are disjoint sets of matched vertices, so one of them has
                          ``|K_j| <= (1 + 1/k) |M| <= (1 + 1/k) nu(G - X)``.

``salvador.bipartite_peel.bipartite_cover`` keeps the smallest of the full Koenig cover and the covers
``K_1..K_{phases+1}`` (both sides as top). After ``p`` Hopcroft--Karp phases from a maximal matching, the
shortest augmenting path has at least ``2p + 3`` edges, so ``k = p + 1``. For ``p`` in 0, 1, 2, 4, 8 phases
on the bipartite graph ``G - X`` of every instance of car_almost_bipartite.py (same generators, same seed),
this script reports:

* ``valid``     ``D`` covers ``G - X``;
* ``M``, ``D``, ``nu``   the matching size, the cover size and the maximum matching size ``nu = tau(G - X)``;
* ``rho_M``     ``|D| / |M|`` (the certified ratio of the instance), ``rho_nu`` ``= |D| / nu``;
* ``bound``     ``|D| <= (1 + 1/(p + 1)) |M|``;
* ``cut``       the level ``j`` of the cover that was kept (0: the full Koenig cover);

Run from the repository root:

    python car/car_truncated_konig.py
    python car/car_truncated_konig.py --quick
    python car/car_truncated_konig.py --max-n 5000

Outputs (in car/): car_truncated_konig.json and car_truncated_konig.csv (one row per instance and p).
"""

from __future__ import annotations

import argparse
import json
import time

import networkx as nx

import car_common as cc
import car_almost_bipartite as cab
from salvador import bipartite_peel

PHASES = (0, 1, 2, 4, 8)


def run_instance(name: str, group: str, G: nx.Graph, X: list[int], args) -> list[dict]:
    G.remove_edges_from(nx.selfloop_edges(G))
    Xs = set(X)
    rest = [v for v in G if v not in Xs]
    H = G.subgraph(rest)
    assert nx.is_bipartite(H), name
    adj = {v: set(H[v]) for v in H}
    side: dict = {}
    for comp in nx.connected_components(H):
        sub = H.subgraph(comp)
        side.update(nx.bipartite.color(sub))
    nu = len(nx.bipartite.maximum_matching(H, top_nodes=[v for v in H if side[v] == 0 and H[v]])) // 2 \
        if H.number_of_edges() else 0
    rows = []
    for p in PHASES:
        info: dict = {}
        D = bipartite_peel.bipartite_cover(adj, side, p, info)
        valid = all(u in D or v in D for u in adj for v in adj[u])
        Msz = info["matching"]
        rho_M = len(D) / Msz if Msz else 1.0
        rows.append({
            "instance": name, "group": group, "n": G.number_of_nodes(), "X": len(X), "phases": p,
            "valid": valid, "M": Msz, "D": len(D), "nu": nu, "rho_M": round(rho_M, 6),
            "rho_nu": round(len(D) / nu, 6) if nu else 1.0, "bound": len(D) * (p + 1) <= (p + 2) * Msz,
            "cut": info.get("cut_level", 0), "exact": info["exact"],
        })
    return rows


def _instance_job(name: str, args) -> list[dict]:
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
                print(f"  [truncated] {name:34} skipped (more than {args.timeout:g} s)", flush=True)
                skipped.append(name)
            else:
                rows.extend(res)
    print("\nTruncated Koenig cover of G - X: |D| against the matching M and the maximum matching nu")
    print("phases  inst  valid  bound  max|D|/|M|  max|D|/nu  exact  cut>0")
    print("-" * 70)
    summary = {}
    for p in PHASES:
        sel = [r for r in rows if r["phases"] == p]
        if not sel:
            continue
        s = {"inst": len(sel), "valid": sum(r["valid"] for r in sel), "bound": sum(r["bound"] for r in sel),
             "max_rho_M": max(r["rho_M"] for r in sel), "max_rho_nu": max(r["rho_nu"] for r in sel),
             "exact": sum(r["exact"] for r in sel), "cut": sum(1 for r in sel if r["cut"] > 0)}
        summary[p] = s
        print(f"{p:6d}  {s['inst']:4d}  {s['valid']:5d}  {s['bound']:5d}  {s['max_rho_M']:10.4f}  "
              f"{s['max_rho_nu']:9.4f}  {s['exact']:5d}  {s['cut']:5d}")

    out = cc.OUT_DIR
    cols = list(rows[0].keys()) if rows else []
    with (out / "car_truncated_konig.csv").open("w", encoding="utf-8") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(f"\"{r[c]}\"" if c in ("group", "instance") else str(r[c]) for c in cols) + "\n")
    (out / "car_truncated_konig.json").write_text(json.dumps(
        {"salvador_version": cc.__version__, "environment": cc.environment(), "seed": cab.SEED,
         "phases": list(PHASES), "timeout": args.timeout,
         "skipped_instances": skipped, "summary": summary, "rows": rows,
         "elapsed_seconds": time.time() - started}, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
