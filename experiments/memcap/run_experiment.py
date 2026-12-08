"""Star memory-capacity experiment.

Topology: n GPUs, one switch that can store/copy/reduce. Up-links are wide
(25), down-links narrow (10), every edge costs 1, so the LP objective is just
total traffic and the down-links are the bottleneck.

AllGather baseline traffic: each GPU uploads its shard once (n units up) and
each GPU downloads the n-1 foreign shards (n(n-1) units down) = n**2.

Predicted cost of a GPU buffer smaller than one shard: a GPU's own shard has to
be at the GPU at t=0 and again at t=T. If the buffer only holds c < 1 of it, the
excess (1-c) has to be parked at the switch and pulled back in the last step.
The up-leg is free -- the shard is already being uploaded for everyone else --
so only the return trip costs, once per GPU:

    traffic(c) = n**2 + n * max(0, 1 - c)

A bound on the SWITCH buffer should not bite at all: nothing forces data to
wait there, because the LP's bandwidth rows are a budget over the whole horizon
rather than a per-step rate, so flow can stay in transit instead of resident.
"""

import json
import os
import sys
import time

import numpy as np

from optccl.config import Config
from optccl.dw import _master_rows
from optccl.errors import OptcclError, RmpInfeasibleError
from optccl.solver import all_gather_lp, make_gurobi_env
from optccl.topology_spec import build_base_topology

OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "memcap_out"
)
SW = ("sw", 1)
T = 4
UP_BW, DN_BW = 25, 10


def spec(n, gpu_cap=None, sw_cap=None):
    comps = []
    for i in range(1, n + 1):
        c = {"id": ["g", i], "capabilities": ["gpu"]}
        if gpu_cap is not None:
            c["capacity"] = gpu_cap
        comps.append(c)
    sw = {"id": ["sw", 1], "capabilities": ["storage", "copy", "reduce"]}
    if sw_cap is not None:
        sw["capacity"] = sw_cap
    comps.append(sw)

    edges, bcs = [], []
    for i in range(1, n + 1):
        edges.append({"src": ["g", i], "dst": ["sw", 1], "cost": 1})
        edges.append({"src": ["sw", 1], "dst": ["g", i], "cost": 1})
        bcs.append({"name": f"up_{i}", "edges": [[["g", i], ["sw", 1]]], "bound": UP_BW})
        bcs.append({"name": f"dn_{i}", "edges": [[["sw", 1], ["g", i]]], "bound": DN_BW})
    return {
        "format": "optccl-topology-spec",
        "components": comps,
        "nics": [],
        "edges": edges,
        "bandwidth_constraints": bcs,
    }


def audit(top, R, w):
    """Every master row's realized LHS, rebuilt the way dw.py symmetrizes it.

    Verifies the reported solution against the whole master -- bandwidth rows
    included -- and hands back the capacity rows' realized residency.
    """
    g = top.construct(T)
    edgelist = list(g.edges())
    etoi = {((i, j), t): idx for idx, ((i, t), (j, _)) in enumerate(edgelist)}
    rows = _master_rows(top, T, R, etoi)
    A = np.zeros((len(rows), g.size()))
    for r, row in enumerate(rows):
        for idx, coeff in row.coeffs.items():
            A[r, idx] = coeff

    lhs = np.zeros(len(rows))
    for ec in top.ECs:
        o = ec.gpus[0]
        wvec = np.array(
            [w.get((ei, ej, t, o), 0.0) for ((ei, t), (ej, _)) in edgelist]
        )
        Asym = np.zeros_like(A)
        for shift in range(len(ec.gpus)):
            for i, ((ei, t1), (ej, _)) in enumerate(edgelist):
                src = (ec.shift_fn(ei, shift), ec.shift_fn(ej, shift))
                Asym[:, i] += A[:, etoi[(src, t1)]]
        lhs += Asym @ wvec

    worst = 0.0
    for row, got in zip(rows, lhs):
        worst = max(worst, got - row.rhs)
    peak_cap = max(
        (got for row, got in zip(rows, lhs) if row.name.startswith("capacity")),
        default=0.0,
    )
    return worst, peak_cap


def run(n, gpu_cap=None, sw_cap=None):
    data = spec(n, gpu_cap, sw_cap)
    top = build_base_topology(data)
    cfg = Config()
    cfg.time_steps = T
    cfg.rate_retry_max = 0
    R = 2 * (n - 1) / DN_BW  # generous: bandwidth must not be what binds
    t0 = time.time()
    try:
        res = all_gather_lp(top, R=R, cfg=cfg, gurobi_env=make_gurobi_env(cfg))
    except (RmpInfeasibleError, OptcclError) as e:
        return {
            "n": n,
            "gpu_cap": gpu_cap,
            "sw_cap": sw_cap,
            "feasible": False,
            "error": type(e).__name__,
            "wall": time.time() - t0,
        }
    violation, peak = audit(top, R, res["w"])
    return {
        "n": n,
        "gpu_cap": gpu_cap,
        "sw_cap": sw_cap,
        "feasible": True,
        "traffic": res["objective_value"],
        "baseline": n * n,
        "predicted": n * n + n * max(0.0, 1.0 - (gpu_cap if gpu_cap is not None else 9)),
        "peak_residency": peak,
        "worst_violation": violation,
        "n_ecs": len(top.ECs),
        "wall": time.time() - t0,
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["probe"]:
        for n in (4, 6, 8, 10):
            r = run(n)
            print(
                f"n={n:<3} traffic={r.get('traffic', 0):8.4f} "
                f"baseline={n * n:<5} ecs={r.get('n_ecs')} "
                f"viol={r.get('worst_violation', 0):.2e} {r['wall']:.1f}s"
            )
        raise SystemExit(0)

    GPU_CAPS = [2.0, 1.5, 1.25, 1.0, 0.9, 0.75, 0.6, 0.5, 0.4, 0.25, 0.1]
    SW_CAPS = [4.0, 2.0, 1.0, 0.5, 0.25, 0.0]
    NS = [4, 6, 8]

    out = {"T": T, "up_bw": UP_BW, "dn_bw": DN_BW, "gpu": [], "switch": []}
    for n in NS:
        base = run(n)
        assert base["feasible"], f"n={n} baseline infeasible"
        out["gpu"].append(dict(base, gpu_cap=None))
        print(f"n={n} baseline traffic {base['traffic']:.4f} (n^2={n * n})")
        for c in GPU_CAPS:
            r = run(n, gpu_cap=c)
            out["gpu"].append(r)
            print(
                f"  gpu cap {c:<5} traffic {r.get('traffic', float('nan')):8.4f} "
                f"pred {r.get('predicted', float('nan')):8.4f} "
                f"resid {r.get('peak_residency', float('nan')):6.4f} "
                f"viol {r.get('worst_violation', 0):.1e} {r['wall']:.1f}s"
            )
        for c in SW_CAPS:
            r = run(n, sw_cap=c)
            out["switch"].append(r)
            print(
                f"  sw  cap {c:<5} traffic {r.get('traffic', float('nan')):8.4f} "
                f"resid {r.get('peak_residency', float('nan')):6.4f} "
                f"viol {r.get('worst_violation', 0):.1e} {r['wall']:.1f}s"
            )

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "star_exp.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote", path)
