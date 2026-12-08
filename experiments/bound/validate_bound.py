#!/usr/bin/env python3
"""Test the cut bound against the LP, configuration by configuration.

`cutmodel.bound()` claims a latency lower bound. Two solves settle whether it
is right, and they are cheaper than a bisection:

    solve at (1 - tol) * bound   -- must be INFEASIBLE, or the bound is wrong
    solve at (1 + tol) * bound   -- feasible means the LP attains it

so each configuration lands in one of three verdicts:

    tight      lower infeasible, upper feasible -- bound is exact
    slack      upper infeasible -- the LP cannot reach the bound
    violated   lower feasible -- the bound is not a bound

`--bisect` follows up on anything that is not `tight` to find what the LP does
achieve, which is what separates "the model is too optimistic" from "the solver
left something on the table".

Why this matters for reading past sweeps: `optccl` auto-determines `R` from a
cut bound that does not model copy fan-out, so it hands every switch variant of
a topology the *same* target rate. A sweep that never passes `-r` therefore
cannot show a multicast switch beating a pass-through one even where the LP
can, and the result reads as "capabilities save traffic but not latency". Here
`R` is driven by the model instead, so the comparison is against each variant's
own achievable rate.

    python tools/analysis/validate_bound.py 4 8 --families ring star fc
    python tools/analysis/validate_bound.py 4 8 16 --collective all_gather --bisect
"""

import argparse
import concurrent.futures as cf
import csv
import importlib.util
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "lib"))

import cutmodel  # noqa: E402
import lpprobe  # noqa: E402

DEFAULT_OUTDIR = os.path.join(REPO_ROOT, "bound_out")
# Variants per family, in the order they should read in a table.
VARIANTS = ("nosw", "plain", "copyonly", "reduceonly", "mcast",
            "leafcap", "spinecap")
NOSW_FAMILIES = ("ring", "fc")
TWOTIER_ONLY = ("leafcap", "spinecap")


def bounds_for(args, family):
    """Link bounds for one family; twotier also needs its spine links."""
    bounds = dict(args.bounds)
    if family == "twotier":
        per_leaf = args.gpus_per_node / args.oversub
        bounds["spine_up"] = args.bounds["sw_up"] * per_leaf
        bounds["spine_dn"] = args.bounds["sw_dn"] * per_leaf
    return bounds


def run_one(job, args, base_cmd, gen_topo):
    family, variant, n = job
    tag = f"{family}:{variant} n={n}"
    spec = os.path.join(args.outdir, "specs",
                        f"{family}_{variant}_{n}{args.bound_slug}.json")
    with open(spec, "w") as fh:
        json.dump(gen_topo.gen(n, variant, family, bounds_for(args, family),
                               args.switches, args.sw_reduce,
                               args.gpus_per_node), fh, indent=2)
        fh.write("\n")

    # Two tiers need the link-group model: a leaf uplink carries both the
    # intra- and the inter-node traffic, so the branches are not independent.
    if family == "twotier":
        pred = cutmodel.twotier_bound(
            cutmodel.twotier_from_spec(spec, n, args.data_GB), args.collective)
    else:
        model = cutmodel.branches_from_spec(spec, n)
        model.D = args.data_GB
        pred = cutmodel.bound(model, args.collective)
    if not math.isfinite(pred["latency"]):
        return {"family": family, "variant": variant, "gpus": n,
                "verdict": "no-bound", "predicted_s": "", "lp_s": "",
                "binding": "", "T": "", "note": "cut model infeasible"}

    T = lpprobe.time_steps_for(family, variant, n, args.time_steps)
    tmp = os.path.join(args.outdir, "tmp", f"{family}_{variant}_{n}.json")
    R = pred["latency"] / args.data_GB
    lo_R, hi_R = R * (1 - args.tol), R * (1 + args.tol)

    note = ""
    lo_ok, err = lpprobe.feasible(base_cmd, spec, args.collective, lo_R, T, tmp,
                                  args.solve_timeout)
    hi_ok, err2 = (lpprobe.feasible(base_cmd, spec, args.collective, hi_R, T, tmp,
                                    args.solve_timeout)
                   if lo_ok is not None else (None, ""))
    if lo_ok is None or hi_ok is None:
        return {"family": family, "variant": variant, "gpus": n,
                "verdict": "error", "predicted_s": f"{pred['latency']:.4f}",
                "lp_s": "", "binding": "|".join(pred["binding"]), "T": T,
                "note": (err or err2)[:120]}

    if lo_ok:
        verdict, lp = "violated", None
    elif hi_ok:
        verdict, lp = "tight", pred["latency"]
    else:
        verdict, lp = "slack", None

    if lp is None and args.bisect:
        # A violated bound is below the truth, a slack one above it.
        lo, hi = (R * 0.25, lo_R) if lo_ok else (hi_R, R * 4.0)
        lp = lpprobe.bisect_rate(base_cmd, spec, args.collective, T, lo, hi,
                                 tmp, timeout=args.solve_timeout) * args.data_GB
    elif lp is None:
        note = "pass --bisect for the LP's actual rate"

    print(f"[{verdict:8s}] {tag}: bound={pred['latency']:.4f}s"
          + (f" lp={lp:.4f}s" if lp else "")
          + f"  binding={','.join(pred['binding'])}", flush=True)
    return {
        "family": family, "variant": variant, "gpus": n, "verdict": verdict,
        "predicted_s": f"{pred['latency']:.4f}",
        "lp_s": f"{lp:.4f}" if lp else "",
        "ratio": f"{lp / pred['latency']:.4f}" if lp else "",
        "binding": "|".join(pred["binding"]), "T": T, "note": note,
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sizes", type=int, nargs="*", default=[4, 8])
    ap.add_argument("--families", nargs="+", default=["ring", "star", "fc"],
                    choices=["ring", "star", "fc", "nvswitch", "twotier"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS),
                    choices=list(VARIANTS))
    ap.add_argument("--collective", default="all_reduce",
                    choices=sorted(cutmodel.HALVES))
    ap.add_argument("--tol", type=float, default=0.01,
                    help="fractional bracket around the bound (default 0.01)")
    ap.add_argument("--bisect", action="store_true",
                    help="find the LP's actual rate wherever the bound is not tight")
    ap.add_argument("--link-bound", type=float, default=25.0)
    ap.add_argument("--sw-up", type=float, default=None)
    ap.add_argument("--sw-dn", type=float, default=None)
    ap.add_argument("-S", "--switches", type=int, default=4)
    ap.add_argument("--sw-reduce", type=float, default=None)
    ap.add_argument("-g", "--gpus-per-node", type=int, default=4,
                    help="twotier only: GPUs behind each leaf (default 4)")
    ap.add_argument("--oversub", type=float, default=1.0,
                    help="twotier only: leaf->spine oversubscription (default 1)")
    ap.add_argument("-T", "--time-steps", type=int, default=None)
    ap.add_argument("--solve-timeout", type=float, default=None)
    ap.add_argument("-j", "--jobs", type=int, default=1)
    ap.add_argument("-d", "--outdir", default=None)
    args = ap.parse_args()

    gen_topo = lpprobe.load_gen_topo()
    args.bounds = {
        "ring": args.link_bound,
        "sw_up": args.sw_up if args.sw_up is not None else args.link_bound,
        "sw_dn": args.sw_dn if args.sw_dn is not None else args.link_bound,
    }
    args.bound_slug = gen_topo.bound_slug(
        args.bounds, args.switches, args.sw_reduce,
        args.gpus_per_node if "twotier" in args.families else None, args.oversub)
    args.outdir = args.outdir or DEFAULT_OUTDIR + (args.bound_slug or "")
    args.data_GB = lpprobe.data_size_GB()

    for sub in ("specs", "tmp"):
        os.makedirs(os.path.join(args.outdir, sub), exist_ok=True)

    jobs = [(f, v, n) for f in args.families for v in args.variants
            for n in sorted(args.sizes)
            if not (v == "nosw" and f not in NOSW_FAMILIES)
            and not (v in TWOTIER_ONLY and f != "twotier")
            and not (f == "ring" and n < 3)
            # twotier needs whole nodes and at least two of them
            and not (f == "twotier" and (n % args.gpus_per_node
                                         or n // args.gpus_per_node < 2))]
    base_cmd = lpprobe.optccl_cmd()

    if args.jobs > 1:
        with cf.ThreadPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(lambda j: run_one(j, args, base_cmd, gen_topo), jobs))
    else:
        rows = [run_one(j, args, base_cmd, gen_topo) for j in jobs]

    out = os.path.join(args.outdir, f"bound_{args.collective}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["family", "variant", "gpus", "verdict",
                                           "predicted_s", "lp_s", "ratio",
                                           "binding", "T", "note"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    tally = {}
    for r in rows:
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
    print(f"\n{out}\n" + "  ".join(f"{k}={v}" for k, v in sorted(tally.items())))


if __name__ == "__main__":
    main()
