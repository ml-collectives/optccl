#!/usr/bin/env python3
"""Do switch capabilities pay off more when several collectives run at once?

The intuition that says yes: capabilities cut traffic even where they do not
cut latency, so under contention -- where traffic *is* what binds -- they
should matter more. The intuition that says no: a capability only removes
bytes that are fan-out or fan-in shaped, so a mix containing All-to-All
carries a block of bytes no switch can touch, and the achievable gain is
diluted in proportion.

This settles it by running the LLM mixes from `gen_workload.py` through
`optccl multi solve --mode joint` against each switch variant, at each
variant's *own* achievable rate (`multi`'s auto-R is copy-blind the same way
the single-collective one is -- see `lpprobe`).

    python tools/analysis/mix_study.py --gpus 16 --family star
    python tools/analysis/mix_study.py --gpus 16 --family twotier -g 4 --oversub 4
"""

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "lib"))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "gen"))

import cutmodel  # noqa: E402
import gen_workload  # noqa: E402
import lpprobe  # noqa: E402

DEFAULT_OUTDIR = os.path.join(REPO_ROOT, "mix_out")
# On twotier, plain/copyonly/reduceonly/mcast set BOTH tiers alike; leafcap and
# spinecap give copy+reduce to one tier only, which is the comparison that says
# whether a parallelism strategy is served by its leaf or by the spine.
VARIANTS = ("plain", "copyonly", "reduceonly", "mcast", "leafcap", "spinecap")


def neutral_share(demands):
    """Fraction of a GPU's offered bytes that no capability can remove.

    All-to-All bytes have one destination each; AllGather/ReduceScatter bytes
    are the ones a switch can fan out or combine.
    """
    total = neutral = 0.0
    for d in demands:
        for half, amount in cutmodel._mix_halves(d):
            # `_mix_halves` reports All-to-All as bytes already summed over
            # destinations; the fan-out/fan-in halves report one contribution,
            # which every one of the m-1 peers must receive.
            bytes_ = amount if half == "p" else amount * (d.members - 1)
            total += bytes_
            if half == "p":
                neutral += bytes_
    return neutral / total if total else 0.0


def run_one(mix, variant, args, gen_topo, base_cmd):
    tag = f"{mix}:{variant}"
    topo_name = f"{args.family}_{variant}_{args.gpus}.json"
    topo = os.path.join(args.outdir, "specs", topo_name)
    bounds = dict(args.bounds)
    if args.family == "twotier":
        per_leaf = args.gpus_per_node / args.oversub
        bounds["spine_up"] = bounds["sw_up"] * per_leaf
        bounds["spine_dn"] = bounds["sw_dn"] * per_leaf
    with open(topo, "w") as fh:
        json.dump(gen_topo.gen(args.gpus, variant, args.family, bounds,
                               gpus_per_node=args.gpus_per_node), fh, indent=2)
        fh.write("\n")

    wl = os.path.join(args.outdir, "specs", f"{mix}_{variant}_{args.gpus}.json")
    with open(wl, "w") as fh:
        json.dump(gen_workload.build(mix, args.gpus, args.tp, topo_name), fh, indent=1)
        fh.write("\n")

    demands = cutmodel.demands_from_workload(wl)
    # The single-switch cut model covers star and nvswitch exactly. twotier's
    # tiers are coupled, so there the LP is the only ground truth and the
    # prediction is seeded from the plain run instead.
    pred = None
    if args.family in ("star", "nvswitch", "ring", "fc"):
        model = cutmodel.branches_from_spec(topo, args.gpus)
        pred = cutmodel.mix_bound(model, demands)["latency"]

    out = os.path.join(args.outdir, "tmp", f"{mix}_{variant}.json")
    seed = pred if pred is not None else args.seed_latency
    lp, verdict = lpprobe.multi_latency(base_cmd, wl, seed, out,
                                        tol=args.tol, timeout=args.solve_timeout)
    # tight/slack/violated only mean something against a bound. Where no cut
    # model covers the family the seed is just a starting guess, so the result
    # is a plain bisection and saying "violated" would imply a bound was wrong.
    if pred is None and verdict in ("slack", "violated"):
        verdict = "bisected"
    # `multi_latency` leaves `out` holding its last *probe*, which is not
    # necessarily the rate it returned. Re-solve once at that rate so the
    # attribution below describes the schedule the CSV reports.
    attrib = {}
    if lp:
        keep = os.path.join(args.outdir, "attrib", f"{mix}_{variant}.json")
        ok, _ = lpprobe.multi_feasible(base_cmd, wl, lp, keep,
                                       timeout=args.solve_timeout)
        if ok:
            with open(keep) as fh:
                attrib = json.load(fh).get("attribution", {}).get("combined", {})

    print(f"[{verdict:8s}] {tag}: "
          + (f"bound={pred:.4f}s " if pred is not None else "")
          + (f"lp={lp:.4f}s" if lp else "(no result)")
          + (f"  ovh={attrib['overhead']*100:.1f}% binds={attrib['ideal_bc']}"
             if attrib else ""), flush=True)
    return {
        "family": args.family, "mix": mix, "variant": variant, "gpus": args.gpus,
        "neutral_share": round(neutral_share(demands), 4),
        "predicted_s": round(pred, 4) if pred is not None else "",
        "lp_s": round(lp, 4) if lp else "", "verdict": verdict,
        # Which link group's volume sets the bound, and how far above it the
        # emitted step schedule lands. `overhead` is a ratio within one run --
        # the absolute figures scale with the rate the run was solved at, so
        # only compare them between variants solved at the same rate.
        "binds_on": attrib.get("ideal_bc", ""),
        "bottleneck_bc": attrib.get("bottleneck_bc", ""),
        "overhead": round(attrib["overhead"], 4) if attrib else "",
        "burstiness": (round(attrib["bottleneck_burstiness"], 4)
                       if attrib.get("bottleneck_burstiness") else ""),
        "n_steps": attrib.get("n_steps", ""),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", type=int, default=16)
    ap.add_argument("--family", default="star",
                    choices=["star", "nvswitch", "ring", "fc", "twotier"])
    ap.add_argument("--mixes", nargs="+", default=list(gen_workload.MIXES),
                    choices=list(gen_workload.MIXES))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS),
                    choices=list(VARIANTS))
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("-g", "--gpus-per-node", type=int, default=4)
    ap.add_argument("--oversub", type=float, default=1.0)
    ap.add_argument("--link-bound", type=float, default=25.0)
    ap.add_argument("--sw-up", type=float, default=None)
    ap.add_argument("--sw-dn", type=float, default=None)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--seed-latency", type=float, default=100.0,
                    help="starting guess where no cut model covers the family")
    ap.add_argument("--solve-timeout", type=float, default=None)
    ap.add_argument("-d", "--outdir", default=DEFAULT_OUTDIR)
    args = ap.parse_args()

    args.bounds = {
        "ring": args.link_bound,
        "sw_up": args.sw_up if args.sw_up is not None else args.link_bound,
        "sw_dn": args.sw_dn if args.sw_dn is not None else args.link_bound,
    }
    for sub in ("specs", "tmp", "attrib"):
        os.makedirs(os.path.join(args.outdir, sub), exist_ok=True)

    gen_topo = lpprobe.load_gen_topo()
    base_cmd = lpprobe.optccl_cmd()
    rows = [run_one(mix, v, args, gen_topo, base_cmd)
            for mix in args.mixes for v in args.variants]

    out = os.path.join(args.outdir, f"mix_{args.family}_{args.gpus}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{out}\n")
    base = {r["mix"]: r["lp_s"] for r in rows if r["variant"] == "plain"}
    print(f"{'mix':8s} {'neutral':>8s} " + " ".join(f"{v:>11s}" for v in args.variants))
    for mix in args.mixes:
        cells = []
        for v in args.variants:
            r = next((r for r in rows if r["mix"] == mix and r["variant"] == v), None)
            g = (base[mix] / r["lp_s"]) if r and r["lp_s"] and base.get(mix) else None
            cells.append(f"{g:10.3f}x" if g else f"{'-':>11s}")
        share = next(r["neutral_share"] for r in rows if r["mix"] == mix)
        print(f"{mix:8s} {share:8.2f} " + " ".join(cells))


if __name__ == "__main__":
    main()
