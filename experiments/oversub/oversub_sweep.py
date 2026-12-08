#!/usr/bin/env python3
"""Does spine oversubscription gate the copy+reduce payoff?

The intuition that says yes: a thin spine is the binding tier, so whatever a
capability does further down cannot matter. The intuition that says no: `mcast`
makes *both* tiers capable, so narrowing the spine narrows the very link the
spine's own copy and reduce relieve -- oversubscription hands capability more
to do, not less.

This settles it by bisecting each (mix, variant, oversub) cell for its own
achievable rate and reporting the gain `R_plain / R_mcast`. Measurement is by
rate bisection only: no per-group load is read off an emitted schedule, since
the LP is a feasibility oracle at rate R and has no reason to shrink a group
that is not binding.

    python tools/analysis/oversub_sweep.py                  # sweep, then plot
    python tools/analysis/oversub_sweep.py --from-csv       # re-plot, no solves

The ceiling each cell is measured against is the cut model's, computed from the
workload spec rather than hardcoded: a capability removes only fan-out or
fan-in shaped bytes, so a mix's best possible gain is its plain per-GPU volume
over its capability-relieved volume. For a mix with no All-to-All that reduces
to 2(m-1)/m, the star result, with m the collective's group size.
"""

import argparse
import csv
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "lib"))

import cutmodel  # noqa: E402
import lpprobe  # noqa: E402

DEFAULT_OUTDIR = os.path.join(REPO_ROOT, "oversub_out")
SPEC_DIR = os.path.join(REPO_ROOT, "mix_out_place", "specs")

# Mixes worth sweeping, and the oversubscription ratios each is swept over.
# `tp` is leaf-local -- its collectives never cross the spine -- so it is the
# control: any movement in its gain is measurement noise, not architecture.
GRID = {"moe": (1, 2, 4, 8), "tp_dp": (1, 2, 4, 8),
        "fsdp": (1, 2, 4, 8), "tp": (1, 4)}

# Series styling. Hues are the house categorical order from
# tools/scaling/plot_scaling.py, checked for CVD separation as a 4-slot
# categorical palette (worst adjacent pair protan dE 12.1).
SERIES = {
    "fsdp":  {"color": "#2a78d6", "marker": "o", "label": "fsdp"},
    "tp_dp": {"color": "#eb6834", "marker": "s", "label": "tp_dp"},
    "tp":    {"color": "#1f9e8f", "marker": "^", "label": "tp (control)"},
    "moe":   {"color": "#8c5bd6", "marker": "D", "label": "moe"},
}
INK = "#000000"


def load_style():
    p = os.path.join(REPO_ROOT, "experiments", "scaling", "plot_scaling.py")
    spec = importlib.util.spec_from_file_location("plot_scaling", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_gen_topo():
    return lpprobe.load_gen_topo()


def ceiling(mix):
    """Best gain the cut model allows this mix, from its own spec.

    Per-GPU volume in each direction, plain against capability-relieved:
    copy cuts a fan-out half's egress to one copy, reduce cuts a fan-in half's
    ingress to one, and All-to-All bytes are untouchable in both directions.
    """
    demands = cutmodel.demands_from_workload(
        os.path.join(SPEC_DIR, f"{mix}_plain_16.json"))
    plain = cap_up = cap_dn = 0.0
    for d in demands:
        for half, amount in cutmodel._mix_halves(d):
            if half == "p":                     # one destination per byte
                plain += amount
                cap_up += amount
                cap_dn += amount
                continue
            every = amount * (d.members - 1)    # every peer must get/send it
            plain += every
            cap_up += amount if half == "a" else every
            cap_dn += amount if half == "r" else every
    return plain / max(cap_up, cap_dn)


def spec_for(mix, variant, oversub, outdir, gt, n=16, g=4, link=25.0):
    """Write the topology and workload for one cell; return the workload path."""
    b = {"ring": link, "sw_up": link, "sw_dn": link}
    b["spine_up"] = b["spine_dn"] = link * (g / oversub)
    tname = f"topo_{variant}_os{oversub:g}.json"
    json.dump(gt.gen(n, variant, "twotier", b, gpus_per_node=g),
              open(os.path.join(outdir, tname), "w"), indent=1)
    wl = json.load(open(os.path.join(SPEC_DIR, f"{mix}_{variant}_16.json")))
    wl["topology"] = tname
    p = os.path.join(outdir, f"{mix}_{variant}_os{oversub:g}.json")
    json.dump(wl, open(p, "w"), indent=1)
    return p


def threshold(wl, seed, outdir, rtol=0.01, timeout=300):
    """Smallest feasible R, bracketed out from `seed` then bisected."""
    tmp = os.path.join(outdir, "probe.json")
    n = [0]

    def ok(R):
        n[0] += 1
        f, _ = lpprobe.multi_feasible(lpprobe.optccl_cmd(), wl, R, tmp,
                                      timeout=timeout)
        return f

    hi = seed
    for _ in range(12):
        r = ok(hi)
        if r is None:
            return None, n[0]
        if r:
            break
        hi *= 1.6
    lo = hi / 1.6
    for _ in range(12):
        r = ok(lo)
        if r is None or not r:
            break
        hi, lo = lo, lo / 1.6
    while hi - lo > rtol * hi:
        mid = 0.5 * (lo + hi)
        r = ok(mid)
        if r is None:
            break
        if r:
            hi = mid
        else:
            lo = mid
    return hi, n[0]


def sweep(args):
    gt = load_gen_topo()
    rows = []
    for mix, osubs in GRID.items():
        seed = 30.0
        for osub in osubs:
            cell = {"mix": mix, "oversub": osub, "ceiling": round(ceiling(mix), 4)}
            for variant in ("plain", "mcast"):
                wl = spec_for(mix, variant, osub, args.outdir, gt)
                R, nprobe = threshold(wl, seed, args.outdir, rtol=args.rtol,
                                      timeout=args.solve_timeout)
                cell[variant] = round(R, 4) if R else ""
                if R:
                    seed = R
                print(f"  {mix:6s} os={osub:g} {variant:6s} R={R} "
                      f"({nprobe} probes)", flush=True)
            if cell["plain"] and cell["mcast"]:
                cell["gain"] = round(cell["plain"] / cell["mcast"], 4)
            rows.append(cell)
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["mix", "oversub", "plain", "mcast", "gain", "ceiling"])
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["oversub"] = float(r["oversub"])
        for k in ("plain", "mcast", "gain", "ceiling"):
            r[k] = float(r[k]) if r.get(k) else None
    return rows


def figure(rows, path, dpi=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = load_style()
    by_mix = {}
    for r in rows:
        if r.get("gain"):
            by_mix.setdefault(r["mix"], []).append((r["oversub"], r["gain"]))
    ceilings = {r["mix"]: r["ceiling"] for r in rows if r.get("ceiling")}

    with plt.rc_context(style.PAPER_RC):
        fig, ax = plt.subplots(figsize=(5.0, 3.4))

        # The ceilings are predictions, so they go down first and recessive.
        for mix, c in sorted(ceilings.items()):
            if mix == "tp":          # coincides with tp_dp; drawn once
                continue
            ax.axhline(c, color=SERIES[mix]["color"], linewidth=0.9,
                       linestyle=(0, (4, 2)), alpha=0.55, zorder=1)
        ax.axhline(1.0, color=INK, linewidth=0.8, linestyle=":", zorder=1)

        # tp_dp and tp sit on the same value at every point, so tp is drawn as
        # bare markers on top of tp_dp's line rather than a second line nobody
        # can separate.
        for mix in ("fsdp", "tp_dp", "moe"):
            if mix not in by_mix:
                continue
            x, y = zip(*sorted(by_mix[mix]))
            s = SERIES[mix]
            ax.plot(x, y, color=s["color"], linewidth=2.0, marker=s["marker"],
                    markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                    zorder=3, label=s["label"])
        if "tp" in by_mix:
            x, y = zip(*sorted(by_mix["tp"]))
            s = SERIES["tp"]
            ax.plot(x, y, color=s["color"], linestyle="none", marker=s["marker"],
                    markersize=8, markerfacecolor="white",
                    markeredgecolor=s["color"], markeredgewidth=1.6,
                    zorder=4, label=s["label"])

        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xticklabels(["1:1", "2:1", "4:1", "8:1"])
        ax.set_xlim(0.82, 11.0)
        ax.set_ylim(0.95, 1.99)
        ax.set_yticks([1.0, 1.2, 1.4, 1.6, 1.8])
        ax.set_xlabel("Spine oversubscription")
        ax.set_ylabel("Copy + reduce gain over pass-through")
        ax.set_title("Capability payoff vs oversubscription, 16 GPUs (4 × 4)",
                     color=INK, pad=6)
        ax.grid(True, axis="y", zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK, direction="out")

        # Direct labels where each series is unambiguous, rather than at the
        # right edge where three of them converge.
        ax.annotate("fsdp", (2, 1.875), textcoords="offset points",
                    xytext=(2, 9), color=SERIES["fsdp"]["color"], fontsize=8.5,
                    fontweight="bold")
        ax.annotate("tp_dp", (2, 1.501), textcoords="offset points",
                    xytext=(2, 9), color=SERIES["tp_dp"]["color"], fontsize=8.5,
                    fontweight="bold")
        ax.annotate("moe", (2, 1.0), textcoords="offset points",
                    xytext=(3, 8), color=SERIES["moe"]["color"], fontsize=8.5,
                    fontweight="bold")
        ax.annotate("ceiling 1.105", (8, ceilings.get("moe", 1.105)),
                    textcoords="offset points", xytext=(16, -3),
                    color=SERIES["moe"]["color"], fontsize=7.5, ha="left")
        ax.annotate("spine binds\nfor both", (8, 1.5015),
                    textcoords="offset points", xytext=(16, 10), fontsize=7.5,
                    color=SERIES["fsdp"]["color"], linespacing=1.3,
                    arrowprops=dict(arrowstyle="-",
                                    color=SERIES["fsdp"]["color"],
                                    linewidth=0.6))

        # The empty band between moe and tp_dp is the only region no series
        # crosses, so the legend goes there rather than over fsdp's descent.
        leg = ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.17),
                        frameon=True)
        leg.get_frame().set_linewidth(0.6)

        fig.text(0.0, -0.075,
                 "Dashed lines are the cut model's ceiling per mix, computed "
                 "from the workload spec. Gains are R_plain / R_mcast, each "
                 "bisected to 1%. tp is leaf-local and never crosses the "
                 "spine, so its markers land on tp_dp and any movement in them "
                 "is measurement noise.",
                 fontsize=7, color=INK, linespacing=1.35, wrap=True)
        fig.tight_layout()
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-csv", action="store_true",
                    help="plot the saved CSV instead of re-solving")
    ap.add_argument("--rtol", type=float, default=0.01)
    ap.add_argument("--solve-timeout", type=float, default=300)
    ap.add_argument("-d", "--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--fig", default=os.path.join(REPO_ROOT, "oversub_payoff.png"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    csvp = os.path.join(args.outdir, "oversub_sweep.csv")

    rows = read_csv(csvp) if args.from_csv else sweep(args)
    if not args.from_csv:
        write_csv(rows, csvp)
        rows = read_csv(csvp)

    figure(rows, args.fig)
    print(f"\n{csvp}\n{args.fig}\n")
    print(f"{'mix':7s} {'ceiling':>8s} " +
          " ".join(f"{f'{o:g}:1':>8s}" for o in (1, 2, 4, 8)))
    for mix in GRID:
        g = {r["oversub"]: r["gain"] for r in rows if r["mix"] == mix}
        c = next((r["ceiling"] for r in rows if r["mix"] == mix), None)
        cells = " ".join(f"{g[o]:8.3f}" if g.get(o) else f"{'-':>8s}"
                         for o in (1, 2, 4, 8))
        print(f"{mix:7s} {c:8.3f} {cells}")


if __name__ == "__main__":
    main()
