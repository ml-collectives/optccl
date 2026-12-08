#!/usr/bin/env python3
"""Where does switch copy/reduce start to pay off? Sweep the switch's share of
a GPU's cut and watch the payoff appear.

`cutmodel`'s first corollary says that under uniform links the AllReduce gain
from a copy+reduce switch is

    T_plain / T_mcast  =  1 + sigma * (n - 2) / n,     sigma = c / (P + c)

where `P` is a GPU's direct-link capacity and `c` the switch's. `sigma` is the
switch's share of the GPU's cut: 1 on a star (the switch is the only way out),
`1/3` on a stock 25 GB/s ring (two ring links plus the uplink), tending to 0 as
the GPU's own links take over.

This sweeps `sigma` by varying the direct-link bandwidth at a fixed switch
bandwidth, and at each point asks the LP for each variant's own achievable rate
(via `-r`, see `lpprobe`) rather than letting `optccl` pick one copy-blind
target for all of them. The prediction is a straight line in `sigma`; the LP
either sits on it or does not.

    python tools/analysis/payoff_sweep.py --gpus 8
    python tools/analysis/payoff_sweep.py --gpus 8 --family fc
    python tools/analysis/payoff_sweep.py --gpus 8 --collective all_gather
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "lib"))

import cutmodel  # noqa: E402
import lpprobe  # noqa: E402

DEFAULT_OUTDIR = os.path.join(REPO_ROOT, "payoff_out")
# Direct-link bandwidths to sweep, at a switch fixed to --sw-bw. Chosen to
# spread sigma across (0, 1) rather than to spread the bandwidth evenly.
DEFAULT_LINKS = [1.5625, 3.125, 6.25, 12.5, 25, 50, 100, 200]
SERIES = ("plain", "copyonly", "reduceonly", "mcast")


def load_style():
    """Reuse plot_scaling's palette so a variant keeps its colour everywhere."""
    path = os.path.join(REPO_ROOT, "experiments", "scaling", "plot_scaling.py")
    spec = importlib.util.spec_from_file_location("plot_scaling", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sweep(args, gen_topo, base_cmd):
    rows = []
    for b in args.links:
        bounds = {"ring": b, "sw_up": args.sw_bw, "sw_dn": args.sw_bw}
        for variant in args.series:
            spec = os.path.join(args.outdir, "specs",
                                f"{args.family}_{variant}_{args.gpus}_b{b:g}.json")
            with open(spec, "w") as fh:
                json.dump(gen_topo.gen(args.gpus, variant, args.family, bounds),
                          fh, indent=2)
                fh.write("\n")

            model = cutmodel.branches_from_spec(spec, args.gpus)
            model.D = args.data_GB
            pred = cutmodel.bound(model, args.collective)
            direct = next((br for br in model.branches if br.name == "direct"), None)
            P = direct.dn if direct else 0.0
            sigma = args.sw_bw / (P + args.sw_bw)

            T = lpprobe.time_steps_for(args.family, variant, args.gpus,
                                            args.time_steps)
            tmp = os.path.join(args.outdir, "tmp",
                               f"{args.family}_{variant}_{args.gpus}_{b:g}.json")
            lp, verdict = lpprobe.lp_latency(
                base_cmd, spec, args.collective, T, pred["latency"],
                args.data_GB, tmp, args.tol, args.solve_timeout)
            print(f"[{verdict:8s}] {args.family}:{variant} b={b:g} "
                  f"sigma={sigma:.3f} bound={pred['latency']:.4f}s"
                  + (f" lp={lp:.4f}s" if lp else "")
                  + f"  binding={','.join(pred['binding'])}", flush=True)
            rows.append({
                "family": args.family, "variant": variant, "gpus": args.gpus,
                "link_bw": b, "sw_bw": args.sw_bw, "sigma": round(sigma, 6),
                "P": P, "T": T, "verdict": verdict,
                "predicted_s": round(pred["latency"], 4),
                "lp_s": round(lp, 4) if lp else "",
                "binding": "|".join(pred["binding"]),
            })
    return rows


def gains(rows, key):
    """{sigma: {variant: gain over plain}} for `key` in ('predicted_s','lp_s')."""
    by_sigma = {}
    for r in rows:
        if r[key] != "":
            by_sigma.setdefault(r["sigma"], {})[r["variant"]] = float(r[key])
    out = {}
    for sigma, vals in by_sigma.items():
        base = vals.get("plain")
        if base:
            out[sigma] = {v: base / t for v, t in vals.items() if t}
    return out


def figure(rows, args, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = load_style()
    V, INK = style.VARIANTS, style.INK

    pred, meas = gains(rows, "predicted_s"), gains(rows, "lp_s")
    sigmas = sorted(pred)

    with plt.rc_context(style.PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), squeeze=False)
        ax_lat, ax_gain = axes[0]

        # Left: absolute latency. Lines are the cut bound, markers the LP.
        for variant in args.series:
            spec = V[variant]
            pts = [(r["sigma"], r["predicted_s"]) for r in rows
                   if r["variant"] == variant]
            lp = [(r["sigma"], float(r["lp_s"])) for r in rows
                  if r["variant"] == variant and r["lp_s"] != ""]
            if pts:
                x, y = zip(*sorted(pts))
                ax_lat.plot(x, y, color=spec["color"], linestyle=spec["dash"],
                            linewidth=1.4, zorder=3, label=spec["label"])
            if lp:
                x, y = zip(*sorted(lp))
                ax_lat.plot(x, y, color=spec["color"], linestyle="none",
                            marker=spec["marker"], markersize=5,
                            markeredgecolor=INK, markeredgewidth=0.4, zorder=4)
        ax_lat.set_yscale("log")
        ax_lat.set_ylabel("Latency (s)")

        # Right: the gain each capability buys, against the law's straight line.
        for variant in args.series:
            if variant == "plain":
                continue
            spec = V[variant]
            x = [s for s in sigmas if variant in pred[s]]
            ax_gain.plot(x, [pred[s][variant] for s in x], color=spec["color"],
                         linestyle=spec["dash"], linewidth=1.4, zorder=3,
                         label=spec["label"])
            xm = [s for s in sorted(meas) if variant in meas[s]]
            if xm:
                ax_gain.plot(xm, [meas[s][variant] for s in xm],
                             color=spec["color"], linestyle="none",
                             marker=spec["marker"], markersize=5,
                             markeredgecolor=INK, markeredgewidth=0.4, zorder=4)
        ax_gain.axhline(1.0, color=INK, linewidth=0.8, linestyle=":", zorder=1)
        ax_gain.set_ylabel(f"Speedup over pass-through")
        ax_gain.set_ylim(0.95, max(2.05, 1.05 * max(
            (g for d in pred.values() for g in d.values()), default=2)))

        for ax in (ax_lat, ax_gain):
            ax.set_xlabel(r"switch share of a GPU's cut, $\sigma$")
            ax.set_xlim(0, 1.02)
            ax.tick_params(colors=INK, direction="out")
            ax.grid(axis="y", zorder=0)
            ax.set_axisbelow(True)
            ax.legend(loc="upper left", fontsize=7)

        ax_lat.set_title("Latency", color=INK, pad=4)
        ax_gain.set_title(f"Capability payoff, n={args.gpus}", color=INK, pad=4)

        cap = (f"{style.FAMILIES[args.family]} + one switch, "
               f"{args.collective.replace('_', ' ')}, n={args.gpus}, "
               f"switch {args.sw_bw:g} GB/s each way; direct-link bandwidth "
               f"swept to move $\\sigma=c/(P{{+}}c)$. Lines: cut bound. "
               f"Markers: LP at that variant's own achievable rate. "
               f"Dotted: no gain.")
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        fig.text(0.5, 0.012, cap, ha="center", va="bottom", fontsize=7,
                 color=INK, linespacing=1.35, wrap=True)
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--family", default="ring", choices=["ring", "fc"],
                    help="needs a direct branch to sweep (star has none)")
    ap.add_argument("--collective", default="all_reduce",
                    choices=sorted(cutmodel.HALVES))
    ap.add_argument("--series", nargs="+", default=list(SERIES),
                    choices=list(SERIES))
    ap.add_argument("--links", type=float, nargs="+", default=DEFAULT_LINKS,
                    help="direct-link bandwidths to sweep, GB/s")
    ap.add_argument("--sw-bw", type=float, default=25.0,
                    help="switch bandwidth each way, GB/s (held fixed)")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("-T", "--time-steps", type=int, default=None)
    ap.add_argument("--solve-timeout", type=float, default=None)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("-d", "--outdir", default=DEFAULT_OUTDIR)
    args = ap.parse_args()

    for sub in ("specs", "tmp"):
        os.makedirs(os.path.join(args.outdir, sub), exist_ok=True)
    args.data_GB = lpprobe.data_size_GB()

    rows = sweep(args, lpprobe.load_gen_topo(), lpprobe.optccl_cmd())
    stem = f"payoff_{args.family}_{args.collective}_n{args.gpus}"
    csv_path = os.path.join(args.outdir, stem + ".csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    png = figure(rows, args, os.path.join(args.outdir, stem + ".png"))
    print(f"\nwrote {csv_path}\n      {png}")


if __name__ == "__main__":
    main()
