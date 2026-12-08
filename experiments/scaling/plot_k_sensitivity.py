#!/usr/bin/env python3
"""How step_schedule_K distorts the reported latency, against a hand-derived truth.

The star topology has a closed-form AllGather latency. Every GPU's only ingress
is one switch downlink, and AllGather makes it receive the other n-1 GPUs' data
-- all distinct bytes, so nothing about the switch can shrink it:

    latency = (n - 1) * D / link_bandwidth          (n=8: 7 * 100 GB / 25 = 28 s)

That holds for a pass-through and a multicast switch alike. Any deviation the
solver reports is scheduling overhead, not algorithm quality, which makes this
the right place to see what K actually does.

K is the number of steps each tree is drained over (wfq.py admits
``x_tau / (K * C)`` chunks per step). Too small and one pipeline-fill step is a
large fraction of the schedule; too large and the rate falls below one chunk per
step and quantization takes over. The useful range depends on the chunk size,
which is why both are swept here.

Theorem 10 of the tech report bounds the schedule by two K-dependent terms --
K*C/(R*b_min), growing in K, and 2T/K, shrinking in K -- and Theorem 4 picks
the K that balances them:

    K* = sqrt(2 * T * R * b_min / C)

which is drawn as a vertical line per panel. It is a bound-balancing choice, not
a predicted minimum, so the empirical dip need not sit on it; the line is there
to show whether the two agree.

    python tools/scaling/plot_k_sensitivity.py
    python tools/scaling/plot_k_sensitivity.py -n 16 --chunk-sizes 500 5
"""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ps = load_sibling("plot_scaling")


# Ingress links per GPU: the star has only the switch downlink; the ring adds
# both ring neighbours. That product with the link bound is the whole bound.
INGRESS_LINKS = {"star": 1, "ring": 3}

# LP depth every solve below runs at. K* depends on it, so the two must agree.
LP_DEPTH = 4

KSTAR_COLOR = "#6a3d9a"


def expected_latency(family, n, data_kB, link_bw):
    """(n-1) * D / total ingress bandwidth -- derivable without the solver."""
    return (n - 1) * (data_kB / 1e6) / (INGRESS_LINKS[family] * link_bw)


def kstar(R, link_bw, C_kB, T=LP_DEPTH):
    """Theorem 4's K = sqrt(2*T*R*b_min / C), balancing Theorem 10's two terms.

    R in s, link_bw in GB/s, C in kB -- so R*b_min is GB and C must be too.
    Variant-independent only while R is: see the call site in plot().
    """
    return math.sqrt(2 * T * R * link_bw / (C_kB / 1e6))


def solve(job):
    family, variant, C, K, spec, tmpdir, collective = job
    cfg = ps.derived_config(
        None, {"step_schedule_K": K, "uniform_chunk_size": C},
        tempfile.mkdtemp(dir=tmpdir),
    )
    out = os.path.join(tmpdir, f"{family}_{variant}_{C}_{K}.json")
    proc = subprocess.run(
        ps.optccl_cmd() + ["run", collective, spec, "1", "-T", str(LP_DEPTH),
                           "-o", out, "-q", "--config", cfg],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    if proc.returncode != 0 or not os.path.exists(out):
        print(f"[FAIL] {family}:{variant} C={C} K={K}", file=sys.stderr)
        return job, None
    with open(out) as fh:
        return job, json.load(fh)["measured_latency_s"]


def collect(args, tmpdir):
    gen_topo = ps.load_gen_topo()
    bounds = {"ring": args.link_bound, "sw_up": args.link_bound,
              "sw_dn": args.link_bound}
    specs = {}
    for family in args.topologies:
        for variant in args.variants:
            path = os.path.join(tmpdir, f"{family}_{variant}_{args.n}.json")
            with open(path, "w") as fh:
                json.dump(gen_topo.gen(args.n, variant, family, bounds), fh)
            specs[family, variant] = path

    jobs = [(f, v, C, K, specs[f, v], tmpdir, args.collective)
            for f in args.topologies for C in args.chunk_sizes
            for v in args.variants for K in args.ks]
    print(f"{len(jobs)} solves...", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        return {j[:4]: lat for j, lat in pool.map(solve, jobs)}


def cache_key(args):
    return (args.collective, args.n, args.link_bound,
            tuple(args.topologies), tuple(args.variants),
            tuple(args.chunk_sizes), tuple(args.ks))


def load_cache(args):
    if args.force or not os.path.exists(args.cache):
        return None
    with open(args.cache) as fh:
        blob = json.load(fh)
    if blob.get("key") != list(map(list_or_scalar, cache_key(args))):
        return None
    return {(f, v, C, K): lat for f, v, C, K, lat in blob["rows"]}


def save_cache(args, data):
    with open(args.cache, "w") as fh:
        json.dump({"key": list(map(list_or_scalar, cache_key(args))),
                   "rows": [[f, v, C, K, lat] for (f, v, C, K), lat in data.items()]},
                  fh)


def list_or_scalar(v):
    return list(v) if isinstance(v, tuple) else v


def plot(data, args, expected, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogFormatterSciNotation

    cols = [(f, C) for f in args.topologies for C in args.chunk_sizes]
    with plt.rc_context(ps.PAPER_RC):
        fig, axes = plt.subplots(2, len(cols), figsize=(3.3 * len(cols), 5.2),
                                 squeeze=False)

        for col, (family, C) in enumerate(cols):
            chunks = args.data_kB / C
            exact = expected[family]
            # One K* covers both variants: T, C and b_min are identical (the
            # specs differ only in the switch's capabilities list, not in any
            # edge or bound), and R is the shared ingress bound. Asymmetric
            # links would split R per variant -- and with it K*.
            ks = kstar(exact, args.link_bound, C)
            for row in (0, 1):
                ax = axes[row][col]
                seen = []
                for variant in args.variants:
                    spec = ps.VARIANTS[variant]
                    pts = [(K, data.get((family, variant, C, K))) for K in args.ks]
                    pts = [(k, v) for k, v in pts if v is not None]
                    if not pts:
                        continue
                    xs, lat = zip(*pts)
                    seen.extend(lat)
                    ys = lat if row == 0 else [
                        max(abs(v / exact - 1) * 100, 1e-4) for v in lat]
                    ax.plot(xs, ys, color=spec["color"], linestyle=spec["dash"],
                            linewidth=1.4, marker=spec["marker"], markersize=4.5,
                            markeredgecolor=ps.INK, markeredgewidth=0.4,
                            label=spec["label"], zorder=3)

                ax.set_xscale("log")
                ax.set_xlabel("step_schedule_K")
                if row == 0:
                    ax.axhline(exact, color=ps.INK, linestyle=(0, (4, 3)),
                               linewidth=1.2, zorder=2,
                               label=f"exact: {exact:.4g} s")
                    ax.set_ylabel("AlgLatency (s)")
                    ax.set_title(f"{family.title()}  ·  {C} kB chunks",
                                 color=ps.INK, pad=4)
                    # Frame the data, not the axis origin -- the overhead being
                    # measured is often under 1% of the value itself.
                    lo, hi = min(seen + [exact]), max(seen + [exact])
                    span = max(hi - lo, exact * 0.004)
                    ax.set_ylim(lo - 0.25 * span, hi + 0.85 * span)
                else:
                    ax.set_yscale("log")
                    ax.set_ylabel("error vs exact (%)")
                    ax.set_ylim(1e-3, 100)
                ax.axvline(ks, color=KSTAR_COLOR, linestyle=(0, (5, 2, 1, 2)),
                           linewidth=1.2, zorder=2,
                           label=f"$K^\\star$ = {ks:,.0f}")
                # K past the chunk count cannot keep a chunk per step.
                if chunks <= max(args.ks):
                    ax.axvspan(chunks, max(args.ks) * 1.3, color="#d62728",
                               alpha=0.07, zorder=1)
                    ax.annotate("rate < 1\nchunk/step", (chunks, 0.5),
                                xycoords=("data", "axes fraction"),
                                xytext=(4, 0), textcoords="offset points",
                                fontsize=7, color="#a3211f", va="center")
                ax.set_xlim(min(args.ks) * 0.7, max(args.ks) * 1.3)
                ax.xaxis.set_major_formatter(LogFormatterSciNotation())
                ax.grid(axis="y", zorder=0)
                ax.set_axisbelow(True)
                ax.tick_params(colors=ps.INK, direction="out")
                ax.legend(loc="upper left" if row == 0 else "lower left")

        fig.tight_layout(rect=(0, 0.075, 1, 1))
        fig.text(0.5, 0.012, args.caption, ha="center", va="bottom", fontsize=8,
                 color=ps.INK, wrap=True)
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=8, help="GPUs per topology (default: 8)")
    ap.add_argument("--topologies", nargs="+", default=["star", "ring"],
                    choices=list(INGRESS_LINKS))
    ap.add_argument("--collective", default="all_gather")
    ap.add_argument("--variants", nargs="+", default=["plain", "mcast"])
    ap.add_argument("--chunk-sizes", nargs="+", type=int, default=[500, 5],
                    help="uniform_chunk_size values to facet over (default: 500 5)")
    ap.add_argument("--link-bound", type=float, default=25.0)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--force", action="store_true", help="re-solve, ignoring the cache")
    ap.add_argument("--cache", default=None)
    # Defaults carry -n so two sweeps never overwrite each other.
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    out_dir = os.path.join(REPO_ROOT, "scaling_out")
    args.out = args.out or os.path.join(out_dir, f"k_sensitivity_n{args.n}.png")
    args.cache = args.cache or os.path.join(out_dir, f"k_sensitivity_n{args.n}.json")
    args.ks = [20 * 2**i for i in range(14)]
    try:
        from optccl.config import load_config

        args.data_kB = load_config(None).total_data_size
    except Exception:
        args.data_kB = 100_000_000

    D = args.data_kB / 1e6
    expected = {f: expected_latency(f, args.n, args.data_kB, args.link_bound)
                for f in args.topologies}
    terms = "; ".join(
        f"{f} {args.n - 1}x{D:g} GB / ({INGRESS_LINKS[f]}x{args.link_bound:g}) "
        f"= {expected[f]:.4g} s" for f in args.topologies)
    args.caption = (
        f"Reported AllGather latency vs step_schedule_K at {args.n} GPUs, against "
        f"the exact ingress bound (n-1)*D / (ingress links x BW) -- {terms}. Both "
        f"switch types must hit the same value; everything above the dashed line "
        f"is scheduling overhead. The vertical line is Theorem 4's "
        f"K* = sqrt(2*T*R*b_min / C) at T = {LP_DEPTH}.")
    for f in args.topologies:
        print(f"exact {f}: ({args.n}-1) * {D:g} GB / ({INGRESS_LINKS[f]} x "
              f"{args.link_bound:g} GB/s) = {expected[f]:.4g} s")
        for C in args.chunk_sizes:
            print(f"  K* (T={LP_DEPTH}, C={C} kB) = "
                  f"{kstar(expected[f], args.link_bound, C):,.0f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    data = load_cache(args)
    if data is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data = collect(args, tmpdir)
        save_cache(args, data)
    else:
        print(f"reusing {args.cache} (--force to re-solve)")

    combos = [(f, C, v) for f in args.topologies for C in args.chunk_sizes
              for v in args.variants]
    print(f"\n{'K':>8}" + "".join(f"{f[:2] + ':' + v + ' C' + str(C):>18}"
                                  for f, C, v in combos))
    nearest = {(f, C): min(args.ks, key=lambda K, f=f, C=C: abs(
        math.log(K / kstar(expected[f], args.link_bound, C))))
        for f in args.topologies for C in args.chunk_sizes}
    for K in args.ks:
        row = f"{K:>8}"
        for f, C, v in combos:
            lat = data.get((f, v, C, K))
            row += ("{:>18}".format("-") if lat is None else
                    f"{lat:11.3f}s{(lat / expected[f] - 1) * 100:+6.2f}%")
        hits = [f"{f}:C{C}" for (f, C), k in nearest.items() if k == K]
        print(row + ("  <- K* " + ", ".join(hits) if hits else ""))

    print("\nwrote " + plot(data, args, expected, args.out))


if __name__ == "__main__":
    main()
