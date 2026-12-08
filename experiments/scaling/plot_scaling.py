#!/usr/bin/env python3
"""Scaling study: algorithmic bandwidth and latency vs GPU count.

Solves the same collective on the ring, star, fully-connected and NVSwitch
topology families at several GPU counts, then plots the metrics OptCCL reports in its result JSON
(`algorithmic_bandwidth_GBps`, `measured_latency_s`, `solve_time`) against the
GPU count, in the layout of Figure 4/5 of the OptCCL paper: one pair of panels
per topology, bars for AlgBW, lines for the per-GPU-count series, a boxed
legend in each panel, and a red X where a solve produced no algorithm.

    python tools/scaling/plot_scaling.py                 # 4 and 8 GPUs
    python tools/scaling/plot_scaling.py 4 8 16 32
    python tools/scaling/plot_scaling.py 4 8 --series ring
    python tools/scaling/plot_scaling.py 4 8 --metrics algbw latency time

Each topology gets its own panel: the ring and the star are alternative
designs, not competitors on a shared axis. Within a panel the lines/bars are
the switch variants, which *are* the direct comparison.

Topology specs come from tools/gen/gen_topo.py, so this shares the
single source of truth for the ring/star families.

Solver results are cached per (collective, series, n, T) under
<outdir>/results, so re-running to tweak the plots costs nothing. --force
re-solves.

Note on config: the default is OptCCL's own (./optccl.toml), NOT viz.toml.
viz.toml coarsens uniform_chunk_size to keep schedule files loadable, which
drifts the realized-latency numbers this script plots by up to ~1%.
"""

import argparse
import csv
import glob
import importlib.util
import json
import math
import os
import shutil
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GEN_TOPO = os.path.join(REPO_ROOT, "tools", "gen", "gen_topo.py")
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "optccl.toml")
DEFAULT_OUTDIR = os.path.join(REPO_ROOT, "scaling_out")

FAMILIES = {"ring": "Ring", "star": "Star", "fc": "Fully-connected",
            "nvswitch": "NVSwitch"}

# Switch variants — the series *within* a panel. Color, hatch, marker and dash
# are bound to the variant, so it reads the same in every panel and selecting a
# subset never repaints the survivors. Colors are the dataviz reference
# palette's first three categorical slots (validated for CVD on the adjacent
# pairlist); hatch is the print/CVD secondary channel the paper's figures use.
VARIANTS = {
    "plain": {
        "label": "Pass-through",
        "color": "#2a78d6",
        "hatch": "",
        "marker": "s",
        "dash": "-",
        "families": ("ring", "star", "fc", "nvswitch"),
    },
    "copyonly": {
        "label": "Copy only",
        "color": "#8c5bd6",
        "hatch": "..",
        "marker": "^",
        "dash": ":",
        "families": ("ring", "star", "fc", "nvswitch"),
    },
    "reduceonly": {
        "label": "Reduce only",
        "color": "#1f9e8f",
        "hatch": "\\\\",
        "marker": "o",
        "dash": (0, (3, 1, 1, 1)),
        "families": ("ring", "star", "fc", "nvswitch"),
    },
    "mcast": {
        "label": "Copy + reduce",
        "color": "#eb6834",
        "hatch": "xx",
        "marker": "D",
        "dash": "--",
        "families": ("ring", "star", "fc", "nvswitch"),
    },
    "nosw": {
        "label": "No switch",
        "color": "#1baf7a",
        "hatch": "//",
        "marker": "v",
        "dash": "-.",
        "families": ("ring", "fc"),
    },
}

METRICS = {
    "algbw": {
        "key": "algorithmic_bandwidth_GBps",
        "kind": "bar",
        "ylabel": "AlgBW (GB/s)",
        "csv": "algbw_GBps",
        "file": "algbw_vs_gpus",
    },
    "latency": {
        "key": "measured_latency_s",
        "kind": "line",
        "ylabel": "AlgLatency (s)",
        "csv": "latency_s",
        "file": "alglatency_vs_gpus",
    },
    # What the synthesized algorithm costs on the topology, before the step
    # schedule is laid out. `latency` adds the pipeline-fill and (on the paired
    # all_reduce path) phase-serialization overhead, which on these families
    # runs 25-40% and can reorder the variants -- so architecture claims belong
    # here, not there. Reported in microseconds; scaled to seconds.
    "ideal": {
        "key": "ideal_latency",
        "scale": 1e-6,
        "kind": "line",
        "ylabel": "Ideal AlgLatency (s)",
        "csv": "ideal_latency_s",
        "file": "ideallatency_vs_gpus",
    },
    "time": {
        "key": "solve_time",
        "kind": "line",
        "ylabel": "Synthesis Time (s)",
        "csv": "synthesis_s",
        "file": "synthtime_vs_gpus",
    },
    # The LP objective. AlgBW is capped by each GPU's ingress, which no switch
    # capability can reduce -- so on an ingress-bound collective a multicast
    # switch shows up here (less traffic moved) and nowhere else.
    "traffic": {
        "key": "objective_value",
        "kind": "bar",
        "ylabel": "Traffic (link-hops)",
        "csv": "link_hops",
        "file": "traffic_vs_gpus",
    },
}

INK = "#000000"
MISSING = "#d62728"  # the paper's red X for "no algorithm synthesized"

PAPER_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.edgecolor": INK,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "grid.color": "#9a9a9a",
    "grid.linestyle": ":",
    "grid.linewidth": 0.6,
    "legend.fontsize": 7.5,
    "legend.borderpad": 0.35,
    "legend.labelspacing": 0.25,
    "legend.handlelength": 1.9,
    "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.4,
    "legend.framealpha": 1.0,
    "legend.edgecolor": INK,
    "legend.fancybox": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def load_gen_topo():
    spec = importlib.util.spec_from_file_location("gen_topo", GEN_TOPO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def optccl_cmd():
    exe = shutil.which("optccl")
    if exe:
        return [exe]
    return [sys.executable, "-c", "from optccl.cli import main; main()"]


def derived_config(src, overrides, tmpdir):
    """A copy of the active config with [output] keys overridden.

    optccl has no CLI flags for these, and its defaults distort exactly what
    these plots measure -- see the K/chunk-size notes in the README. The copy
    lives in a private temp file because the source config may hold Gurobi WLS
    credentials.
    """
    src = src or (DEFAULT_CONFIG if os.path.exists(DEFAULT_CONFIG) else None)
    text = open(src).read() if src else ""

    for key, val in overrides.items():
        if re.search(rf"^\s*{key}\s*=", text, re.M):
            text = re.sub(rf"^\s*{key}\s*=.*$", f"{key} = {val}", text,
                          count=1, flags=re.M)
        elif re.search(r"^\s*\[output\]\s*$", text, re.M):
            text = re.sub(r"^(\s*\[output\]\s*)$", f"\\1\n{key} = {val}", text,
                          count=1, flags=re.M)
        else:
            text += f"\n[output]\n{key} = {val}\n"

    path = os.path.join(tmpdir, "config.toml")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as fh:
        fh.write(text)
    return path


def check_K(args):
    """K must stay at or below a tree's chunk count, or quantization takes over.

    wfq.py admits ``x_tau / (K * C)`` chunks per step, so K is really the number
    of steps each tree is drained over. Push K past the chunks the tree holds and
    the rate falls below one chunk per step, which is worse than a small K.
    """
    chunks = 100_000_000 / args.chunk_size
    try:
        from optccl.config import load_config

        chunks = load_config(args.config).total_data_size / args.chunk_size
    except Exception:
        pass
    if chunks % args.K:
        print(f"[warn] K={args.K:,} does not divide the {chunks:,.0f} chunks per "
              f"source; expect step-quantization overhead", file=sys.stderr)
    if args.K > chunks / 4:
        print(f"[warn] K={args.K:,} is large relative to {chunks:,.0f} chunks per "
              f"source; lower -K or -C so each tree keeps >= 1 chunk per step",
              file=sys.stderr)


def data_size_GB(args):
    """Bytes each GPU contributes, in GB -- the D of the tech report's bounds."""
    try:
        from optccl.config import load_config

        return load_config(args.config).total_data_size / 1e6
    except Exception:
        return 100.0


def min_link_bound(spec):
    """b_min: the slowest link in the topology, in GB/s.

    Read off the spec rather than args.bounds because the variants do not all
    carry the same links -- ring:nosw has no switch, so the switch bounds are
    not its minimum.
    """
    with open(spec) as fh:
        return min(bc["bound"] for bc in json.load(fh)["bandwidth_constraints"])


def k_star(R, b_min, C_kB, T):
    """Theorem 4's K* = sqrt(2*T*R*b_min / C), balancing Theorem 10's two terms.

    ``R`` is the synthesized algorithm's schedule length in seconds (the LP's
    rate value times D), ``b_min`` GB/s and ``C`` kB -- so R*b_min is GB and C
    is converted to match. Same formula plot_k_sensitivity.py draws as its
    vertical line, evaluated here per configuration instead of per panel.
    """
    return max(1, round(math.sqrt(2 * T * R * b_min / (C_kB / 1e6))))


def time_steps_for(family, variant, n, override, default_T=4):
    """nosw has no switch, so data crosses half the ring; T must cover that.

    With a switch every GPU is 2 hops away at any size, so the default holds.
    """
    if override is not None:
        return override
    if family == "ring" and variant == "nosw":
        return max(default_T, math.ceil(n / 2))
    return default_T


def config_for_K(args, K):
    """A config identical to the run's, with step_schedule_K set to K."""
    cached = args.k_configs.get(K)
    if cached is None:
        cached = derived_config(
            args.config,
            {"step_schedule_K": K, "uniform_chunk_size": args.chunk_size},
            tempfile.mkdtemp(dir=args.tmpdir),
        )
        args.k_configs[K] = cached
    return cached


def spec_path(outdir, family, variant, n, gen_topo, args):
    path = os.path.join(outdir, "specs",
                        f"{family}_{variant}_{n}{args.bound_slug}.json")
    with open(path, "w") as fh:
        json.dump(gen_topo.gen(n, variant, family, args.bounds,
                               args.switches, args.sw_reduce), fh, indent=2)
        fh.write("\n")
    return path


def solve(job, args, base_cmd):
    """Run one `optccl run`, escalating T while the LP reports infeasibility.

    Returns (result dict, T actually used), or (None, T) if every attempt failed.
    A too-small T shows up as "R is below the achievable rate", which points at
    -r but is really the time-expansion running out of depth.

    Under --k-star the single `run` is split into `solve` + `process`, because
    K* depends on the rate the LP settles at: the LP runs once, its R picks K*,
    and only the (cheap) scheduling half is re-run at that K.
    """
    family, variant, n, T0, spec, cache_glob = job
    tag = f"{family}:{variant} n={n}"

    hits = sorted(glob.glob(cache_glob))
    if hits and not args.force:
        print(f"[cache] {tag}")
        # The K is in the filename, so a cached row still reports the K it was
        # scheduled at rather than the -K default.
        args.k_used[(family, variant, n)] = int(
            re.search(r"_K(?:star)?(\d+)_", hits[0]).group(1)
        )
        with open(hits[0]) as fh:
            return json.load(fh), int(re.search(r"_T(\d+)_", hits[0]).group(1))

    for attempt in range(args.t_retries + 1):
        T = T0 + 2 * attempt
        out = re.sub(r"_T(?:\*|\d+)_", f"_T{T}_", cache_glob)
        print(f"[solve] {tag} (T={T})")
        if args.k_star:
            res = _solve_process_kstar(args, base_cmd, job, T, out, tag)
        else:
            res = _solve_run(args, base_cmd, job, T, out)
        if res is not None:
            if isinstance(res, str):
                err = ("timed out after "
                       f"{args.solve_timeout:,}s" if res == TIMED_OUT else res)
                break
            return res, T
        err = last_err or "LP infeasible at this depth"
        print(f"[retry] {tag}: infeasible at T={T}", file=sys.stderr)

    print(f"[FAIL]  {tag}: " + " | ".join(err.splitlines()[-3:]), file=sys.stderr)
    return None, T0


TIMED_OUT = "__timeout__"
last_err = ""  # solver stderr from the most recent failed attempt


def _invoke(base_cmd, argv, timeout=None):
    """Returns (ok, combined output). A timeout reads as a failed solve."""
    try:
        proc = subprocess.run(base_cmd + argv, cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, TIMED_OUT
    return proc.returncode == 0, (proc.stderr or proc.stdout).strip()


def _infeasible(err):
    return "below the collective's achievable rate" in err


def _solve_run(args, base_cmd, job, T, out):
    """One-shot `optccl run`. None = retry at a deeper T, str = fatal error."""
    _, _, _, _, spec, _ = job
    ok, err = _invoke(base_cmd, ["run", args.collective, spec, "1", "-T", str(T),
                                 "-o", out, "-q", "--config", args.solve_config],
                      timeout=args.solve_timeout)
    if ok and os.path.exists(out):
        with open(out) as fh:
            return json.load(fh)
    globals()["last_err"] = err
    return None if _infeasible(err) else err


def _solve_process_kstar(args, base_cmd, job, T, out, tag):
    """`optccl solve` once, then `optccl process` at Theorem 4's K*."""
    family, variant, n, _, spec, _ = job
    sol = os.path.join(
        args.outdir, "solves",
        f"{args.collective}_{family}_{variant}_{n}"
        f"{args.bound_slug}_T{T}.json",
    )
    if not (os.path.exists(sol) and not args.force):
        ok, err = _invoke(base_cmd, ["solve", args.collective, spec, "1", "-T", str(T),
                                     "-o", sol, "-q", "--config", args.solve_config],
                          timeout=args.solve_timeout)
        if not (ok and os.path.exists(sol)):
            globals()["last_err"] = err
            return None if _infeasible(err) else err

    with open(sol) as fh:
        meta = json.load(fh)["metadata"]
    # R is the schedule length the trees were packed against: the LP's rate
    # value (seconds per GB of each GPU's contribution) times that contribution.
    R_seconds = meta["rval"] * args.data_GB
    K = k_star(R_seconds, min_link_bound(spec), args.chunk_size, meta["T"])
    args.k_used[(family, variant, n)] = K
    print(f"[K*]    {tag}: R={R_seconds:,.2f}s T={meta['T']} -> K*={K:,}")

    out = out.replace("_Kstar*_", f"_Kstar{K}_")
    assert "*" not in out, f"unresolved wildcard in result path: {out}"
    ok, err = _invoke(base_cmd, ["process", sol, "-o", out, "-q",
                                 "--config", config_for_K(args, K)],
                      timeout=args.solve_timeout)
    if ok and os.path.exists(out):
        with open(out) as fh:
            return json.load(fh)
    return err or "process failed"


def collect(args, gen_topo):
    os.makedirs(os.path.join(args.outdir, "specs"), exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "results"), exist_ok=True)
    if args.k_star:
        os.makedirs(os.path.join(args.outdir, "solves"), exist_ok=True)

    jobs = []
    for family, variant in args.selected:
        for n in args.sizes:
            if family == "ring" and n < 3:
                continue
            T = time_steps_for(family, variant, n, args.time_steps)
            jobs.append((
                family,
                variant,
                n,
                T,
                spec_path(args.outdir, family, variant, n, gen_topo, args),
                os.path.join(
                    args.outdir,
                    "results",
                    f"{args.collective}_{family}_{variant}_{n}"
                    f"{args.bound_slug}"
                    # An explicit -T pins the depth, so the cache must be
                    # depth-specific: a T sweep would otherwise match whatever
                    # depth happened to be solved first and report it for every
                    # T. Without -T the depth is whatever succeeded, so glob it.
                    f"{f'_T{T}' if args.time_steps is not None else '_T*'}"
                    f"_K{'star*' if args.k_star else args.K}"
                    f"_C{args.chunk_size}.json",
                ),
            ))

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda j: solve(j, args, optccl_cmd()), jobs))

    data = {}
    for job, (res, T) in zip(jobs, results):
        if res is None:
            continue
        data[(job[0], job[1], job[2])] = {
            "T": T,
            **{k: _scaled(res.get(m["key"]), m.get("scale"))
               for k, m in METRICS.items()},
            "overhead": res.get("overhead"),
            "n_steps": res.get("n_steps"),
        }
    return data


def _scaled(v, scale):
    return v if (v is None or scale is None) else v * scale


def value(data, family, variant, n, metric):
    d = data.get((family, variant, n))
    return None if d is None else d.get(metric)


def yscale_for(values, choice):
    """The paper log-scales the panel whose data spans decades; match that."""
    if choice != "auto":
        return choice
    vals = [v for v in values if v and v > 0]
    return "log" if vals and max(vals) / min(vals) >= 100 else "linear"


def draw_panel(ax, data, family, metric, args, legend=True):
    m = METRICS[metric]
    variants = [v for f, v in args.selected if f == family]
    variants = [v for v in VARIANTS if v in variants]
    xs = list(range(len(args.sizes)))
    every = []

    # Spread the misses so simultaneous failures stay countable; the bar
    # panels already separate them by the bar offset.
    miss_w = 0.5 / max(len(variants), 1)

    if m["kind"] == "bar":
        width = 0.8 / max(len(variants), 1)
        for i, variant in enumerate(variants):
            spec = VARIANTS[variant]
            off = (i - (len(variants) - 1) / 2) * width
            vals = [value(data, family, variant, n, metric) for n in args.sizes]
            every += [v for v in vals if v is not None]
            ax.bar(
                [x + off for x in xs],
                [v or 0 for v in vals],
                width * 0.92,
                color=spec["color"],
                edgecolor=INK,
                linewidth=0.6,
                hatch=spec["hatch"],
                label=spec["label"],
                zorder=3,
            )
            mark_missing(ax, [x + off for x in xs], vals, spec["color"])
    else:
        for i, variant in enumerate(variants):
            spec = VARIANTS[variant]
            vals = [value(data, family, variant, n, metric) for n in args.sizes]
            every += [v for v in vals if v is not None]
            pts = [(x, v) for x, v in zip(xs, vals) if v is not None]
            if pts:
                px, py = zip(*pts)
                ax.plot(
                    px,
                    py,
                    color=spec["color"],
                    linestyle=spec["dash"],
                    linewidth=1.4,
                    marker=spec["marker"],
                    markersize=4.5,
                    markeredgecolor=INK,
                    markeredgewidth=0.4,
                    label=spec["label"],
                    zorder=3,
                )
            off = (i - (len(variants) - 1) / 2) * miss_w
            mark_missing(ax, [x + off for x in xs], vals, spec["color"])

    scale = "linear" if m["kind"] == "bar" else yscale_for(every, args.yscale)
    ax.set_yscale(scale)
    if every:
        # Headroom so an in-panel legend never sits on the data. With the
        # legend moved out of the axes the data can use the full height.
        if scale == "log":
            ax.set_ylim(min(every) / 3, max(every) * (12 if legend else 1.6))
        else:
            ax.set_ylim(0, max(every) * (1.45 if legend else 1.08))

    ax.set_title(FAMILIES[family], color=INK, pad=4)
    ax.set_xlabel("# GPUs")
    ax.set_ylabel(m["ylabel"])
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in args.sizes])
    ax.set_xlim(-0.6, len(args.sizes) - 0.4)
    ax.tick_params(colors=INK, direction="out")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    if variants and legend:
        ax.legend(loc="upper left" if m["kind"] == "line" else "upper right")


def mark_missing(ax, positions, vals, color=None):
    """X at the baseline wherever no algorithm was synthesized.

    Drawn in the variant's own colour with a red underscore beneath, so a
    panel where several variants failed at one size reads as several misses
    rather than one -- and which ones is recoverable from the legend.
    """
    import matplotlib.transforms as mtransforms

    tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for x, v in zip(positions, vals):
        if v is None:
            ax.text(x, 0.055, "X", transform=tr, color=color or MISSING,
                    fontsize=8, fontweight="bold", ha="center", va="bottom",
                    zorder=4)
            ax.plot([x], [0.035], transform=tr, marker="_", color=MISSING,
                    markersize=5, markeredgewidth=1.4, zorder=4, clip_on=False)


def selected_families(args):
    """Panel order, following --series rather than the FAMILIES declaration."""
    out = []
    for fam, _ in args.selected:
        if fam not in out:
            out.append(fam)
    return out


def figure(data, args, metrics, path):
    """Lay the panels out, then give the legend and caption their own space.

    Both used to live inside the axes rectangle, which is fine for the two or
    three series the ring/star families have but falls apart once a panel
    carries four: the legend lands on the bars and the caption wraps up into
    the x-label. Here the caption is wrapped to a known number of lines and the
    figure grows to fit it, and a panel with many series hands its legend to a
    single shared row underneath instead of hosting it inline.
    """
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(f, m) for f in selected_families(args) for m in metrics]
    per_panel = [len([v for f, v in args.selected if f == fam]) for fam, _ in panels]
    shared_legend = max(per_panel, default=0) >= 4

    panel_w, panel_h = 2.75, 2.5
    fig_w = max(5.4, panel_w * len(panels))

    # ~15 characters per inch at 8pt; wrapping here (rather than via matplotlib's
    # wrap=True) is what makes the reserved height match the rendered height.
    cap_lines = textwrap.wrap(args.caption, width=max(40, int(fig_w * 15))) or [""]
    cap_h = 0.17 * len(cap_lines)
    leg_rows = math.ceil(max(per_panel, default=1) / 4) if shared_legend else 0
    leg_h = 0.34 * leg_rows
    fig_h = panel_h + cap_h + leg_h + 0.1

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, len(panels), figsize=(fig_w, fig_h), squeeze=False)
        for ax, (family, metric) in zip(axes[0], panels):
            draw_panel(ax, data, family, metric, args, legend=not shared_legend)
        fig.tight_layout(rect=(0, (cap_h + leg_h) / fig_h, 1, 1))

        if shared_legend:
            # Collect across panels: the families do not all carry the same
            # variants (nosw is ring-only), and duplicates must not stack up.
            seen, handles, labels = set(), [], []
            for ax in axes[0]:
                for h, l in zip(*ax.get_legend_handles_labels()):
                    if l not in seen:
                        seen.add(l)
                        handles.append(h)
                        labels.append(l)
            fig.legend(handles, labels, loc="lower center",
                       bbox_to_anchor=(0.5, cap_h / fig_h),
                       ncol=min(len(labels), 4), frameon=True,
                       edgecolor=INK, fancybox=False)

        fig.text(0.5, 0.012, "\n".join(cap_lines), ha="center", va="bottom",
                 fontsize=8, color=INK, linespacing=1.35)
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
    return path


def write_table(data, args):
    """The table view: every plotted value, nothing gated behind the picture."""
    path = os.path.join(args.outdir, "scaling.csv")
    cols = ["collective", "family", "variant", "gpus", "T", "K"]
    cols += [m["csv"] for m in METRICS.values()] + ["overhead", "n_steps"]
    rows = []
    for family, variant in args.selected:
        for n in args.sizes:
            d = data.get((family, variant, n))
            if not d:
                continue
            K = args.k_used.get((family, variant, n), args.K)
            rows.append([args.collective, family, variant, n, d["T"], K]
                        + [d.get(k) for k in METRICS]
                        + [d["overhead"], d["n_steps"]])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)

    print(f"\n{'series':<12}{'gpus':>6}{'T':>4}{'K':>10}{'AlgBW GB/s':>13}"
          f"{'latency s':>12}{'synth s':>10}")
    for r in rows:
        fmt = lambda v, p: "-" if v is None else f"{v:,.{p}f}"
        print(f"{r[1] + ':' + r[2]:<12}{r[3]:>6}{r[4]:>4}{r[5]:>10,}"
              f"{fmt(r[6], 2):>13}{fmt(r[7], 3):>12}{fmt(r[8], 2):>10}")
    return path


def parse_series(values):
    allowed = [(f, v) for f in FAMILIES for v, spec in VARIANTS.items()
               if f in spec["families"]]
    if not values:
        return allowed
    selected, order = set(), []
    for value in values:
        family, _, variant = value.partition(":")
        matches = [fv for fv in allowed
                   if fv[0] == family and (not variant or fv[1] == variant)]
        if not matches:
            opts = ", ".join(f"{f}:{v}" for f, v in allowed)
            raise SystemExit(f"unknown series {value!r}; pick from: {opts}")
        selected.update(matches)
        # Panels follow the order the families were asked for, so a figure can
        # be laid out to match the argument it supports rather than the order
        # FAMILIES happens to declare.
        if family not in order:
            order.append(family)
    return sorted((fv for fv in allowed if fv in selected),
                  key=lambda fv: (order.index(fv[0]),
                                  list(VARIANTS).index(fv[1])))


def build_caption(args, gen_topo, metrics, missing):
    """Figure-style caption: what is plotted, and under what assumptions."""
    collective = args.collective.replace("_", " ").title().replace(" ", "")
    which = " and ".join(METRICS[m]["ylabel"].split(" (")[0] for m in metrics)
    fams = selected_families(args)
    # Positional hints only make sense once there is more than one panel to
    # point at; with a single family they are simply wrong.
    if len(fams) == 1:
        where = f"the {FAMILIES[fams[0]]}"
    else:
        group = " pair" if len(metrics) > 1 else ""
        names = {2: ["left", "right"],
                 3: ["left", "middle", "right"],
                 4: ["first", "second", "third", "fourth"]}
        sides = [f"{x}{group}" for x in names.get(len(fams), names[4])]
        where = "the " + " and ".join(
            f"{FAMILIES[f]} ({side})" for f, side in zip(fams, sides)
        )
    try:
        from optccl.config import load_config

        size = f"{load_config(args.config).total_data_size:,} kB per GPU, "
    except Exception:
        size = ""
    b = args.bounds
    # Don't quote the ring link bound on a figure with no ring in it.
    has_ring = "ring" in fams
    if b["sw_up"] == b["sw_dn"] == b["ring"]:
        links = f"{b['ring']:g} GB/s per link"
    elif has_ring:
        links = (f"{b['ring']:g} GB/s ring links, {b['sw_up']:g} up / "
                 f"{b['sw_dn']:g} dn GB/s switch links")
    else:
        links = f"{b['sw_up']:g} up / {b['sw_dn']:g} dn GB/s switch links"
    if "fc" in fams:
        links += "; mesh links split that budget n-1 ways"
    if "nvswitch" in fams:
        links += f"; {args.switches} switches striped"
        if args.sw_reduce is not None:
            links += f", {args.sw_reduce:g} GB/s reduction each"
    if args.k_star:
        ks = sorted(set(args.k_used.values()))
        kdesc = ("K = K* = sqrt(2TRb/C) per topology, "
                 + (f"{ks[0]:,}" if len(ks) == 1
                    else f"{ks[0]:,}-{ks[-1]:,}") + " steps/tree")
    else:
        kdesc = f"K = {args.K:,} steps/tree"
    caption = (f"{which} vs GPU count for {where}, {collective} "
               f"({size}{links}, {kdesc}, "
               f"{args.chunk_size} kB chunks).")
    if missing:
        caption += (" An X in the variant's colour, over a red tick, marks a "
                    "configuration no algorithm was synthesized for.")
    return caption


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("sizes", type=int, nargs="*", default=[4, 8],
                    help="GPU counts to solve and plot (default: 4 8)")
    ap.add_argument("--collective", default="all_gather",
                    choices=["all_gather", "reduce_scatter", "all_reduce", "all_to_all"])
    ap.add_argument("--series", nargs="+", metavar="FAMILY[:VARIANT]",
                    help="which topologies to plot, e.g. ring star:mcast "
                         "(default: every family/variant combination)")
    ap.add_argument("--metrics", nargs="+", default=["algbw", "latency"],
                    choices=list(METRICS),
                    help="panels per topology: algbw, latency, ideal, time, "
                         "traffic. `ideal` is the LP's latency without step "
                         "schedule overhead -- use it for architecture claims "
                         "(default: algbw latency)")
    ap.add_argument("-d", "--outdir", default=DEFAULT_OUTDIR,
                    help="where specs, cached results, CSV and PNGs go")
    ap.add_argument("--config", default=None,
                    help="optccl config path (default: optccl's own ./optccl.toml; "
                         "do NOT pass viz.toml, it skews latency)")
    ap.add_argument("-T", "--time-steps", type=int, default=None,
                    help="override the time-expanded LP depth for every solve "
                         "(default: 4, bumped to ceil(n/2) for ring:nosw)")
    ap.add_argument("-K", "--chunks-per-tree", dest="K", type=int, default=40000,
                    help="step_schedule_K: chunks per tree in the step schedule. "
                         "optccl's default (20) costs 2-6%% of realized latency in "
                         "pipeline fill; K must divide total_data_size / "
                         "uniform_chunk_size (default: 40000)")
    ap.add_argument("--link-bound", type=float, default=25.0,
                    help="direct GPU-GPU link bandwidth in GB/s, or the per-GPU "
                         "budget split across peers on fc (default: 25)")
    ap.add_argument("--sw-up", type=float, default=None,
                    help="GPU->switch bandwidth; a narrow uplink moves the "
                         "bottleneck to the send side, the only regime where a "
                         "multicast switch changes AlgBW (default: --link-bound)")
    ap.add_argument("--sw-dn", type=float, default=None,
                    help="switch->GPU bandwidth (default: --link-bound)")
    ap.add_argument("-S", "--switches", type=int, default=4,
                    help="nvswitch only: switches to stripe each GPU's links "
                         "across, splitting --sw-up/--sw-dn that many ways. "
                         "Under bandwidth constraints alone this is the same "
                         "cut as a one-switch star (default: 4)")
    ap.add_argument("--sw-reduce", type=float, default=None,
                    help="nvswitch only: per-switch in-network reduction "
                         "capacity in GB/s. This is what makes S switches "
                         "differ from one, since S of them combine at S times "
                         "the rate (default: unbounded)")
    ap.add_argument("--k-star", action="store_true",
                    help="ignore -K and use the tech report's Theorem 4 choice "
                         "K* = sqrt(2*T*R*b_min/C) per configuration, with R "
                         "taken from the LP's own rate value. Splits each job "
                         "into `optccl solve` + `optccl process` so the LP runs "
                         "once and only the scheduling half is re-run at K*")
    ap.add_argument("-C", "--chunk-size", type=int, default=5,
                    help="uniform_chunk_size in kB. Small chunks keep a large K in "
                         "the >=1-chunk-per-step regime where quantization vanishes "
                         "(default: 5)")
    ap.add_argument("--solve-timeout", type=float, default=None,
                    metavar="SECONDS",
                    help="abandon a solve that runs longer than this and draw it "
                         "as a red X, instead of blocking the queue behind it "
                         "(default: no limit). Jobs that finished stay cached; "
                         "an abandoned one restarts from scratch if the limit "
                         "is raised later")
    ap.add_argument("--t-retries", type=int, default=3,
                    help="on an infeasible LP, retry with T+2 this many times "
                         "(default: 3)")
    ap.add_argument("-j", "--jobs", type=int, default=1,
                    help="concurrent solves (watch your Gurobi license limits)")
    ap.add_argument("--force", action="store_true", help="re-solve, ignoring the cache")
    ap.add_argument("--yscale", default="auto", choices=["auto", "log", "linear"],
                    help="y scale for the line panels; auto = log past 2 decades")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    args.sizes = sorted(set(args.sizes))
    if min(args.sizes) < 2:
        raise SystemExit("need at least 2 GPUs")
    args.selected = parse_series(args.series)
    args.bounds = {
        "ring": args.link_bound,
        "sw_up": args.link_bound if args.sw_up is None else args.sw_up,
        "sw_dn": args.link_bound if args.sw_dn is None else args.sw_dn,
    }
    args.metrics = [m for m in METRICS if m in args.metrics]
    gen_topo = load_gen_topo()
    args.bound_slug = gen_topo.bound_slug(args.bounds, args.switches,
                                          args.sw_reduce)
    args.data_GB = data_size_GB(args)
    args.k_configs = {}
    args.k_used = {}
    # Keep an asymmetric-link study in its own tree rather than overwriting the
    # symmetric one, unless an explicit --outdir says otherwise.
    if args.outdir == DEFAULT_OUTDIR:
        args.outdir += args.bound_slug
    os.makedirs(args.outdir, exist_ok=True)
    if not args.k_star:
        check_K(args)
    with tempfile.TemporaryDirectory() as tmpdir:
        args.tmpdir = tmpdir
        args.solve_config = derived_config(
            args.config,
            {"step_schedule_K": args.K, "uniform_chunk_size": args.chunk_size},
            tmpdir,
        )
        data = collect(args, gen_topo)
    if not data:
        raise SystemExit("every solve failed; nothing to plot")
    missing = any((f, v, n) not in data for f, v in args.selected for n in args.sizes)

    written = [write_table(data, args)]
    groups = [[m] for m in args.metrics]
    if len(args.metrics) > 1:
        groups.append(args.metrics)
    for metrics in groups:
        stem = METRICS[metrics[0]]["file"] if len(metrics) == 1 else "scaling"
        args.caption = build_caption(args, gen_topo, metrics, missing)
        written.append(figure(data, args, metrics,
                              os.path.join(args.outdir, f"{stem}.png")))
    print("\nwrote " + "\n      ".join(written))


if __name__ == "__main__":
    main()
