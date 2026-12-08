# Scaling plots

Solves a collective on the ring, star, fully-connected and NVSwitch topology
families across a range of GPU counts and plots the metrics OptCCL reports — `AlgBW`
(`algorithmic_bandwidth_GBps`), `AlgLatency` (`measured_latency_s`) and
synthesis time (`solve_time`) — against the GPU count.

```shell
python tools/scaling/plot_scaling.py            # 4 and 8 GPUs
python tools/scaling/plot_scaling.py 4 8 16 32
```

Output lands in `scaling_out/` (gitignored):

| | |
|---|---|
| `algbw_vs_gpus.png` | AlgBW, one panel per topology |
| `alglatency_vs_gpus.png` | AlgLatency, one panel per topology |
| `scaling.png` | both metrics, one pair of panels per topology |
| `scaling.csv` | every plotted value, plus objective / overhead / step count |
| `specs/`, `results/` | generated topology specs and cached solver results |

Needs `matplotlib` on top of OptCCL's own dependencies.

## Layout

Laid out like Figure 4/5 of the [paper](../../optccl-techreport.pdf): a row of
boxed panels, bars for AlgBW, lines for the rest, `# GPUs` on x, a boxed legend
inside each panel, and a red **X** at the baseline wherever no algorithm was
synthesized.

**Each topology gets its own panel.** The ring and the star are alternative
designs, not competitors on a shared axis; putting them on one pair of axes
implies a comparison that isn't being made. The series *within* a panel are the
switch variants, which is the comparison that matters.

| | |
|---|---|
| `plain` | pass-through switch: routes flow, cannot duplicate it |
| `mcast` | multicast switch: fans one inbound copy out to many |
| `copyonly` / `reduceonly` | one capability each, so a result can be attributed |
| `nosw` | switch absent — `ring` and `fc` only (a star with no switch has no edges) |

The four families differ in how much direct connectivity a GPU already has
before the switch is considered, which is the axis the scale-up question runs
along:

| | GPU's own links | switch is |
|---|---|---|
| `star` | none | the only path |
| `ring` | 2 | 1 of 3 egress paths |
| `fc` | n-1 | 1 of n egress paths |
| `nvswitch` | none | S striped switches, the only path |

Color, hatch, marker and dash are bound to the variant, so it reads the same in
every panel and plotting a subset never recolors the rest.

Pick a subset with `--series`; a bare family name takes all its variants:

```shell
python tools/scaling/plot_scaling.py 4 8 16 --series ring
python tools/scaling/plot_scaling.py 4 8 16 --series ring:nosw star:mcast
```

Topologies come from [`gen_topo.py`](../../tools/gen/gen_topo.py), so this and
the visualizer examples stay the same topologies.

## Options

| | |
|---|---|
| `--metrics` | panels per topology: `algbw`, `latency`, `time` (default: `algbw latency`) |
| `--collective` | `all_gather` (default), `reduce_scatter`, `all_reduce`, `all_to_all` |
| `--link-bound` | bandwidth of every link in GB/s (default: 25) |
| `--sw-up`, `--sw-dn` | per-direction switch bandwidth — see [Asymmetric links](#asymmetric-links) |
| `-S`, `--switches` | `nvswitch` only: switches to stripe across (default: 4) |
| `--sw-reduce` | `nvswitch` only: per-switch in-network reduction capacity, GB/s (default: unbounded) |
| `-K`, `--chunks-per-tree` | `step_schedule_K` (default: 40000) — see [Why K and C](#why-k-and-c) |
| `--k-star` | ignore `-K` and use Theorem 4's `K*` per configuration — see [K\*](#k) |
| `-C`, `--chunk-size` | `uniform_chunk_size` in kB (default: 5) |
| `-T`, `--time-steps` | override the starting LP depth for every solve |
| `--t-retries` | retries at `T+2` when the LP is infeasible (default: 3) |
| `-j`, `--jobs` | concurrent solves — mind your Gurobi license's limit |
| `--force` | re-solve instead of reusing `results/` |
| `--yscale` | y scale for the line panels: `auto` (default; log past 2 decades), `log`, `linear` |
| `--dpi` | default 300 |
| `-d`, `--outdir` | where everything is written |

Adding `time` gives the paper's exact pairing — algorithm quality beside
synthesis cost:

```shell
python tools/scaling/plot_scaling.py 4 8 16 32 --metrics algbw time
```

Results are cached per (collective, series, GPU count, `T`), so re-running to
adjust the plots costs nothing and adding a size only solves the new one.

### Asymmetric links

With uniform links, `plain` and `mcast` produce **identical** AlgBW on every
topology here, and that is correct, not a bug. AllGather forces every GPU to
receive `(n-1)·D` bytes; that ingress bound is what AlgBW measures, and a
copy-capable switch cannot lower it. Fan-out saves traffic on the *send* side —
visible in the `traffic` panel (star at 32 GPUs: 1984 → 1024 link-hops, ~2×)
but not in time.

A multicast switch only moves AlgBW when the send side binds. Narrow the
uplink and it does:

```shell
python tools/scaling/plot_scaling.py 4 8 16 32 --sw-up 25 --sw-dn 100
```

| star, 25↑/100↓ | 4 | 8 | 16 |
|---|---|---|---|
| `plain` | 33.33 | 28.57 | 26.64 |
| `mcast` | **100.00** | **114.28** | **106.48** |

`plain` is unchanged — its uplink still carries `n-1` copies at 25 GB/s. `mcast`
sends one copy up and lets the switch fan out, so it is bounded by the wide
downlink instead: `max(D/25, (n-1)·D/100)`.

A non-default bandwidth appends a slug to the spec names and to the default
output directory (`scaling_out_up25dn100/`), so a link study never overwrites
the uniform one. `gen_topo.py` takes the same flags and still emits the stock
specs byte for byte when they are omitted.

### AllReduce

`--collective all_reduce` asks a sharper version of the same question, because
AllReduce has a fan-in half as well as a fan-out half. The `mcast` switch
declares `copy` **and** `reduce`, so it can duplicate on the way out *and*
combine on the way in; `plain` can do neither.

```shell
python tools/scaling/plot_scaling.py 4 8 16 32 --collective all_reduce --k-star
python tools/scaling/plot_scaling.py 4 8 16 32 --collective all_reduce --sw-up 25 --sw-dn 100 --k-star
```

Both sweeps below are run at [`--k-star`](#k), so each topology and size is
scheduled at the K the tech report's Theorem 4 picks for it rather than at one
K across the board. The `K` column of `scaling.csv` records which.

> **Requires `all_reduce_via_reflection = false`.** With reflection on (the
> `Config` default), a self-reflective topology is solved as one AllGather LP
> whose cost is doubled. That is a valid *upper* bound but not a tight one: it
> prices each phase against its own bound independently and so misses that
> `copy` and `reduce` consume complementary resources. On `star:mcast` at 4
> GPUs it reports 24 s where the paired LP achieves 16 s — which erases the
> superadditivity below entirely, making all four variants tie. `optccl.toml`
> sets the flag; it is gitignored, so a lost edit is invisible to `git status`.
> If `plain` and `mcast` tie on uniform links, check this first.

**Uniform links: the two capabilities are superadditive.** OptCCL prices
AllReduce as ReduceScatter + AllGather on shared links. Each half moves
`(n-1)·D` per GPU, so `plain`'s uplink carries `2(n-1)·D` either way, and
neither capability *alone* lowers it: `copy` shrinks only the AllGather half's
upload and `reduce` only the ReduceScatter half's download, and whichever half
is untouched still forces the full `(n-1)·D`. Together they shrink both, to
`(n-1)·D + D = n·D`:

| star, uniform | 4 | 8 | 16 |
|---|---|---|---|
| `plain` | 24 | 56 | 120 |
| `copyonly` | 24 | 56 | 120 |
| `reduceonly` | 24 | 56 | 120 |
| `mcast` | **16** | **32** | **64** |

so the speedup is `2(n-1)/n` — 1.50x at 4 GPUs, 1.75x at 8, 1.88x at 16,
approaching **2x** and never exceeding it. Traffic is merely additive over the
same grid (48 -> 40 -> 40 -> 32 link-hops at 4 GPUs): each capability removes
its own share of the bytes, but only the pair removes time.

**Narrow uplink: the two capabilities split the two halves.** With `25` up and
`100` down, only the AllGather half improves. `copy` lets a GPU send one copy
up instead of `n-1`, moving that half onto the wide downlink. `reduce` buys the
ReduceScatter half nothing: its `n-1` partials must cross the narrow uplink
*before* they reach the switch, so there is nothing to combine yet. Reverse the
asymmetry (`--sw-up 100 --sw-dn 25`) and the roles swap -- `reduce` carries the
ReduceScatter half and `copy` is idle.

On the star the two halves share one uplink, which makes the whole thing exact:

| star, 25↑/100↓ | uplink bytes | latency | AlgBW |
|---|---|---|---|
| `plain` | `2(n-1)·D` | `8(n-1)` s | `12.5n/(n-1)` |
| `mcast` | `(n-1)·D + D` | `4n` s | **`25` flat** |

`ideal_latency` reproduces both columns to the digit at 4/8/16/32 GPUs (24, 56,
120, 248 s for `plain`; 16, 32, 64, 128 s for `mcast`), so the speedup is
`2(n-1)/n` — 1.50x at 4 GPUs, 1.75x at 8, 1.88x at 16, 1.94x at 32 —
approaching **2x** and never exceeding it. Contrast AllGather alone in the same
regime, where `mcast` moves the bottleneck off the narrow link entirely and
gains the full `dn/up` ratio (4x). AllReduce can only ever win on the half
whose narrow link sits *downstream* of the combining point, so one asymmetry
buys at most half the collective.

**The ring barely moves.** Its own links stay symmetric at 25 GB/s, and a GPU's
egress — two ring links plus the uplink, 75 GB/s — is what binds, so widening
only the downlink leaves most of that bound in place. `plain` and `mcast` tie
exactly at 4 and 8 GPUs (8.00 s, 18.67 s `ideal_latency`, same as uniform
links) and the gap opens only as the switch path takes a larger share of the
fan-out: 1.12x at 16 GPUs, 1.21x at 32. The switch is one of three ways out of
a GPU, not the only one, so making it smarter buys proportionally less. At 32
that gain is genuine rather than solver slack — `mcast` lands at 71.06 s,
*below* the 82.67 s that `plain`'s egress of `2(n-1)·D` forces, because with
fan-out a GPU no longer emits every copy itself.

One caveat for reading the ring at 32 GPUs, where `mcast` shows ~6% on uniform
links: the shared analytic bound there is `2(n-1)·D/75` = 82.67 s, and `mcast`
lands at 83.82 while `plain` lands at 88.83. Both variants are bound by the
same number; `mcast` is simply the solve that got closer to it. That is slack
in the `plain` LP, not an architectural gain.

**Mind `overhead` on the paired path.** A non-self-reflective topology is
solved as two LPs whose schedules run as a pipeline, and a GPU cannot broadcast
a shard before it has finished reducing it. That serialization is real and
lands in `measured_latency_s`, not in `ideal_latency`: on the asymmetric star
`mcast` realizes its bound at every size while `plain` runs 33% (16 GPUs) and
40% (32 GPUs) over, which inflates the realized ratio to 2.5–2.7x. The ratio
to quote for the *architecture* is the `ideal_latency` one; the realized one
also includes how well each variant's schedule pipelines. Unlike the K/C
quantization below, this overhead does not move with K — sweeping K from 2,000
to 100,000 leaves it at 22.40% (`ring:plain`, 8 GPUs) and 5.67% (`ring:mcast`).

### K\*

`-K` pins one K across the whole sweep. `--k-star` instead takes the tech
report's Theorem 4 choice for each configuration separately,

    K* = sqrt(2 * T * R * b_min / C)

the K that balances Theorem 10's two opposing terms (`K*C/(R*b_min)`, growing
in K, and `2T/K`, shrinking in it). The same formula `plot_k_sensitivity.py`
draws as a vertical line, evaluated per solve rather than per panel.

Each input comes from the configuration itself: `T` is the LP depth that solve
actually succeeded at (so `ring:nosw`, bumped to `ceil(n/2)`, gets a larger
`K*`), `b_min` is the slowest link in the spec, `C` is `--chunk-size`, and `R`
is the schedule length the trees were packed against — the LP's own rate value
times `D`. Taking R from the solve rather than from a hand-derived latency is
what makes this per-configuration: a collective, topology and size that changes
the rate changes `K*` with it.

**K\* needs R, and R comes out of the LP — so the job is split.** `--k-star`
runs `optccl solve` once, reads `rval` off the saved result, computes `K*`, then
runs `optccl process` at that K. The LP is not re-run, only the tree
decomposition and WFQ scheduling, which is the cheap half. Saved LP solutions
land in `<outdir>/solves/` and are reused like `results/` is; `--force` ignores
both.

The K actually used is recorded per row in `scaling.csv`'s `K` column and named
in each figure's caption, and the cached result files carry it
(`..._Kstar47329_C5.json`) so a K\* run never collides with a fixed-K one.

One consequence worth expecting: under uniform links `R` is the same for every
switch variant of a topology, so `plain` and `mcast` get the **same** `K*` and
the comparison stays like-for-like. Under asymmetric links `rval` is the shared
relaxation budget rather than each variant's achieved latency, so they still
share a `K*` — which is the conservative choice, since the variant that beats
the budget is scheduled at a K slightly larger than its own optimum.

### Why K and C

`optccl`'s defaults (`step_schedule_K = 20`, `uniform_chunk_size = 500`) put
2–6% of pipeline-fill overhead into `measured_latency_s` — more than the
differences these plots are about, and enough to make a multicast switch look
*slower* than a pass-through one, which is impossible (it strictly dominates).

`wfq.py` admits `x_tau / (K * C)` chunks per step, so **K is the number of
steps each tree is drained over**. Raising K shrinks the fill step's share —
but only until K passes the chunk count a tree holds. Past that the rate drops
below one chunk per step and quantization is worse than a small K:

| K (at `C = 500`) | `ring:plain 16` | `ring:mcast 16` |
|---|---|---|
| 20 (optccl default) | 3.0% | 5.8% |
| 1,600 | 0.04% | 0.07% |
| 32,768 | 1.4% | 6.8% |
| 40,000 | 0.002% | 0.003% |
| 131,072 | 7.5% | 23.8% |

Shrinking `C` raises the chunk count and restores the headroom, which is why
the defaults pair a large K with small chunks. At `K = 40000, C = 5` every
configuration here lands under 0.2% overhead, at no runtime cost — the
count-based sim tracks integer counts, not individual chunks.

Both warnings the script prints (K not dividing the chunk count; K large
relative to it) mean the numbers carry quantization noise.

`plot_k_sensitivity.py` sweeps K against a closed-form latency and draws the
tech report's Theorem 4 choice,

    K* = sqrt(2 * T * R * b_min / C)

as a vertical line — the K that balances Theorem 10's two opposing terms
(`K*C/(R*b_min)` and `2T/K`). It is a bound-balancing value, not a predicted
minimum, but at `n = 8, T = 4` it lands within a factor of ~2 of the empirical
dip on the ring (K* = 1,932 vs ~1,280–2,560 at `C = 500`; K* = 19,322 vs
~10,240 at `C = 5`). The star has no contention, so its error falls
monotonically and K* just marks where the bound stops improving.

**One K* per panel, not one per variant.** `T` and `C` are set by the sweep,
and `b_min` is shared — `gen_topo.py` builds `plain` and `mcast` from the same
edges and the same bounds, differing only in the switch's `capabilities`. That
leaves `R`, which is the same ingress bound for both under uniform links (the
sweep confirms it: 28.000 s star, 9.335 s ring, either variant). Narrow the
uplink and `R` splits per variant — see [Asymmetric links](#asymmetric-links) —
and so would K*; `plot_k_sensitivity.py` has no `--sw-up`/`--sw-dn`, so it
never enters that regime.

### time_steps

`ring:nosw` needs `T >= n/2` — data crosses half the ring and the
time-expanded LP can't route further than `T` hops. The script bumps `T` to
`ceil(n/2)` for that series automatically; everything else starts from the
config's `time_steps`.

A too-small `T` surfaces as `R is below the achievable rate`, which points at
`-r` but is really the time expansion running out of depth — `star:plain` at 32
GPUs is infeasible at `T = 4` and fine at `T = 6`, even though every GPU is
still 2 hops away. The script retries at `T+2` (`--t-retries`) and the CSV
records the `T` that worked. A solve that fails every attempt is reported on
stderr and drawn as a red X rather than aborting the run.

### Config

The default is OptCCL's own config (`./optccl.toml`), **not** `viz.toml`.
`viz.toml` coarsens `uniform_chunk_size` to keep schedule files loadable, which
drifts realized latency by up to ~1% — fine for the animation, not for numbers
you plot. Pass `--config` only for a config that keeps `n_workers = 1`; the
parallel tree decomposition can emit a schedule that disagrees with the
objective the solver reports (see the comments in `optccl.toml`).
