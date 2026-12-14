# Experiments

The driving question is **when a switch capability pays off**. A pass-through
switch routes flow; a capable one may also **copy** (fan one inbound copy out to
many) and **reduce** (combine many inbound partials into one). Most of what
follows answers when those capabilities lower a collective's *latency*, as
opposed to only its traffic — analytically, in [`lib/cutmodel.py`](lib/cutmodel.py),
and against the LP, in [`bound/validate_bound.py`](bound/validate_bound.py).

Two later lines of work ask the same "what has to cross the narrow tier"
question without touching capability at all: [oversubscription](#oversubscription)
dilutes the gain, and [buffers](#buffers) turn out not to bind. Both are
summarized below and written up in [`notes/`](notes/).

| | |
|---|---|
| [`lib/cutmodel.py`](lib/cutmodel.py) | the analytic bound: single-switch, two-tier, and workload-mix forms |
| [`lib/lpprobe.py`](lib/lpprobe.py) | drives `optccl solve` / `optccl multi solve` as a feasibility oracle |
| [`bound/validate_bound.py`](bound/validate_bound.py) | tests the bound against the LP, configuration by configuration |
| [`payoff/payoff_sweep.py`](payoff/payoff_sweep.py) | sweeps the switch's share of a GPU's cut and locates the crossover |
| [`mix/mix_study.py`](mix/mix_study.py) | runs concurrent LLM collective mixes against each switch variant |
| [`oversub/oversub_sweep.py`](oversub/oversub_sweep.py) | sweeps leaf→spine oversubscription against each mix |
| [`memcap/run_experiment.py`](memcap/run_experiment.py) | bounds switch and GPU buffer residency, and what it costs |
| [`scaling/plot_scaling.py`](scaling/plot_scaling.py) | the metrics OptCCL reports against GPU count, per topology |
| [`notes/`](notes/) | weekly write-ups, with the figures they refer to |

Topologies come from [`gen_topo.py`](../tools/gen/gen_topo.py) and workloads
from [`gen_workload.py`](../tools/gen/gen_workload.py), so these share the
single source of truth with the visualizer and the scaling plots.

## Read this first: the auto-determined rate is copy-blind

`optccl` picks `R` for itself when you do not pass `-r`. That rate comes from
`determine_throughput`, a **single-commodity** max-flow relaxation: it pushes
`n*x` units from a super-source into one sink GPU with each GPU's injection
capped at `x`, and takes the better of the forward (ingress) and reversed
(egress) direction.

Flow conservation at every non-GPU node *is* the no-copy assumption. So the
auto-determined `R` is the **pass-through** switch's bound — and `plain`,
`copyonly`, `reduceonly` and `mcast` are all handed the same target.

The consequence is worth stating plainly: **a sweep that never passes `-r`
cannot show a capability lowering latency, even where the LP can reach it.**
On a stock 25 GB/s ring at 4 GPUs, AllReduce:

| ring, n=4, uniform links | reported | LP's actual optimum |
|---|---|---|
| `plain` | 8.00 s | 8.00 s |
| `mcast` | 8.00 s | **6.86 s** |

Both runs are correct; the first was simply never asked for the faster
schedule. Everything in this directory drives `-r` per variant instead, from
the analytic bound below.

## The model

Fix a GPU-symmetric topology and look at one GPU's cut. Its links partition
into **branches**: a `direct` branch (links to peer GPUs) and one branch per
switch, each with an uplink `u` and a downlink `d`. Every byte of a source's
`D`-byte shard leaves along some branch, so the only decision is how to split
`D` across them.

Write `a_b` for the bytes of a source's shard that branch `b` delivers to each
peer in the AllGather half, and `r_b` for the same in the ReduceScatter half.
Then `sum_b a_b = sum_b r_b = D`, and each branch's links carry

| | uplink (egress) | downlink (ingress) |
|---|---|---|
| direct | `(n-1)(a+r)` | `(n-1)(a+r)` |
| switch | `m_c*a + (n-1)*r` | `(n-1)*a + m_r*r` |

with `m_c = 1` when the switch can copy and `n-1` when it cannot, and `m_r = 1`
when it can reduce and `n-1` when it cannot. Latency is the smallest `T` for
which some split keeps every branch within `capacity * T`.

That asymmetry is the whole mechanism. A copy-capable switch is handed one copy
and fans it out, so the **uplink** carries `a` instead of `(n-1)a`; the
downlink is untouched, because every peer must receive the bytes either way.
Reduce is the mirror image: `n-1` partials arrive and one combined copy leaves,
so the **downlink** carries `r` instead of `(n-1)r`.

> **A capability pays off exactly when it shrinks the load on the branch and
> direction that is already binding.** "The switch is on the widest path" is
> the wrong frame: what matters is the switch's *narrow* direction, and which
> direction each capability relieves is fixed — copy relieves egress, reduce
> relieves ingress.

`validate_bound.py` prints the binding set, so the mechanism is readable
directly off a run:

```
[tight   ] star:copyonly n=8: bound=56.0000s lp=56.0000s  binding=sw.1.dn
[tight   ] star:reduceonly n=8: bound=56.0000s lp=56.0000s  binding=sw.1.up
[tight   ] star:mcast n=8: bound=32.0000s lp=32.0000s  binding=sw.1.up,sw.1.dn
```

`copyonly` is left pinned by the downlink it cannot help; `reduceonly` by the
uplink. Only the pair relieves both.

### Corollary 1 — the sigma law

Let `P` be a GPU's direct-branch capacity and `c = u = d` the switch's, and let

    sigma = c / (P + c)

be **the switch's share of a GPU's cut**. Under uniform links the AllReduce
gain from a copy+reduce switch is

    T_plain / T_mcast  =  1 + sigma * (n - 2) / n

`sigma = 1` on a star (the switch is the only way out), `1/3` on a stock
25 GB/s ring (two ring links plus the uplink), and tends to 0 as a GPU's own
links take over. So the payoff is governed by the switch's share of the cut,
rising to `2(n-1)/n` and vanishing as `sigma -> 0`. This is the formal version
of "the switch has to sit on the wide path": it has to carry a *share* of the
cut, and the gain is linear in that share.

### Corollary 2 — one capability alone is worthless under symmetric links

With `u = d`, copy shrinks only the uplink and reduce only the downlink, while
AllReduce loads both equally; whichever one is untouched still forces the full
`2(n-1)D`. So `copyonly == reduceonly == plain` exactly, and only the pair
moves. Break the symmetry (`u != d`) and the capability matching the narrow
direction carries the whole gain by itself — which is why `copyonly` alone
equals `mcast` on a `25` up / `100` down star.

## Is the bound right? Two solves per configuration

`validate_bound.py` does not bisect by default. It solves at
`(1 - tol) * bound`, which must be **infeasible** or the bound is not a bound,
and at `(1 + tol) * bound`, where feasible means the LP attains it:

| verdict | meaning |
|---|---|
| `tight` | lower infeasible, upper feasible — the bound is exact |
| `slack` | upper infeasible — the LP cannot reach the bound |
| `violated` | lower feasible — the bound is wrong |

`--bisect` follows up on anything that is not `tight` to find what the LP does
achieve, which is what separates "the model is too optimistic" from "the solver
left something on the table".

```shell
python tools/analysis/validate_bound.py 4 8 16 --families ring star fc nvswitch \
    --collective all_reduce --bisect
python tools/analysis/validate_bound.py 16 --families twotier -g 4 --oversub 4
```

Results land in `bound_out/` (plus the bound slug, as elsewhere) as
`bound_<collective>.csv`, one row per configuration with the predicted and
achieved latency, the binding constraints and the verdict.

### Depth

Only the switchless ring needs more than the config's `time_steps`: data has to
walk `ceil(n/2)` hops to reach the far side, and the script bumps `T` for that
series. With a switch present every GPU is two hops away, and the ring links
carry *near* peers, where a broadcast tree spends one link-hop per receiver —
so the bound is reachable at the default depth even at n=16. Raising `T` there
only inflates the LP; an earlier version of this script bumped the ring
unconditionally and spent minutes per solve for nothing.

### Where the bound is not tight

118 of 121 configurations tested come back `tight`. The three that do not:

| | | |
|---|---|---|
| `ring:mcast` n=16, AllReduce | `slack` 3.3% | LP 32.00 s vs bound 30.97 |
| `twotier:spinecap` 1:1 | `violated` 1.3% | LP 75.02 s vs bound 76.00 |
| `twotier:spinecap` 4:1 | `slack` 2.0% | LP 104.47 s vs bound 102.40 |

The ring case is **not** an LP-depth artifact: re-solving at `T=6` returns the
identical 32.0008, so the formulation or the tree decomposition is leaving a
real schedule unfound. It is the same family as the known multi-switch
decomposition slack, where `nvswitch:mcast` can report a worse number than
`nvswitch:plain` — impossible architecturally, since `mcast` strictly
dominates, so those are solver artifacts rather than bounds.

The two `twotier:spinecap` cells are one configuration class: capability on a
single tier with the other tier plain, which is where the delivery-mechanism
space is richest. The model represents GPU relay with one scalar per half and
the LP can evidently mix more finely — note it misses in *both* directions, so
the 1:1 cell is not a valid lower bound. Every two-tier row where a tier is
uniformly capable or uniformly plain is exact.

Separately, `fc` at 16 GPUs is a dense LP (240 directed peer links) and can
exceed a ten-minute solve budget; it is reported as `error` with the timeout
rather than silently, and is excluded from the tally above.

## The crossover: `payoff_sweep.py`

Sweeps `sigma` by varying the direct-link bandwidth at a fixed switch
bandwidth, asking the LP for each variant's own achievable rate at every point.
The prediction is a straight line in `sigma`; the LP either sits on it or does
not.

```shell
python tools/analysis/payoff_sweep.py --gpus 8
python tools/analysis/payoff_sweep.py --gpus 8 --collective all_gather
```

Output in `payoff_out/`: a CSV of every point and a two-panel figure — absolute
latency on the left, speedup over pass-through on the right, lines for the cut
bound and markers for the LP.

## Concurrency: `mix_study.py` and `gen_workload.py`

There is no single standard collective mix, but there is a standard *mapping*
from parallelism strategy to collective, and `gen_workload.py` emits the ones
that run concurrently in mainstream stacks:

| mix | what it models | collectives |
|---|---|---|
| `tp` | Megatron tensor parallelism | 2 AllReduce per layer over one node's GPUs |
| `fsdp` | FSDP / ZeRO-3 | ReduceScatter of gradients ∥ AllGather of the next layer's parameters |
| `tp_dp` | Megatron + ZeRO | per-node TP AllReduce ∥ rail-aligned cross-node DP ReduceScatter+AllGather |
| `moe` | mixture of experts | All-to-All dispatch + combine ∥ TP AllReduce |
| `decode` | inference decode | the TP AllReduce alone, but tiny |

TP groups are contiguous (one node of a two-tier fabric); DP groups are
rail-aligned, taking the same local rank from every node, which is how real
clusters place them.

The hypothesis worth testing was that capabilities should matter *more* under
concurrency, since they cut traffic even where they do not cut latency, and
contention is where traffic binds. They do not. Concurrency does not change the
mechanism, only the bookkeeping — each collective puts its own load on the same
link groups and the loads add. What matters is **what fraction of the offered
bytes is shaped so a capability can touch them**: AllGather bytes are fan-out
shaped, ReduceScatter bytes fan-in shaped, and All-to-All bytes are neither,
because every byte has exactly one destination.

```shell
python tools/analysis/mix_study.py --gpus 16 --family star
python tools/analysis/mix_study.py --gpus 16 --family twotier -g 4 --oversub 4
```

`neutral_share` in the CSV is the fraction of a GPU's offered bytes no
capability can remove, and it predicts the dilution directly.

## Two tiers: leaf or spine?

A two-tier fabric breaks the independent-branch assumption — a GPU's leaf
uplink carries both its intra-node and its inter-node traffic, and the
leaf→spine link is shared by all `g` GPUs behind that leaf — so `twotier_bound`
is written over link groups instead. For one source shard, with `N = n/g` nodes:

    s_dn  copies arriving at a remote leaf   = 1 if the leaf can copy else g
    s_up  copies the source's leaf sends up  = 1 if the spine can copy
                                               else (N-1) * s_dn
    k_up  copies on the source's own uplink  = 1 if the leaf can copy
                                               else (g-1) + s_up

One mechanism the bare count misses: when a leaf cannot copy, a node can pull
*one* copy from the spine, hand it to a single local GPU, and have that GPU
re-upload it for its node-mates. That trades spine load for GPU-uplink load,
and it is a win exactly when the spine is the narrow tier. `phi` is the
fraction of shards delivered that way, and it is an **LP variable rather than
an assumption** — which matters, because it is why a fully plain two-tier
fabric is not as bad as the naive copy count suggests.

`gen_topo.py --family twotier` builds these, with `leafcap` and `spinecap`
giving copy+reduce to one tier only so a result can be attributed, and
`--oversub` narrowing the leaf→spine links relative to the GPUs behind them.

Which tier to give capability to depends entirely on the mix. At 1:1
(`mix_out_place/mix_twotier_16.csv`, 16 GPUs, 4×4, all links 25 GB/s, bisected
`lp_s` in seconds — lower is better):

| mix | `plain` | `leafcap` | `spinecap` | `mcast` |
|---|---|---|---|---|
| `tp` | 3.843 | **2.562** | 3.548 | 2.562 |
| `tp_dp` | 30.734 | 30.734 | **20.516** | 20.516 |
| `fsdp` | 38.427 | 30.734 | 33.417 | **20.516** |
| `moe` | 30.734 | 30.734 | 30.734 | 30.734 |
| `decode` | 0.024 | **0.016** | 0.022 | 0.016 |

`tp` is leaf-local, so the leaf alone buys the whole win and the spine buys
almost nothing. `tp_dp`'s DP groups are rail-aligned and cross the spine, so it
is the mirror image. `fsdp` is the only mix that genuinely needs both tiers.
`moe` is the null — see [`notes/week-2026-11-02.md`](notes/week-2026-11-02.md)
and the correction above it.

Read that table as "which tier cuts this mix's load", not as "which tier to buy".
It is built from `lp_s`, which conflates a capability cutting egress with a
capability moving the *binding* cut, and the two come apart — see
[`notes/week-2026-10-26.md`](notes/week-2026-10-26.md) for the caveat and what
re-bisecting against a perturbed capacity says instead.

## Oversubscription

[`oversub/oversub_sweep.py`](oversub/oversub_sweep.py) narrows the leaf→spine
links and asks what is left of the capability gain, against the volume ceiling
the cut model allows (`oversub_out/oversub_sweep.csv`, `mcast` over `plain`):

| mix | 1:1 | 2:1 | 4:1 | 8:1 | ceiling |
|---|---|---|---|---|---|
| `tp_dp` | 1.502 | 1.502 | 1.502 | 1.502 | 1.500 |
| `fsdp` | 1.875 | 1.875 | 1.875 | 1.502 | 1.875 |
| `moe` | 1.104 | 1.000 | 1.006 | 1.000 | 1.105 |
| `tp` | 1.501 | — | 1.488 | — | 1.500 |

`tp_dp` and `fsdp` hold their ceiling across the sweep: oversubscribing the
spine makes everything slower without changing what capability is worth, because
it narrows a link both variants have to cross. `moe` only ever reaches its
ceiling at 1:1 and collapses to 1.00x the moment the spine narrows, which is the
same null the notes chase down — its All-to-All half is `neutral_share = 0.714`
of the bytes and no switch can touch them.

## Buffers

[`memcap/run_experiment.py`](memcap/run_experiment.py) bounds how much data may
*sit* at a component per timestep (the `capacity` spec field) and asks what that
costs. On a star with wide uplinks and narrow downlinks, AllGather traffic is
`n**2` and the predicted cost of a GPU buffer below one shard is

    traffic(c) = n**2 + n * max(0, 1 - c)

which the LP reproduces exactly (n=4: 16.0 uncapped, 18.0 at `c=0.5`, 20.0 at
`c=0`). **A bound on the switch buffer does not bind at all** — a zero-byte
switch matches the uncapped baseline — because the LP's bandwidth rows are a
budget over the whole horizon rather than a per-step rate, so flow can stay in
transit instead of resident. That null is the point of the experiment: it says
deep switch buffers are not what these schedules are short of.

## Scaling

[`scaling/`](scaling/) plots the metrics OptCCL reports against GPU count, one
panel per topology family, and sweeps `K`. It has its own
[README](scaling/README.md) — it is the largest and fussiest of these tools, and
the K/C quantization notes there are load-bearing for every number elsewhere in
this directory.

## Notes

[`notes/`](notes/) holds the weekly write-ups in date order, each with the
figures it refers to. They are the running argument; this README is the
settled part. Where the two disagree, the later note wins —
[`week-2026-11-02.md`](notes/week-2026-11-02.md) in particular carries a
correction banner for a conclusion that a later probe reversed.
