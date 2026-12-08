# When does a switch capability pay off?

A pass-through switch routes flow. A capable one may also **copy** (fan one
inbound copy out to many) and **reduce** (combine many inbound partials into
one). These tools answer when those capabilities lower a collective's
*latency*, as opposed to only its traffic — analytically, in
[`lib/cutmodel.py`](lib/cutmodel.py), and against the LP, in
[`bound/validate_bound.py`](bound/validate_bound.py).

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
