# Tool for visualizing algorithms

Renders an OptCCL schedule as a self-contained interactive HTML page: the
topology with data animated across it, a time scrubber, and one panel per run
so configurations can be compared side by side.

Works on any topology — node positions come from networkx, nothing is hardcoded.

## Example

```shell
optccl run all_gather tools/viz/examples/ring_plain.json 1 \
    --config viz.toml --write-schedule -o plain.json
optccl run all_gather tools/viz/examples/ring_mcast.json 1 \
    --config viz.toml --write-schedule -o mcast.json

python tools/viz/visualize_schedule.py plain.json mcast.json \
    --topology tools/viz/examples/ring_plain.json \
    --label "Pass-through" --label "Multicast" -o cmp.html
```

`viz.toml` is the config this tool needs — see [Config](#config). Without it the
picture is wrong, not just slow.

`--topology` only supplies the layout, so one spec can back every panel as long
as the runs share a topology. Built-in names work too (`--topology a100`).

## Reading the page

| | |
|---|---|
| orange link | direct GPU-to-GPU hop |
| teal link | routed through a switch |
| thickness, dot count | data volume |
| dot speed | fixed — it's the link rate, so a busier link shows *more* dots, not faster ones |
| double-outlined box | component that can `copy`/`reduce` |

Playback runs in schedule time, so longer steps genuinely take longer. Runs of
different lengths finish at different moments; the readout tracks how many are
still going.

## Examples

`ring_plain` / `ring_mcast` / `ring_nosw` are the same ring with a central
switch that is respectively a pass-through, multicast-capable, and absent
(a failed switch). Useful as a three-way comparison.

The unsuffixed specs are 4 GPUs; `_8` and `_16` are the same three variants at
8 and 16. [`gen_topo.py`](../gen/gen_topo.py) emits any size, and writes here
by default:

```shell
python tools/gen/gen_topo.py 8 16 32
```

It reproduces the hand-written 4-GPU specs exactly, give or take a trailing
newline, though it names them `_4` rather than unsuffixed so a regeneration
lands beside them instead of over them. The analysis and scaling tools import
it rather than building their own topologies, so it is the single source of
truth for every family.

### time_steps

`nosw` needs `time_steps >= n/2` — data crosses half the ring to reach the far
side, and the time-expanded LP can't route further than `T` hops. Below that
the solve reports `RMP infeasible ... R is below the achievable rate`, which
points at `-r`, not at `T`. `n = 16` needs `-T 8`:

```shell
optccl run all_gather tools/viz/examples/ring_nosw_16.json 1 -T 8 \
    --config viz.toml --write-schedule -o nosw_16.json
```

`plain` and `mcast` are unaffected — the switch puts every GPU 2 hops away, so
the default `T = 4` covers any size.

## Config

Three settings matter, all in `viz.toml`:

| | |
|---|---|
| `n_workers = 1` | serial tree decomposition |
| `expand_schedule_symmetry = true` | emit every EC member |
| `uniform_chunk_size = 100000` | keep the schedule file loadable |

**`n_workers`** — the default parallel tree decomposition can emit a schedule
that doesn't match the objective the solver reports. On `ring_mcast` it reports
13.333 link-hops while the schedule actually moves 16.000, silently discarding
the switch fan-out. Serial decomposition is consistent, and also removes
run-to-run variance.

**`expand_schedule_symmetry`** — off by default, so the schedule covers one
equivalence-class representative. The viz has no way to know that and draws it
as if it were the whole collective: per-link load reads low by the size of the
class, and any GPU that is a leaf of the representative tree appears to send
nothing at all. On the 4-GPU ring the representative is the broadcast rooted at
`g1`, which makes `g3` look inert.

**`uniform_chunk_size`** — the default (500) writes ~200k chunks per source.
At 16 GPUs that's a 1.6 GB schedule the viz can't load. 100000 leaves
objectives and per-link volumes bit-identical while cutting the file ~180x.
The realized-latency overhead figure drifts up to ~1% from chunk rounding, so
don't take overhead numbers from a run configured this way.
