# Memory-capacity star experiment

Sanity check for the `capacity` field on storage components: does a residency
bound bind where it should, cost what it should, and leave alone what it
shouldn't.

```bash
python tools/memcap/run_experiment.py          # 51 solves -> memcap_out/star_exp.json
python tools/memcap/plot.py                    # -> memcap_out/star_memcap.png
python tools/memcap/run_experiment.py probe    # timing only, one solve per n
```

## The topology

`n` GPUs around one switch that can store, copy and reduce. Up-links are wide
(25), down-links narrow (10), every edge costs 1 — so the LP objective is just
total traffic, and the down-links are the bottleneck. `T = 4`, and `R` is set to
twice the down-link cut bound so that bandwidth is never what binds.

AllGather on this star has a closed-form baseline: each GPU uploads its shard
once and downloads the `n-1` foreign ones, for `n + n(n-1) = n²` units.

## What it sweeps

**GPU buffer.** A GPU's own shard has to be at that GPU at `t = 0` and again at
`t = T`. A buffer holding only `c < 1` of it forces the excess out to the switch
and back. The up-leg is free — the shard is already being uploaded for everyone
else — so only the return trip costs, once per GPU:

```
traffic(c) = n² + n · max(0, 1 - c)
```

Both the cost and the knee at exactly one shard are predictions, not fits.

**Switch buffer.** Expected to cost nothing. Bandwidth rows are a budget over
the whole horizon rather than a per-step rate, so nothing forces data to wait
mid-path — it can stay in flight instead of resident. Worth knowing before
putting a switch-memory number in a report: in this model an intermediate
buffer bound is not what limits you.

## What it checks

`audit()` rebuilds every master row's realized LHS the way `dw.py` symmetrizes
it, so each solve is verified against the whole master — bandwidth rows
included — not just against its own capacity rows.

Over 33 GPU-buffer and 18 switch-buffer solves at `n = 4, 6, 8`:

| check | result |
|---|---|
| LP traffic vs the closed form | max deviation 2.9e-07 |
| realized peak residency vs `min(1, c)` | max deviation 5.8e-07 |
| switch-buffer traffic vs the uncapped baseline | within 4.7e-06 at every bound, down to a zero-byte switch |
| worst master-row violation | 5.8e-07 |

All four sit inside the solver's own tolerance.
