#!/usr/bin/env python3
"""Emit `optccl` workload specs for the collective mixes LLM jobs actually run.

There is no single "standard collective mix", but there is a standard *mapping*
from parallelism strategy to collective, and the mixes below are the ones that
run concurrently in mainstream training and inference stacks:

  tp        Tensor parallelism, Megatron-style: two AllReduce per transformer
            layer (after the attention projection and after the MLP), over the
            GPUs of one node. Activation-sized and on the critical path.
  fsdp      FSDP / ZeRO-3: ReduceScatter of the current layer's gradients while
            AllGather prefetches the next layer's parameters. The two run
            concurrently by design -- and they exercise *different* switch
            capabilities, reduce for one and copy for the other, which makes
            this the sharpest test of whether the two are superadditive.
  tp_dp     Megatron + ZeRO: per-node TP AllReduce concurrent with a
            cross-node DP ReduceScatter+AllGather. The DP groups are
            rail-aligned (same local rank in every node), which is how real
            clusters place them.
  moe       Mixture of experts: All-to-All dispatch and combine for expert
            parallelism, concurrent with the TP AllReduce. All-to-All moves
            distinct bytes to distinct destinations, so no switch capability
            can help it -- it is the capability-neutral load that dilutes
            whatever the AllReduce gains.
  decode    Inference decode: the TP AllReduce alone but tiny, repeated. Shows
            the latency-bound regime where bandwidth bounds stop being what
            matters.

Demands are per collective in GB. The defaults keep the *ratios* that matter
rather than pretending to model a specific checkpoint: TP activation traffic
per layer is much smaller than a DP parameter shard, and MoE dispatch is
comparable to TP.

    python tools/analysis/gen_workload.py --mix fsdp --gpus 16 \
        --topology specs/star_mcast_16.json -o wl.json
    python tools/analysis/gen_workload.py --mix tp_dp --gpus 16 --tp 4 \
        --topology specs/twotier_mcast_16_g4.json -o wl.json
"""

import argparse
import json
import os

MIXES = ("tp", "fsdp", "tp_dp", "moe", "decode")
# Per-collective demand in GB. Ratios follow a transformer layer's traffic:
# an activation-sized TP exchange, a larger parameter/gradient shard for DP,
# and an MoE dispatch on the order of the activations.
DEMANDS = {"tp": 8.0, "dp": 32.0, "moe": 8.0, "decode": 0.05}


def gpu(i, num_nodes=1):
    """Participant entry for GPU index `i` (1-based).

    The expansion only prefixes a node index when there is more than one node,
    so a single-node spec addresses its GPUs as bare ids.
    """
    return ["g", i] if num_nodes == 1 else [0, ["g", i]]


def groups(n, size, rail=False):
    """Partition 1..n into groups of `size`.

    Contiguous groups put a group inside one node of a twotier fabric, which
    is where tensor parallelism goes. `rail` instead strides across nodes,
    taking the same local rank from each -- how data-parallel groups are
    placed on a rail-optimised cluster.
    """
    if n % size:
        raise SystemExit(f"{n} GPUs does not divide into groups of {size}")
    if rail:
        stride = n // size
        return [[j + k * stride for k in range(size)]
                for j in range(1, stride + 1)]
    return [list(range(s, s + size)) for s in range(1, n + 1, size)]


def collectives(mix, n, tp, demands, num_nodes=1):
    """The collective set for one mix, as workload-spec entries."""
    out = []

    def add(name, ctype, members, group, demand, repeats=None):
        c = {"name": name, "type": ctype, "group": group,
             "participants": [gpu(i, num_nodes) for i in members],
             "demand": demand}
        if repeats:
            c["sequential_repeats"] = repeats
        out.append(c)

    if mix in ("tp", "tp_dp", "moe", "decode"):
        d = demands["decode"] if mix == "decode" else demands["tp"]
        for k, members in enumerate(groups(n, tp)):
            # Two AllReduce per layer: attention output, then MLP output.
            for half, tag in ((0, "attn"), (1, "mlp")):
                add(f"tp_{tag}_{k}", "all_reduce", members, "tp", d)

    if mix == "fsdp":
        # One group over every GPU: gradients out, parameters in, together.
        members = list(range(1, n + 1))
        add("dp_grad", "reduce_scatter", members, "dp", demands["dp"])
        add("dp_param", "all_gather", members, "dp", demands["dp"])

    if mix == "tp_dp":
        # Rail-aligned DP groups: one GPU per node, same local rank.
        for k, members in enumerate(groups(n, n // tp, rail=True)):
            add(f"dp_grad_{k}", "reduce_scatter", members, "dp", demands["dp"])
            add(f"dp_param_{k}", "all_gather", members, "dp", demands["dp"])

    if mix == "moe":
        # Expert parallelism spans every GPU: dispatch tokens, combine results.
        members = list(range(1, n + 1))
        add("ep_dispatch", "all_to_all", members, "ep", demands["moe"])
        add("ep_combine", "all_to_all", members, "ep", demands["moe"])

    return out


def build(mix, n, tp, topology, num_nodes=1, demands=None):
    demands = {**DEMANDS, **(demands or {})}
    return {
        "format": "optccl-workload-spec",
        "topology": topology,
        "num_nodes": num_nodes,
        "collectives": collectives(mix, n, tp, demands, num_nodes),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", required=True, choices=MIXES)
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--tp", type=int, default=4,
                    help="tensor-parallel group size (default 4)")
    ap.add_argument("--topology", required=True,
                    help="built-in name, or a path the workload spec will "
                         "resolve relative to its own location")
    ap.add_argument("--num-nodes", type=int, default=1)
    for key, val in DEMANDS.items():
        ap.add_argument(f"--demand-{key}", type=float, default=val,
                        help=f"GB per {key} collective (default {val:g})")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    demands = {k: getattr(args, f"demand_{k}") for k in DEMANDS}
    spec = build(args.mix, args.gpus, args.tp, args.topology,
                 args.num_nodes, demands)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(spec, fh, indent=1)
        fh.write("\n")
    kinds = {}
    for c in spec["collectives"]:
        kinds[c["type"]] = kinds.get(c["type"], 0) + 1
    print(f"wrote {args.output}: " + ", ".join(f"{v}x {k}" for k, v in kinds.items()))


if __name__ == "__main__":
    main()
