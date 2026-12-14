#!/usr/bin/env python3
"""Emit the example topology specs at any GPU count.

Four families, each with a pass-through and a multicast-capable central switch:

  ring      GPUs wired in a ring, plus the switch
  star      GPUs wired *only* to the switch -- every transfer is 2 hops
  fc        GPUs wired to every peer (full mesh), plus the switch
  nvswitch  GPUs striped across S switches, no direct links (HGX wiring)
  twotier   GPUs on a per-node leaf switch, leaves on one spine (rail wiring)

Switch variants:

  plain  pass-through: routes flow, cannot duplicate it
  mcast  copy/reduce: fans one inbound copy out to many
  nosw   switch absent -- ring/fc only (a star with no switch has no edges)

twotier adds a second axis the single-switch families do not have: *where* the
capability lives. `plain`/`copyonly`/`reduceonly`/`mcast` set both tiers alike,
and `leafcap`/`spinecap` give copy+reduce to one tier only, so a result can be
attributed to the tier that produced it. --oversub narrows the leaf->spine
links relative to the GPUs behind them, which is what decides whether the
spine's capability or the leaf's is the one that matters.

Switch links can be asymmetric (--sw-up / --sw-dn). With a narrow uplink the
bottleneck moves to the send side, which is the only regime where a multicast
switch changes algorithmic bandwidth on a fan-out collective: every GPU must
receive the same bytes either way, so fan-out saves traffic but not time.

--link-bound is per direct GPU-GPU link on the ring, but a per-GPU *budget* on
the mesh: fc splits it across the n-1 peer links, so per-GPU egress stays at
--link-bound regardless of n and matches the budget the star's uplink gets.
Giving every peer link the full bound instead would grow mesh egress as
(n-1)*bound, which wins by bandwidth rather than by topology.

nvswitch likewise splits --sw-up / --sw-dn across its S switches, which is how
an HGX baseboard stripes each GPU's NVLinks. Under bandwidth constraints alone
that is the same cut as a one-switch star; --sw-reduce adds a per-switch
in-network reduction capacity, which is what makes S switches differ from one.

    python tools/viz/examples/gen_topo.py 8 16
    python tools/viz/examples/gen_topo.py 4 --family star
    python tools/viz/examples/gen_topo.py 8 --family star --sw-up 25 --sw-dn 100
    python tools/gen/gen_topo.py 8 --family nvswitch --sw-reduce 25
"""

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(os.path.dirname(HERE), "viz", "examples")

LINK_BOUND = 25
NVSWITCHES = 4  # switches per baseboard; HGX H100 has 4, DGX A100 has 6
# Switch capability sets. "mcast" bundles both features, which is what a
# SHARP-class switch offers; copyonly/reduceonly split them so a result can
# be attributed to replication or to in-network reduction rather than to
# "multicast" as an undifferentiated whole.
SW_CAPS = {
    "plain": [],
    "copyonly": ["copy"],
    "reduceonly": ["reduce"],
    "mcast": ["copy", "reduce"],
}
VARIANTS = ("plain", "mcast", "copyonly", "reduceonly", "nosw",
            "leafcap", "spinecap")
FAMILIES = ("ring", "star", "fc", "nvswitch", "twotier")
GPUS_PER_NODE = 4  # twotier: GPUs behind each leaf switch
# twotier capability placement: variant -> (leaf capabilities, spine ones).
# The shared names set both tiers alike so they mean the same thing they mean
# in every other family; leafcap/spinecap isolate one tier.
TWOTIER_CAPS = {
    "plain": ([], []),
    "copyonly": (["copy"], ["copy"]),
    "reduceonly": (["reduce"], ["reduce"]),
    "mcast": (["copy", "reduce"], ["copy", "reduce"]),
    "leafcap": (["copy", "reduce"], []),
    "spinecap": ([], ["copy", "reduce"]),
}
# Variants that only make sense where there are two tiers to tell apart.
TWOTIER_ONLY = ("leafcap", "spinecap")
# Families where removing the switch still leaves a connected graph.
NOSW_FAMILIES = ("ring", "fc")


def gen(n: int, variant: str, family: str = "ring", bounds: dict | None = None,
        switches: int = NVSWITCHES, sw_reduce: float | None = None,
        gpus_per_node: int = GPUS_PER_NODE) -> dict:
    """bounds overrides any of ring / sw_up / sw_dn; each defaults to LINK_BOUND.

    ``switches`` and ``sw_reduce`` apply to the nvswitch family only;
    ``gpus_per_node`` and the spine_up/spine_dn bounds to twotier only.
    """
    bw = {"ring": LINK_BOUND, "sw_up": LINK_BOUND, "sw_dn": LINK_BOUND}
    bw.update(bounds or {})
    # A leaf's spine links default to the full bandwidth of the GPUs behind it,
    # i.e. no oversubscription; --oversub divides it.
    bw.setdefault("spine_up", bw["sw_up"] * gpus_per_node)
    bw.setdefault("spine_dn", bw["sw_dn"] * gpus_per_node)

    gpus = [["g", i] for i in range(1, n + 1)]
    components = [{"id": g, "capabilities": ["gpu"]} for g in gpus]
    edges: list = []
    bcs: list = []
    rcs: list = []

    def link(a, b, name, bound):
        edges.append({"src": a, "dst": b, "cost": 1})
        bcs.append({"name": name, "edges": [[a, b]], "bound": bound})

    if family == "ring":
        for i in range(n):
            a, b = gpus[i], gpus[(i + 1) % n]
            link(a, b, f"ring_{a[1]}_{b[1]}", bw["ring"])
            link(b, a, f"ring_{b[1]}_{a[1]}", bw["ring"])

    if family == "fc":
        # Per-GPU budget split across peers, so egress is bw["ring"] at every n.
        peer = bw["ring"] / (n - 1)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                a, b = gpus[i], gpus[j]
                link(a, b, f"fc_{a[1]}_{b[1]}", peer)

    if family == "nvswitch":
        # Each GPU's links striped across every switch: S up and S down, each
        # carrying 1/S of the per-GPU budget.
        up, dn = bw["sw_up"] / switches, bw["sw_dn"] / switches
        for j in range(1, switches + 1):
            sw = ["nvs", j]
            components.append({"id": sw, "capabilities": list(SW_CAPS[variant])})
            for g in gpus:
                link(g, sw, f"nvs_up_{g[1]}_{j}", up)
                link(sw, g, f"nvs_dn_{j}_{g[1]}", dn)
            # A reduction bound is only legal on a node that declares `reduce`.
            if sw_reduce is not None and "reduce" in SW_CAPS[variant]:
                rcs.append({"name": f"nvs_reduce_{j}", "node": sw,
                            "bound": sw_reduce})
    elif family == "twotier":
        # GPUs -> their node's leaf -> one spine. Every remote transfer is four
        # hops, so both tiers sit on the path and either one's capability can
        # be the one that matters.
        leaf_caps, spine_caps = TWOTIER_CAPS[variant]
        spine = ["sp", 1]
        components.append({"id": spine, "capabilities": list(spine_caps)})
        for k in range(1, n // gpus_per_node + 1):
            leaf = ["lf", k]
            components.append({"id": leaf, "capabilities": list(leaf_caps)})
            for g in gpus[(k - 1) * gpus_per_node:k * gpus_per_node]:
                link(g, leaf, f"leaf_up_{g[1]}", bw["sw_up"])
                link(leaf, g, f"leaf_dn_{g[1]}", bw["sw_dn"])
            link(leaf, spine, f"spine_up_{k}", bw["spine_up"])
            link(spine, leaf, f"spine_dn_{k}", bw["spine_dn"])

    elif variant != "nosw":
        sw = ["sw", 1]
        components.append({"id": sw, "capabilities": list(SW_CAPS[variant])})
        for g in gpus:
            link(g, sw, f"sw_up_{g[1]}", bw["sw_up"])
            link(sw, g, f"sw_dn_{g[1]}", bw["sw_dn"])

    spec = {
        "format": "optccl-topology-spec",
        "components": components,
        "nics": [],
        "edges": edges,
        "bandwidth_constraints": bcs,
    }
    # Omitted when empty so the stock specs keep the bytes they have always had.
    if rcs:
        spec["reduction_constraints"] = rcs
    return spec


def bound_slug(bounds: dict, switches: int = NVSWITCHES,
               sw_reduce: float | None = None, gpus_per_node: int | None = None,
               oversub: float = 1.0) -> str:
    """Filename suffix -- empty when every link is the default, so the stock
    specs keep the names (and bytes) they have always had."""
    fmt = lambda v: format(v, "g")
    slug = ""
    tiers = {k: v for k, v in bounds.items() if k.startswith("spine_")}
    if not all(v == LINK_BOUND for k, v in bounds.items() if k not in tiers):
        if bounds["sw_up"] == bounds["sw_dn"]:
            slug = f"_bw{fmt(bounds['ring'])}"
        else:
            slug = f"_up{fmt(bounds['sw_up'])}dn{fmt(bounds['sw_dn'])}"
    if gpus_per_node is not None:
        slug += f"_g{gpus_per_node}"
    if oversub != 1.0:
        slug += f"_os{fmt(oversub)}"
    if switches != NVSWITCHES:
        slug += f"_s{switches}"
    if sw_reduce is not None:
        slug += f"_rb{fmt(sw_reduce)}"
    return slug


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sizes", type=int, nargs="+", help="GPU counts to emit")
    ap.add_argument("--family", choices=FAMILIES, default="ring")
    ap.add_argument("--variant", choices=VARIANTS, action="append",
                    help="repeatable; default is every variant the family supports")
    ap.add_argument("--link-bound", type=float, default=LINK_BOUND,
                    help=f"direct GPU-GPU link bandwidth, or the per-GPU budget "
                         f"split across peers on fc (default: {LINK_BOUND})")
    ap.add_argument("--sw-up", type=float, default=None,
                    help="GPU->switch bandwidth (default: --link-bound)")
    ap.add_argument("--sw-dn", type=float, default=None,
                    help="switch->GPU bandwidth (default: --link-bound)")
    ap.add_argument("-S", "--switches", type=int, default=NVSWITCHES,
                    help=f"nvswitch only: switches to stripe across "
                         f"(default: {NVSWITCHES})")
    ap.add_argument("--sw-reduce", type=float, default=None,
                    help="nvswitch only: per-switch in-network reduction "
                         "capacity in GB/s (default: unbounded)")
    ap.add_argument("-g", "--gpus-per-node", type=int, default=GPUS_PER_NODE,
                    help=f"twotier only: GPUs behind each leaf switch "
                         f"(default: {GPUS_PER_NODE})")
    ap.add_argument("--oversub", type=float, default=1.0,
                    help="twotier only: leaf->spine oversubscription. 1 gives a "
                         "leaf the full bandwidth of its GPUs; 4 gives it a "
                         "quarter (default: 1)")
    # The committed specs live beside the visualizer that reads them, not
    # beside this script.
    ap.add_argument("-d", "--outdir", default=EXAMPLES_DIR)
    args = ap.parse_args()

    bounds = {
        "ring": args.link_bound,
        "sw_up": args.sw_up if args.sw_up is not None else args.link_bound,
        "sw_dn": args.sw_dn if args.sw_dn is not None else args.link_bound,
    }
    if args.switches < 1:
        raise SystemExit(f"need at least 1 switch, got {args.switches}")
    if args.oversub <= 0:
        raise SystemExit(f"oversubscription must be positive, got {args.oversub}")
    if args.family == "twotier":
        if args.gpus_per_node < 1:
            raise SystemExit(f"need at least 1 GPU per node, got "
                             f"{args.gpus_per_node}")
        bounds["spine_up"] = bounds["sw_up"] * args.gpus_per_node / args.oversub
        bounds["spine_dn"] = bounds["sw_dn"] * args.gpus_per_node / args.oversub

    # A star or an nvswitch with no switch has no edges at all, and only
    # twotier has two tiers to place a capability on.
    variants = args.variant or VARIANTS
    if args.family not in NOSW_FAMILIES:
        if args.variant and "nosw" in args.variant:
            raise SystemExit(f"{args.family} has no 'nosw' variant -- removing the "
                             "switch disconnects it")
        variants = [v for v in variants if v != "nosw"]
    if args.family != "twotier":
        bad = [v for v in (args.variant or ()) if v in TWOTIER_ONLY]
        if bad:
            raise SystemExit(f"{args.family} has no {bad[0]!r} variant -- only "
                             "twotier has separate tiers to place capability on")
        variants = [v for v in variants if v not in TWOTIER_ONLY]

    slug = bound_slug(bounds, args.switches, args.sw_reduce,
                      args.gpus_per_node if args.family == "twotier" else None,
                      args.oversub)
    for n in args.sizes:
        if args.family == "ring" and n < 3:
            raise SystemExit(f"need at least 3 GPUs for a ring, got {n}")
        if n < 2:
            raise SystemExit(f"need at least 2 GPUs, got {n}")
        if args.family == "twotier" and n % args.gpus_per_node:
            raise SystemExit(f"{n} GPUs does not divide into nodes of "
                             f"{args.gpus_per_node}")
        os.makedirs(args.outdir, exist_ok=True)
        for variant in variants:
            path = os.path.join(args.outdir, f"{args.family}_{variant}_{n}{slug}.json")
            with open(path, "w") as fh:
                json.dump(gen(n, variant, args.family, bounds,
                              args.switches, args.sw_reduce,
                              args.gpus_per_node), fh, indent=2)
                fh.write("\n")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
