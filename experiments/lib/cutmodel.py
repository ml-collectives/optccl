"""Analytic cut bound for switch copy / reduce payoff.

The question this answers: *when* does giving a switch `copy` and `reduce`
lower a collective's latency, rather than only its traffic?

The model
---------
Fix a GPU-symmetric topology and look at one GPU's cut. Its links partition
into **branches**: the `direct` branch (links to peer GPUs) and one branch per
switch (uplink `u`, downlink `d`). Every byte of a source's `D`-byte shard
leaves along some branch, so the only decision is how to split `D` across
them.

Write `a_b` for the bytes of a source's shard that branch `b` delivers to each
peer in the AllGather half, and `r_b` for the same in the ReduceScatter half.
Then `sum_b a_b = sum_b r_b = D`, and each branch's links carry:

                        uplink (egress)        downlink (ingress)
      direct            (n-1)(a+r)             (n-1)(a+r)
      switch            m_c*a + (n-1)*r        (n-1)*a + m_r*r

with `m_c = 1` when the switch can **copy** and `n-1` when it cannot, and
`m_r = 1` when it can **reduce** and `n-1` when it cannot.

That asymmetry is the whole story. A copy-capable switch is handed one copy
and fans it out, so the *uplink* carries `a` instead of `(n-1)a`; the downlink
is untouched, because every peer must receive the bytes either way. Reduce is
the mirror image: `n-1` partials arrive and one combined copy leaves, so the
*downlink* carries `r` instead of `(n-1)r`.

Latency is then the smallest `T` for which some split keeps every branch's
load within `capacity * T`. `bound()` solves that LP.

What falls out
--------------
*A capability pays off exactly when it shrinks the load on the branch and
direction that is already binding.* Not "the switch is on the widest path" —
the switch's *narrow* direction is what matters, and which direction a
capability relieves is fixed: copy relieves egress, reduce relieves ingress.

Two corollaries worth stating on their own:

1. **Uniform links, single switch.** Let `P` be the GPU's direct-branch
   capacity and `c = u = d` the switch's. With `sigma = c / (P + c)` — the
   switch's share of the GPU's cut — AllReduce gain is

       T_plain / T_mcast = 1 + sigma * (n - 2) / n

   so the payoff is governed by the switch's *share of the cut*, rising to
   `2(n-1)/n` on a star (`sigma = 1`) and vanishing as the GPU's own links
   take over (`sigma -> 0`). This is why uniform-link experiments that only
   ever reported a traffic win were reading a solver artifact, not an
   architectural fact: the gain is real but small, and an auto-determined `R`
   that is itself copy-blind never asks the LP for it.

2. **One capability alone is worthless when links are symmetric.** With
   `u = d`, `copy` shrinks only the uplink and `reduce` only the downlink,
   while AllReduce loads both equally; whichever one is left untouched still
   forces the full `2(n-1)D`. Hence `copyonly == reduceonly == plain`, and
   only the pair moves. Break the symmetry (`u != d`) and the capability
   matching the narrow direction carries the whole gain by itself.

The AllGather-only and ReduceScatter-only cases are the same LP with `r = 0`
or `a = 0`.

Scope: GPU-symmetric topologies whose direct branch is hop-efficient, i.e. a
broadcast tree over the direct links spends one link-hop per receiver. Rings,
stars and full meshes all qualify (a ring broadcast tree spanning `n` nodes
has exactly `n-1` edges for `n-1` receivers). `twotier` models its extra
switch hop explicitly -- see `branches_from_spec`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

# Collectives this model covers, and which halves they run.
HALVES = {
    "all_gather": ("a",),
    "reduce_scatter": ("r",),
    "all_reduce": ("a", "r"),
}


def _env():
    """A Gurobi env built the way the rest of the project builds one.

    Going through `make_gurobi_env` honours the `[gurobi]` WLS credentials in
    `optccl.toml`; a bare `gp.Env()` would ignore them and fail wherever the
    solver itself works.
    """
    try:
        from optccl.config import load_config, make_gurobi_env
        return make_gurobi_env(load_config(None))
    except Exception:
        import gurobipy as gp
        return gp.Env(params={"OutputFlag": 0})


@dataclass
class Branch:
    """One leg of a GPU's cut: its capacities and what the far end may do."""

    name: str
    up: float       # GPU -> network capacity on this branch, GB/s
    dn: float       # network -> GPU capacity on this branch, GB/s
    copy: bool = False      # far end may duplicate (fan-out)
    reduce: bool = False    # far end may combine (fan-in)
    # Link-hops each delivered byte costs beyond the first. 0 for a direct
    # branch or a single switch; a two-tier path pays for its extra hop.
    extra_hops: float = 0.0
    # Capacity of the shared segment an extra hop traverses, if any.
    shared_up: float = float("inf")
    shared_dn: float = float("inf")
    shared_fanout: int = 1  # peers reachable per copy on the shared segment


@dataclass
class CutModel:
    n: int
    D: float
    branches: list[Branch] = field(default_factory=list)


def _lp(model: CutModel, halves: tuple[str, ...]) -> dict:
    """Minimise T subject to every branch's load fitting in capacity*T."""
    import gurobipy as gp
    from gurobipy import GRB

    n, D = model.n, model.D
    env = _env()
    m = gp.Model(env=env)
    T = m.addVar(lb=0.0, name="T")
    # a[b], r[b]: bytes of one source's shard that branch b delivers to each
    # peer, in the AllGather and ReduceScatter half respectively.
    a = {b.name: m.addVar(lb=0.0, ub=D, name=f"a_{b.name}") for b in model.branches}
    r = {b.name: m.addVar(lb=0.0, ub=D, name=f"r_{b.name}") for b in model.branches}
    for half, var in (("a", a), ("r", r)):
        if half in halves:
            m.addConstr(gp.quicksum(var.values()) == D, name=f"split_{half}")
        else:
            for v in var.values():
                m.addConstr(v == 0)

    binding = {}
    for b in model.branches:
        m_c = 1 if b.copy else (n - 1)
        m_r = 1 if b.reduce else (n - 1)
        binding[f"{b.name}.up"] = m.addConstr(
            m_c * a[b.name] + (n - 1) * r[b.name] <= b.up * T, name=f"{b.name}_up")
        binding[f"{b.name}.dn"] = m.addConstr(
            (n - 1) * a[b.name] + m_r * r[b.name] <= b.dn * T, name=f"{b.name}_dn")
        # A branch whose path crosses a second, shared switch pays for that
        # segment too. The shared segment carries one copy per reachable peer
        # group rather than per peer when the far end can fan out.
        if b.extra_hops:
            f = b.shared_fanout
            s_c = 1 if b.copy else f
            s_r = 1 if b.reduce else f
            binding[f"{b.name}.shared_up"] = m.addConstr(
                s_c * a[b.name] + f * r[b.name] <= b.shared_up * T,
                name=f"{b.name}_sup")
            binding[f"{b.name}.shared_dn"] = m.addConstr(
                f * a[b.name] + s_r * r[b.name] <= b.shared_dn * T,
                name=f"{b.name}_sdn")

    m.setObjective(T, GRB.MINIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        return {"latency": float("inf"), "binding": [], "split": {}}

    # Which constraints are tight is the answer to "what is the bottleneck".
    tight = [k for k, con in binding.items() if abs(con.Slack) < 1e-6 * max(1.0, D)]
    out = {
        "latency": T.X,
        "binding": tight,
        "split": {b.name: {"a": a[b.name].X, "r": r[b.name].X} for b in model.branches},
    }
    env.dispose()
    return out


def bound(model: CutModel, collective: str) -> dict:
    """Latency lower bound for `collective`, plus the binding constraints."""
    if collective not in HALVES:
        raise ValueError(f"cutmodel does not cover {collective!r}")
    return _lp(model, HALVES[collective])


# --------------------------------------------------------------------------
# Reading a GPU's branches off a topology spec
# --------------------------------------------------------------------------

def _key(cid) -> tuple:
    return tuple(cid) if isinstance(cid, list) else (cid,)


def branches_from_spec(spec: dict | str, n: int | None = None) -> CutModel:
    """Build the cut model for one representative GPU of a topology spec.

    Reads the capacities off the spec rather than off the generator's flags, so
    it stays correct for hand-authored topologies and for the asymmetric and
    multi-switch variants.
    """
    if isinstance(spec, str):
        with open(spec) as fh:
            spec = json.load(fh)

    caps = {_key(c["id"]): set(c.get("capabilities", [])) for c in spec["components"]}
    gpus = [cid for cid, cs in caps.items() if "gpu" in cs]
    n = n or len(gpus)
    me = gpus[0]
    gpuset = set(gpus)

    # Sum each constraint's bound into the branch its edges belong to. A
    # constraint is attributed to this GPU only if it carries this GPU's edges.
    direct_up = direct_dn = 0.0
    sw_up: dict[tuple, float] = {}
    sw_dn: dict[tuple, float] = {}
    for bc in spec.get("bandwidth_constraints", []):
        edges = [(_key(e[0]), _key(e[1])) for e in bc["edges"]]
        mine = [e for e in edges if me in e]
        if not mine:
            continue
        if len(edges) > 1:
            # A constraint shared across several links bounds them jointly;
            # this GPU's share of it is the fraction of its edges it owns.
            # No spec generated here does that, so flag it rather than guess.
            raise ValueError(
                f"constraint {bc['name']!r} spans {len(edges)} edges; the cut "
                "model needs one bound per link to attribute it to a branch")
        src, dst = mine[0]
        if src == me and dst in gpuset:
            direct_up += bc["bound"]
        elif dst == me and src in gpuset:
            direct_dn += bc["bound"]
        elif src == me:
            sw_up[dst] = sw_up.get(dst, 0.0) + bc["bound"]
        elif dst == me:
            sw_dn[src] = sw_dn.get(src, 0.0) + bc["bound"]

    branches = []
    if direct_up or direct_dn:
        branches.append(Branch("direct", direct_up, direct_dn))
    # Switches striped in parallel are one branch each; the model sums them
    # naturally because each carries its own share of the split.
    for sw in sorted(set(sw_up) | set(sw_dn)):
        branches.append(Branch(
            ".".join(str(x) for x in sw),
            sw_up.get(sw, 0.0), sw_dn.get(sw, 0.0),
            copy="copy" in caps.get(sw, ()), reduce="reduce" in caps.get(sw, ()),
        ))
    return CutModel(n=n, D=100.0, branches=branches)


def sigma_law(n: int, P: float, c: float) -> float:
    """Corollary 1: AllReduce gain `1 + sigma*(n-2)/n` for uniform links."""
    sigma = c / (P + c)
    return 1.0 + sigma * (n - 2) / n


# --------------------------------------------------------------------------
# Two tiers: GPUs on a leaf switch, leaves on a spine
# --------------------------------------------------------------------------
#
# The single-switch model above treats each switch as an independent branch of
# a GPU's cut. A two-tier fabric breaks that: a GPU's leaf uplink carries both
# its intra-node and its inter-node traffic, and the leaf->spine link is shared
# by all `g` GPUs behind that leaf. So the model is written over *link groups*
# instead, with the load on each group derived from how many copies of a shard
# each tier has to carry.
#
# For the AllGather half, with `N = n/g` nodes, per source shard of size D:
#
#   s_dn  copies arriving at a remote leaf   = 1 if the leaf can copy else g
#   s_up  copies the source's leaf sends up  = 1 if the spine can copy
#                                              else (N-1) * s_dn
#   k_up  copies the source puts on its own  = 1 if the leaf can copy
#         GPU->leaf link                       else (g-1) + s_up
#
# A plain leaf cannot duplicate, so the source must hand it every copy it will
# forward -- one per local peer plus one per copy bound for the spine. That is
# why leaf capability is worth more than spine capability under
# oversubscription: it shrinks `s_up`, which is what crosses the narrow link.
#
# One mechanism the closed form above misses: when a leaf cannot copy, a node
# can pull *one* copy from the spine, hand it to a single local GPU, and have
# that GPU re-upload it for its node-mates. That trades spine->leaf load for
# GPU->leaf load, which is a win exactly when the spine is the narrow tier.
# `phi` is the fraction of shards delivered that way, and it is an LP variable
# rather than an assumption.
#
# The ReduceScatter half is the mirror image under copy<->reduce and
# up<->down, so the same quantities are recomputed with the reduce flags and
# the arrows reversed. AllReduce loads each link group with the sum.


@dataclass
class TwoTier:
    n: int                  # total GPUs
    g: int                  # GPUs per leaf
    D: float = 100.0        # bytes each GPU contributes, GB
    leaf_copy: bool = False
    leaf_reduce: bool = False
    spine_copy: bool = False
    spine_reduce: bool = False
    u: float = 25.0         # GPU -> leaf
    d: float = 25.0         # leaf -> GPU
    U: float = 100.0        # leaf -> spine
    Dn: float = 100.0       # spine -> leaf

    @property
    def nodes(self) -> int:
        return self.n // self.g


def twotier_bound(t: TwoTier, collective: str) -> dict:
    """Latency lower bound on a leaf/spine fabric, plus the binding groups."""
    import gurobipy as gp
    from gurobipy import GRB

    if collective not in HALVES:
        raise ValueError(f"cutmodel does not cover {collective!r}")
    halves = HALVES[collective]
    n, g, N, D = t.n, t.g, t.nodes, t.D
    if N < 2:
        raise ValueError("twotier needs at least 2 nodes; use the star model")

    env = _env()
    m = gp.Model(env=env)
    T = m.addVar(lb=0.0, name="T")
    # Fraction of shards delivered into a node by one spine copy plus a local
    # GPU re-upload, rather than by one spine copy per receiving GPU. Only
    # meaningful where the leaf cannot fan out for itself.
    phi = {h: m.addVar(lb=0.0, ub=1.0, name=f"phi_{h}") for h in ("a", "r")}

    # Per-link-group loads, accumulated over both halves.
    load = {"gpu_up": 0.0, "gpu_dn": 0.0, "leaf_up": 0.0, "leaf_dn": 0.0}

    if "a" in halves:
        f = phi["a"] if not t.leaf_copy else 0.0
        # Copies arriving at a remote leaf per remote source: 1 where the leaf
        # fans out or a local GPU relays, g otherwise.
        s_dn = 1.0 if t.leaf_copy else (f * 1.0 + (1 - f) * g)
        s_up = 1.0 if t.spine_copy else (N - 1) * s_dn
        # The relaying GPU re-uploads for its g-1 node-mates; by symmetry each
        # GPU relays an equal share of the node's inbound shards.
        relay_up = 0.0 if t.leaf_copy else f * (N - 1) * (g - 1) * D
        k_up = 1.0 if t.leaf_copy else ((g - 1) + s_up)
        load["gpu_up"] += k_up * D + relay_up
        load["gpu_dn"] += (n - 1) * D          # ingress: every shard, once
        load["leaf_up"] += g * s_up * D
        load["leaf_dn"] += (N - 1) * g * s_dn * D

    if "r" in halves:
        f = phi["r"] if not t.leaf_reduce else 0.0
        r_up = 1.0 if t.leaf_reduce else (f * 1.0 + (1 - f) * g)
        r_spine = 1.0 if t.spine_reduce else (N - 1) * r_up
        relay_dn = 0.0 if t.leaf_reduce else f * (N - 1) * (g - 1) * D
        k_dn = 1.0 if t.leaf_reduce else ((g - 1) + r_spine)
        load["gpu_up"] += (n - 1) * D          # egress: its partial of every shard
        load["gpu_dn"] += k_dn * D + relay_dn
        load["leaf_up"] += (N - 1) * g * r_up * D
        load["leaf_dn"] += g * r_spine * D

    cap = {"gpu_up": t.u, "gpu_dn": t.d, "leaf_up": t.U, "leaf_dn": t.Dn}
    cons = {k: m.addConstr(load[k] <= cap[k] * T, name=k) for k in load}
    m.setObjective(T, GRB.MINIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        env.dispose()
        return {"latency": float("inf"), "binding": [], "phi": {}}

    tight = [k for k, c in cons.items() if abs(c.Slack) < 1e-6 * max(1.0, D)]
    out = {
        "latency": T.X,
        "binding": tight,
        "phi": {h: phi[h].X for h in halves},
        "load": {k: (v.getValue() if hasattr(v, "getValue") else float(v))
                 for k, v in load.items()},
    }
    env.dispose()
    return out


def twotier_from_spec(spec: dict | str, n: int | None = None,
                      D: float = 100.0) -> TwoTier:
    """Read a twotier model off a generated spec."""
    if isinstance(spec, str):
        with open(spec) as fh:
            spec = json.load(fh)
    caps = {_key(c["id"]): set(c.get("capabilities", [])) for c in spec["components"]}
    gpus = [cid for cid, cs in caps.items() if "gpu" in cs]
    leaves = sorted(cid for cid in caps if cid[0] == "lf")
    spine = next(cid for cid in caps if cid[0] == "sp")
    n = n or len(gpus)
    def get(prefix):
        return next(bc["bound"] for bc in spec["bandwidth_constraints"]
                    if bc["name"].startswith(prefix))
    return TwoTier(
        n=n, g=n // len(leaves), D=D,
        leaf_copy="copy" in caps[leaves[0]], leaf_reduce="reduce" in caps[leaves[0]],
        spine_copy="copy" in caps[spine], spine_reduce="reduce" in caps[spine],
        u=get("leaf_up"), d=get("leaf_dn"),
        U=get("spine_up"), Dn=get("spine_dn"),
    )


# --------------------------------------------------------------------------
# Several collectives at once
# --------------------------------------------------------------------------
#
# Concurrency does not change the mechanism, only the bookkeeping: each
# collective puts its own load on the same link groups, and the loads add. So
# the interesting quantity is not "does the gain grow with concurrency" but
# *what fraction of the offered load is shaped so a capability can touch it*.
#
# AllGather bytes are fan-out shaped (copy helps), ReduceScatter bytes are
# fan-in shaped (reduce helps), and All-to-All bytes are neither -- every byte
# has one destination, so no amount of in-network capability removes any of
# them. A mix that is half All-to-All therefore dilutes the achievable gain
# roughly in proportion, which is the opposite of expecting capabilities to
# pay off *more* under concurrency.


@dataclass
class Demand:
    """One collective in a mix, from the point of view of a participating GPU."""

    kind: str               # all_gather | reduce_scatter | all_reduce | all_to_all
    members: int            # participants, m
    per_gpu: float          # bytes this GPU contributes, GB


def _mix_halves(dem: Demand):
    """(half, bytes_to_place) pairs this demand contributes.

    'p' is the capability-neutral half: point-to-point bytes that must cross
    the cut once per destination no matter what the switch can do.
    """
    if dem.kind == "all_to_all":
        return [("p", dem.per_gpu * (dem.members - 1))]
    if dem.kind == "all_reduce":
        return [("a", dem.per_gpu), ("r", dem.per_gpu)]
    return [({"all_gather": "a", "reduce_scatter": "r"}[dem.kind], dem.per_gpu)]


def mix_bound(model: CutModel, demands: list[Demand],
              direct_hops: dict[str, float] | None = None) -> dict:
    """Latency lower bound for a set of collectives sharing the topology.

    Every GPU is assumed to take the same role in every collective -- true for
    the mixes `gen_workload.py` emits, where each GPU sits in exactly one
    tensor-parallel group and one data-parallel group.

    `direct_hops[kind]` scales the direct branch's cost for a collective whose
    participants are not adjacent: the branch spends one link-hop per receiver
    only when the group's spanning tree is contiguous (a ring segment, a mesh).
    A rail-aligned group strided across a ring costs more, and passing the
    stride here keeps the bound honest. Branchless families (star, nvswitch)
    ignore it.
    """
    import gurobipy as gp
    from gurobipy import GRB

    direct_hops = direct_hops or {}
    env = _env()
    m = gp.Model(env=env)
    T = m.addVar(lb=0.0, name="T")

    up_load = {b.name: gp.LinExpr() for b in model.branches}
    dn_load = {b.name: gp.LinExpr() for b in model.branches}

    for k, dem in enumerate(demands):
        mm = dem.members
        for half, total in _mix_halves(dem):
            x = {b.name: m.addVar(lb=0.0, ub=total, name=f"x{k}_{half}_{b.name}")
                 for b in model.branches}
            m.addConstr(gp.quicksum(x.values()) == total)
            for b in model.branches:
                if b.name == "direct":
                    # Each of the m-1 peers must receive it, at `hops` link-hops
                    # of this GPU's direct capacity per delivered byte.
                    h = direct_hops.get(dem.kind, 1.0)
                    up_load[b.name] += h * (mm - 1) * x[b.name]
                    dn_load[b.name] += h * (mm - 1) * x[b.name]
                elif half == "p":
                    up_load[b.name] += x[b.name]
                    dn_load[b.name] += x[b.name]
                elif half == "a":
                    up_load[b.name] += (1 if b.copy else (mm - 1)) * x[b.name]
                    dn_load[b.name] += (mm - 1) * x[b.name]
                else:  # "r"
                    up_load[b.name] += (mm - 1) * x[b.name]
                    dn_load[b.name] += (1 if b.reduce else (mm - 1)) * x[b.name]

    cons = {}
    for b in model.branches:
        cons[f"{b.name}.up"] = m.addConstr(up_load[b.name] <= b.up * T)
        cons[f"{b.name}.dn"] = m.addConstr(dn_load[b.name] <= b.dn * T)

    m.setObjective(T, GRB.MINIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        env.dispose()
        return {"latency": float("inf"), "binding": []}
    out = {"latency": T.X,
           "binding": [k for k, c in cons.items() if abs(c.Slack) < 1e-6]}
    env.dispose()
    return out


def demands_from_workload(spec: dict | str) -> list[Demand]:
    """Read one GPU's share of a workload spec as a list of Demands.

    Collectives are grouped by (kind, size, demand) and divided by the number
    of GPUs they cover, so a mix with one TP group per node contributes once
    per GPU rather than once per group.
    """
    if isinstance(spec, str):
        with open(spec) as fh:
            spec = json.load(fh)
    seen: dict[tuple, int] = {}
    gpus: set = set()
    for c in spec["collectives"]:
        parts = [_key(p) for p in c["participants"]]
        gpus.update(parts)
        key = (c["type"], len(parts), float(c["demand"]))
        seen[key] = seen.get(key, 0) + 1
    out = []
    for (kind, members, demand), count in seen.items():
        # count * members participations spread over every GPU in the workload
        share = count * members / max(1, len(gpus))
        out.append(Demand(kind, members, demand * share))
    return out
