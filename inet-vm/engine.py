"""
inet-vm: Pure-Python Interaction Combinators + Ivy-lite Net Engine
& Frostbite-inspired 2D Spatial Work-Stealing Mesh Simulator.

Implements Yves Lafont's Interaction Combinators (CON, DUP, ERA) extended with
Ivy/HVM-style scalar arithmetic (NUM, OP1, OP2), strictly 3-port binary switch
(SWI), and lazy recursive templates (REF).

Every active pair (two principal ports facing each other) is strictly local and
disjoint from all other active pairs, guaranteeing Strong Confluence (the exact
diamond property): every reduction order — FIFO, LIFO, random, synchronous
parallel, or decentralized tile work-stealing — converges to the exact same
canonical result in the exact same number of interactions.
"""

from __future__ import annotations

import operator
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

Port = Tuple[int, int]  # (node_id, port_index); port 0 is always principal

OPS: Dict[str, Callable[[int, int], int]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "//": operator.floordiv,
    "%": operator.mod,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "<<": operator.lshift,
    ">>": operator.rshift,
    "==": lambda a, b: 1 if a == b else 0,
    "!=": lambda a, b: 1 if a != b else 0,
    "<": lambda a, b: 1 if a < b else 0,
    ">": lambda a, b: 1 if a > b else 0,
    "<=": lambda a, b: 1 if a <= b else 0,
    ">=": lambda a, b: 1 if a >= b else 0,
}


@dataclass
class Node:
    nid: int
    kind: str  # ROOT, CON, DUP, ERA, NUM, OP1, OP2, SWI, REF
    val: Any = None  # label for DUP, int for NUM, op str for OP1, (op, lhs) for OP2, name for REF
    arity: int = 0  # number of auxiliary ports (0, 1, or 2)


@dataclass
class ReductionStats:
    interactions: int = 0
    annihilations: int = 0
    commutations: int = 0
    erasures: int = 0
    num_ops: int = 0
    ref_expansions: int = 0
    parallel_steps: int = 0
    max_frontier: int = 0
    frontier_trace: List[int] = field(default_factory=list)


class InteractionNet:
    """Mutable graph of 1..3-port interaction nodes with explicit active-pair tracking."""

    def __init__(self, defs: Optional[Dict[str, Callable[["InteractionNet"], Port]]] = None):
        self.nodes: Dict[int, Node] = {}
        self.wires: Dict[Port, Port] = {}
        self.active_pairs: List[Tuple[int, int]] = []
        self._active_set: set[Tuple[int, int]] = set()
        self._next_id: int = 1
        self.defs: Dict[str, Callable[["InteractionNet"], Port]] = dict(defs or {})
        self.root_id = self._add_node("ROOT", None, arity=0)

    def _add_node(self, kind: str, val: Any = None, arity: int = 0) -> int:
        nid = self._next_id
        self._next_id += 1
        self.nodes[nid] = Node(nid=nid, kind=kind, val=val, arity=arity)
        return nid

    # --- Node constructors ---
    def con(self) -> int:
        return self._add_node("CON", None, arity=2)

    def dup(self, label: int = 0) -> int:
        return self._add_node("DUP", label, arity=2)

    def era(self) -> int:
        return self._add_node("ERA", None, arity=0)

    def num(self, n: int) -> int:
        return self._add_node("NUM", int(n), arity=0)

    def op1(self, op: str) -> int:
        if op not in OPS:
            raise ValueError(f"Unknown op: {op}")
        return self._add_node("OP1", op, arity=2)

    def op2(self, op: str, lhs: int) -> int:
        return self._add_node("OP2", (op, int(lhs)), arity=1)

    def swi(self) -> int:
        return self._add_node("SWI", None, arity=2)

    def ref(self, name: str) -> int:
        if name not in self.defs:
            raise KeyError(f"Unknown template REF: {name}")
        return self._add_node("REF", name, arity=0)

    @property
    def root_port(self) -> Port:
        return (self.root_id, 0)

    def connect(self, p: Port, q: Port) -> Optional[Tuple[int, int]]:
        """Wire port p <-> port q; register active pair if both are non-ROOT principal ports."""
        if p == q:
            return None
        self.wires[p] = q
        self.wires[q] = p
        u, pu = p
        v, pv = q
        if pu == 0 and pv == 0 and u != self.root_id and v != self.root_id:
            pair = (u, v) if u < v else (v, u)
            if pair not in self._active_set:
                self._active_set.add(pair)
                self.active_pairs.append(pair)
                return pair
        return None

    def _detach_ports(self, ports: List[Port]) -> Dict[Port, Port]:
        """Detach all wires touching `ports` and return the symmetric adjacency map."""
        adj: Dict[Port, Port] = {}
        for p in ports:
            q = self.wires.pop(p, None)
            if q is not None:
                self.wires.pop(q, None)
                adj[p] = q
                adj[q] = p
        return adj

    def _remove_pair_nodes(self, u: int, v: int) -> Tuple[List[Optional[Port]], List[Optional[Port]], Dict[Port, Port]]:
        self.wires.pop((u, 0), None)
        self.wires.pop((v, 0), None)
        u_ports = [(u, i) for i in range(1, self.nodes[u].arity + 1)]
        v_ports = [(v, i) for i in range(1, self.nodes[v].arity + 1)]
        adj = self._detach_ports(u_ports + v_ports)
        u_aux = [adj.get(p) for p in u_ports]
        v_aux = [adj.get(p) for p in v_ports]
        del self.nodes[u]
        del self.nodes[v]
        return u_aux, v_aux, adj

    def _splice_ports(
        self,
        internal_pairs: List[Tuple[Port, Port]],
        adj: Dict[Port, Port],
        link: Callable[[Optional[Port], Optional[Port]], None],
    ) -> None:
        """
        Contract a set of internal ports bridged by `internal_pairs` (e.g. annihilation
        u.1==v.1, u.2==v.2) while preserving any direct self-wires (like λx. x where u.1—u.2).
        """
        internal_set = set()
        bridge: Dict[Port, Port] = {}
        for a, b in internal_pairs:
            internal_set.add(a)
            internal_set.add(b)
            bridge[a] = b
            bridge[b] = a

        # External endpoints connected into internal_set
        externals = [p for p in adj.keys() if p not in internal_set]
        seen = set()
        for ext in externals:
            if ext in seen:
                continue
            cur = adj[ext]  # first internal port
            while cur in internal_set:
                nxt = bridge[cur]  # cross annihilation bridge
                other = adj.get(nxt)
                if other is None:
                    cur = nxt
                    break
                cur = other
            if cur not in internal_set and cur != ext:
                seen.add(ext)
                seen.add(cur)
                link(ext, cur)

    def _rewire_mapped(
        self,
        port_map: Dict[Port, Port],
        adj: Dict[Port, Port],
        link: Callable[[Optional[Port], Optional[Port]], None],
    ) -> None:
        """
        Replay all wires in `adj`, substituting any internal port `p` in `port_map`
        with `port_map[p]`. Handles self-wires (e.g. DUP ⋈ λx. x) cleanly!
        """
        handled = set()
        for a, b in adj.items():
            edge = (a, b) if a < b else (b, a)
            if edge in handled:
                continue
            handled.add(edge)
            link(port_map.get(a, a), port_map.get(b, b))

    def interact(self, u: int, v: int, stats: Optional[ReductionStats] = None) -> List[Tuple[int, int]]:
        """
        Execute one O(1) local interaction between active pair (u, v).
        Returns the list of newly created active pairs spawned by this rewrite.
        """
        pair = (u, v) if u < v else (v, u)
        self._active_set.discard(pair)
        if u not in self.nodes or v not in self.nodes:
            return []

        nu = self.nodes[u]
        nv = self.nodes[v]
        start_active = len(self.active_pairs)

        def collect_spawned() -> List[Tuple[int, int]]:
            new_pairs = self.active_pairs[start_active:]
            del self.active_pairs[start_active:]
            return new_pairs

        def link(p: Optional[Port], q: Optional[Port]) -> None:
            if p is None or q is None:
                return
            self.connect(p, q)

        if stats is not None:
            stats.interactions += 1

        # Canonical ordering helper: prioritize ERA, then REF, then NUM, then CON, DUP, OP1, OP2, SWI
        order = {"ERA": 0, "REF": 1, "NUM": 2, "CON": 3, "DUP": 4, "OP1": 5, "OP2": 6, "SWI": 7}
        if order[nu.kind] > order[nv.kind]:
            u, v = v, u
            nu, nv = nv, nu

        # 1. ERA ⋈ anything
        if nu.kind == "ERA":
            if stats is not None:
                stats.erasures += 1
            varity = nv.arity
            _, _, adj = self._remove_pair_nodes(u, v)
            pmap = {}
            for idx in range(1, varity + 1):
                e = self.era()
                pmap[(v, idx)] = (e, 0)
            self._rewire_mapped(pmap, adj, link)
            return collect_spawned()

        # 2. REF ⋈ anything (except ERA already handled above)
        if nu.kind == "REF":
            if nv.kind == "DUP":
                # Clone REF without expanding its body!
                if stats is not None:
                    stats.commutations += 1
                name = nu.val
                _, _, adj = self._remove_pair_nodes(u, v)
                r1 = self.ref(name)
                r2 = self.ref(name)
                self._rewire_mapped({(v, 1): (r1, 0), (v, 2): (r2, 0)}, adj, link)
                return collect_spawned()
            # Expand REF lazily against partner v (or if both are REF, expand u)
            if stats is not None:
                stats.ref_expansions += 1
            name = nu.val
            self.wires.pop((u, 0), None)
            self.wires.pop((v, 0), None)
            del self.nodes[u]
            body_root = self.defs[name](self)
            link(body_root, (v, 0))
            return collect_spawned()

        # 3. NUM ⋈ anything
        if nu.kind == "NUM":
            nval = nu.val
            if nv.kind == "DUP":
                if stats is not None:
                    stats.num_ops += 1
                _, _, adj = self._remove_pair_nodes(u, v)
                c1 = self.num(nval)
                c2 = self.num(nval)
                self._rewire_mapped({(v, 1): (c1, 0), (v, 2): (c2, 0)}, adj, link)
                return collect_spawned()
            if nv.kind == "OP1":
                if stats is not None:
                    stats.num_ops += 1
                op = nv.val
                _, _, adj = self._remove_pair_nodes(u, v)
                # v.1 = rhs, v.2 = result
                o2 = self.op2(op, nval)
                self._rewire_mapped({(v, 1): (o2, 0), (v, 2): (o2, 1)}, adj, link)
                return collect_spawned()
            if nv.kind == "OP2":
                if stats is not None:
                    stats.num_ops += 1
                op, lhs = nv.val
                _, _, adj = self._remove_pair_nodes(u, v)
                res = self.num(OPS[op](lhs, nval))
                self._rewire_mapped({(v, 1): (res, 0)}, adj, link)
                return collect_spawned()
            if nv.kind == "SWI":
                if stats is not None:
                    stats.num_ops += 1
                _, _, adj = self._remove_pair_nodes(u, v)
                # v.1 = packed CON(zero_branch, nonzero_branch), v.2 = result
                selector = self.con()
                e = self.era()
                if nval == 0:
                    link((selector, 2), (e, 0))
                    self._rewire_mapped({(v, 1): (selector, 0), (v, 2): (selector, 1)}, adj, link)
                else:
                    link((selector, 1), (e, 0))
                    self._rewire_mapped({(v, 1): (selector, 0), (v, 2): (selector, 2)}, adj, link)
                return collect_spawned()
            if nv.kind == "NUM":
                if stats is not None:
                    stats.annihilations += 1
                self._remove_pair_nodes(u, v)
                return collect_spawned()
            raise RuntimeError(f"Unsupported interaction NUM({nval}) ⋈ {nv.kind}")

        # 4. Binary Annihilation: CON ⋈ CON or DUP(L) ⋈ DUP(L)
        if nu.kind == nv.kind and nu.kind in ("CON", "DUP") and nu.val == nv.val:
            if stats is not None:
                stats.annihilations += 1
            _, _, adj = self._remove_pair_nodes(u, v)
            self._splice_ports([((u, 1), (v, 1)), ((u, 2), (v, 2))], adj, link)
            return collect_spawned()

        # 5. Binary Commutation: CON ⋈ DUP or DUP(L1) ⋈ DUP(L2) (L1 != L2)
        if nu.kind in ("CON", "DUP") and nv.kind in ("CON", "DUP"):
            if stats is not None:
                stats.commutations += 1
            ukind, uval = nu.kind, nu.val
            vkind, vval = nv.kind, nv.val
            _, _, adj = self._remove_pair_nodes(u, v)
            vA = self._add_node(vkind, vval, arity=2)
            vB = self._add_node(vkind, vval, arity=2)
            uA = self._add_node(ukind, uval, arity=2)
            uB = self._add_node(ukind, uval, arity=2)
            # Internal 4-wire butterfly
            link((vA, 1), (uA, 1))
            link((vA, 2), (uB, 1))
            link((vB, 1), (uA, 2))
            link((vB, 2), (uB, 2))
            # External connections (including self-wires like DUP ⋈ λx. x!)
            self._rewire_mapped(
                {(u, 1): (vA, 0), (u, 2): (vB, 0), (v, 1): (uA, 0), (v, 2): (uB, 0)},
                adj,
                link,
            )
            return collect_spawned()

        # 6. DUP ⋈ OP1 / OP2 / SWI (commute duplicator through suspended op/switch)
        if nu.kind == "DUP" and nv.kind in ("OP1", "OP2", "SWI"):
            if stats is not None:
                stats.commutations += 1
            dlabel = nu.val
            vkind, vval, varity = nv.kind, nv.val, nv.arity
            _, _, adj = self._remove_pair_nodes(u, v)
            vA = self._add_node(vkind, vval, arity=varity)
            vB = self._add_node(vkind, vval, arity=varity)
            pmap: Dict[Port, Port] = {(u, 1): (vA, 0), (u, 2): (vB, 0)}
            for idx in range(1, varity + 1):
                d = self.dup(dlabel)
                pmap[(v, idx)] = (d, 0)
                link((d, 1), (vA, idx))
                link((d, 2), (vB, idx))
            self._rewire_mapped(pmap, adj, link)
            return collect_spawned()

        raise RuntimeError(f"Unsupported active pair: {nu.kind}({nu.val}) ⋈ {nv.kind}({nv.val})")

    # --- Reduction Drivers ---
    def reduce(self, strategy: str = "parallel", seed: int = 0, max_steps: int = 200_000) -> ReductionStats:
        """
        Reduce net to normal form using one of:
          - 'fifo': breadth-first queue
          - 'lifo': depth-first stack
          - 'random': randomized active-pair order (seeded)
          - 'parallel': synchronous maximal-parallel waves (measures exact critical-path depth!)
        """
        stats = ReductionStats()
        rng = random.Random(seed)

        if strategy == "parallel":
            wave = list(self.active_pairs)
            self.active_pairs.clear()
            while wave:
                if stats.interactions > max_steps:
                    raise RuntimeError("Exceeded max_steps during reduction")
                stats.parallel_steps += 1
                stats.max_frontier = max(stats.max_frontier, len(wave))
                stats.frontier_trace.append(len(wave))
                next_wave: List[Tuple[int, int]] = []
                for u, v in wave:
                    next_wave.extend(self.interact(u, v, stats))
                wave = next_wave
            return stats

        if strategy == "fifo":
            q = deque(self.active_pairs)
            self.active_pairs.clear()
            while q:
                if stats.interactions > max_steps:
                    raise RuntimeError("Exceeded max_steps during reduction")
                stats.max_frontier = max(stats.max_frontier, len(q))
                u, v = q.popleft()
                for npair in self.interact(u, v, stats):
                    q.append(npair)
            return stats

        if strategy == "lifo":
            stack = list(self.active_pairs)
            self.active_pairs.clear()
            while stack:
                if stats.interactions > max_steps:
                    raise RuntimeError("Exceeded max_steps during reduction")
                stats.max_frontier = max(stats.max_frontier, len(stack))
                u, v = stack.pop()
                for npair in self.interact(u, v, stats):
                    stack.append(npair)
            return stats

        if strategy == "random":
            pool = list(self.active_pairs)
            self.active_pairs.clear()
            while pool:
                if stats.interactions > max_steps:
                    raise RuntimeError("Exceeded max_steps during reduction")
                stats.max_frontier = max(stats.max_frontier, len(pool))
                idx = rng.randrange(len(pool))
                pool[idx], pool[-1] = pool[-1], pool[idx]
                u, v = pool.pop()
                for npair in self.interact(u, v, stats):
                    pool.append(npair)
            return stats

        raise ValueError(f"Unknown strategy: {strategy}")

    # --- Readback & Canonical Serialization ---
    def read_num(self) -> int:
        partner = self.wires.get(self.root_port)
        if partner is None:
            raise RuntimeError("Root is unconnected")
        nid, pidx = partner
        node = self.nodes[nid]
        if node.kind != "NUM" or pidx != 0:
            raise RuntimeError(f"Root points to {node.kind}:{pidx}, expected NUM:0")
        return int(node.val)

    def canonical_signature(self) -> Tuple[Any, ...]:
        """
        Produce an alpha-invariant canonical tree/graph signature starting from ROOT.
        Used to prove Strong Confluence: structurally identical normal forms yield
        identical signatures regardless of node allocation IDs.
        """
        visited_var: Dict[Tuple[int, int], int] = {}
        next_var = [0]

        def walk(port: Optional[Port]) -> Any:
            if port is None:
                return ("FREE",)
            nid, pidx = port
            node = self.nodes[nid]
            if node.kind == "NUM":
                return ("NUM", node.val)
            if node.kind == "ERA":
                return ("ERA",)
            if node.kind == "REF":
                return ("REF", node.val)
            if pidx == 0:
                children = tuple(walk(self.wires.get((nid, i))) for i in range(1, node.arity + 1))
                return (node.kind, node.val, children)
            # Entering an auxiliary port means we hit a binder / variable wire
            if port not in visited_var:
                visited_var[port] = next_var[0]
                next_var[0] += 1
            return ("VAR", visited_var[port])

        return ("ROOT", walk(self.wires.get(self.root_port)))


# ---------------------------------------------------------------------------
# Pure Lambda Calculus -> Interaction Combinators Compiler (with DUP labels)
# ---------------------------------------------------------------------------

def compile_lambda_to_net(term: Any) -> InteractionNet:
    """
    Compile an untyped lambda-calculus AST into pure Lafont Interaction Combinators
    (CON, DUP, ERA).

    AST syntax:
      - ('var', name)
      - ('lam', param, body)
      - ('app', fn, arg)
    """
    net = InteractionNet()
    dup_counter = [0]

    def build(expr: Any, env: Dict[str, List[Port]]) -> Port:
        tag = expr[0]
        if tag == "var":
            name = expr[1]
            # Create a dummy wire slot by returning a fresh port? Instead, env collects
            # consumer ports that want to be connected to the binder.
            raise AssertionError("Handled via build_into")
        raise AssertionError(f"Unexpected tag {tag}")

    def build_into(expr: Any, target: Port, env: Dict[str, List[Port]]) -> None:
        tag = expr[0]
        if tag == "var":
            name = expr[1]
            env.setdefault(name, []).append(target)
            return

        if tag == "lam":
            _, param, body = expr
            lam = net.con()
            net.connect((lam, 0), target)
            inner_env: Dict[str, List[Port]] = {}
            build_into(body, (lam, 2), inner_env)
            uses = inner_env.pop(param, [])
            # Merge remaining free variables outward
            for k, ports in inner_env.items():
                env.setdefault(k, []).extend(ports)
            # Wire param binder (lam, 1) to 0, 1, or N uses via ERA / direct / DUP tree
            if len(uses) == 0:
                e = net.era()
                net.connect((lam, 1), (e, 0))
            elif len(uses) == 1:
                net.connect((lam, 1), uses[0])
            else:
                cur_port = (lam, 1)
                for u_port in uses[:-1]:
                    d = net.dup(dup_counter[0])
                    dup_counter[0] += 1
                    net.connect(cur_port, (d, 0))
                    net.connect((d, 1), u_port)
                    cur_port = (d, 2)
                net.connect(cur_port, uses[-1])
            return

        if tag == "app":
            _, fn, arg = expr
            app = net.con()
            net.connect((app, 2), target)
            build_into(fn, (app, 0), env)
            build_into(arg, (app, 1), env)
            return

        raise ValueError(f"Unknown lambda AST tag: {tag}")

    free_env: Dict[str, List[Port]] = {}
    build_into(term, net.root_port, free_env)
    if free_env:
        raise ValueError(f"Unbound free variables: {list(free_env.keys())}")
    return net


def church_num(n: int) -> Any:
    """Church numeral λf. λx. f^n(x)."""
    body: Any = ("var", "x")
    for _ in range(n):
        body = ("app", ("var", "f"), body)
    return ("lam", "f", ("lam", "x", body))


def read_church_num(net: InteractionNet) -> int:
    """Read back a normalized Church numeral from a pure Interaction Combinator net."""
    # Attach test harness: apply to (+1) and 0? Even cleaner: inspect the CON structure directly!
    # A Church numeral λf. λx. f(f(...(x))) has outer CON (lam f) -> aux2 is inner CON (lam x).
    # Follow from x-binder to body root counting applications of f!
    # Or simpler & 100% general: apply the net's root to (λn. n + 1) and 0!
    root_partner = net.wires.pop(net.root_port)
    net.wires.pop(root_partner)

    # Build successor function: λn. OP1('+', 1, n) -> CON(0: root, 1: n, 2: out)
    # Wait: in our net, OP1('+') expects lhs on port 0, rhs on port 1, out on port 2.
    # For a single-use successor inside Church application we need a replicable REF('inc')!
    def def_inc(g: InteractionNet) -> Port:
        lam = g.con()
        op = g.op1("+")
        one = g.num(1)
        g.connect((lam, 1), (op, 0))
        g.connect((one, 0), (op, 1))
        g.connect((op, 2), (lam, 2))
        return (lam, 0)

    net.defs["__inc"] = def_inc
    app1 = net.con()
    app2 = net.con()
    inc_ref = net.ref("__inc")
    zero = net.num(0)

    net.connect(root_partner, (app1, 0))
    net.connect((inc_ref, 0), (app1, 1))
    net.connect((app1, 2), (app2, 0))
    net.connect((zero, 0), (app2, 1))
    net.connect((app2, 2), net.root_port)

    net.reduce(strategy="parallel")
    return net.read_num()


# ---------------------------------------------------------------------------
# Frostbite-Inspired 2D Spatial Work-Stealing Tile Mesh Simulator
# ---------------------------------------------------------------------------

@dataclass
class MeshStats:
    rows: int
    cols: int
    cycles: int
    total_interactions: int
    total_steals: int
    active_tile_cycles: int
    idle_tile_cycles: int
    sleep_tile_cycles: int
    max_queue_depth: int

    @property
    def num_tiles(self) -> int:
        return self.rows * self.cols

    @property
    def utilization(self) -> float:
        denom = self.cycles * self.num_tiles
        return self.active_tile_cycles / denom if denom else 0.0

    @property
    def sleep_fraction(self) -> float:
        denom = self.cycles * self.num_tiles
        return self.sleep_tile_cycles / denom if denom else 0.0

    @property
    def speedup(self) -> float:
        return self.total_interactions / self.cycles if self.cycles else 0.0


def simulate_spatial_mesh(
    net: InteractionNet,
    rows: int = 2,
    cols: int = 2,
    steal_latency: int = 1,
    max_cycles: int = 200_000,
) -> MeshStats:
    """
    Simulate Frostbite's emergent 3-rule tile mesh executing an InteractionNet:
      1. Run own local work first (LIFO pop from local work queue).
      2. If local queue is empty, steal oldest work (FIFO steal) from the
         busiest 4-connected Manhattan neighbor with >1 queued item (or >=1).
      3. If no neighbor has spare work, go into low-power SLEEP state!

    Each active tile executes 1 interaction per cycle; newly spawned active
    pairs land on the executing tile's local queue. A stolen task incurs
    `steal_latency` cycles of NoC transit before executing.
    """
    n_tiles = rows * cols
    queues: List[deque[Tuple[int, int]]] = [deque() for _ in range(n_tiles)]
    # In-flight stolen tasks arriving at tile t at cycle c: (ready_cycle, pair)
    inflight: List[List[Tuple[int, Tuple[int, int]]]] = [[] for _ in range(n_tiles)]

    # Seed initial active pairs onto Tile 0 (just like Frostbite Fig. 7: first call populates tile 0!)
    for pair in net.active_pairs:
        queues[0].append(pair)
    net.active_pairs.clear()

    def neighbors(tid: int) -> List[int]:
        r, c = divmod(tid, cols)
        out = []
        if r > 0:
            out.append((r - 1) * cols + c)
        if r + 1 < rows:
            out.append((r + 1) * cols + c)
        if c > 0:
            out.append(r * cols + (c - 1))
        if c + 1 < cols:
            out.append(r * cols + (c + 1))
        return out

    nbrs = [neighbors(t) for t in range(n_tiles)]

    cycles = 0
    total_interactions = 0
    total_steals = 0
    active_tile_cycles = 0
    idle_tile_cycles = 0
    sleep_tile_cycles = 0
    max_queue_depth = max((len(q) for q in queues), default=0)
    rstats = ReductionStats()

    while True:
        # Deliver arrived stolen pairs
        for t in range(n_tiles):
            if inflight[t]:
                still = []
                for ready_c, pair in inflight[t]:
                    if ready_c <= cycles:
                        queues[t].append(pair)
                    else:
                        still.append((ready_c, pair))
                inflight[t] = still

        any_work = any(queues[t] or inflight[t] for t in range(n_tiles))
        if not any_work:
            break
        if cycles >= max_cycles:
            raise RuntimeError("Mesh simulation exceeded max_cycles")

        cycles += 1
        # Phase 1: Snapshot which tiles execute local work this cycle
        to_exec: List[Tuple[int, Tuple[int, int]]] = []
        idle_tiles: List[int] = []
        for t in range(n_tiles):
            if queues[t]:
                pair = queues[t].pop()  # LIFO local pop (keeps hot frame local)
                to_exec.append((t, pair))
            else:
                idle_tiles.append(t)

        # Phase 2: Idle tiles attempt neighbor work-stealing (or sleep if none!)
        for t in idle_tiles:
            if inflight[t]:
                idle_tile_cycles += 1
                continue
            best_n = -1
            best_len = 0
            for nb in nbrs[t]:
                qlen = len(queues[nb])
                if qlen > best_len:
                    best_len = qlen
                    best_n = nb
            if best_n != -1 and best_len >= 1:
                stolen = queues[best_n].popleft()  # FIFO steal oldest (coarsest subtree!)
                total_steals += 1
                idle_tile_cycles += 1
                if steal_latency <= 0:
                    queues[t].append(stolen)
                else:
                    inflight[t].append((cycles + steal_latency, stolen))
            else:
                sleep_tile_cycles += 1

        # Phase 3: Execute all active tiles simultaneously (safe by Strong Confluence!)
        for t, (u, v) in to_exec:
            active_tile_cycles += 1
            total_interactions += 1
            spawned = net.interact(u, v, rstats)
            for npair in spawned:
                queues[t].append(npair)

        for t in range(n_tiles):
            if len(queues[t]) > max_queue_depth:
                max_queue_depth = len(queues[t])

    return MeshStats(
        rows=rows,
        cols=cols,
        cycles=cycles,
        total_interactions=total_interactions,
        total_steals=total_steals,
        active_tile_cycles=active_tile_cycles,
        idle_tile_cycles=idle_tile_cycles,
        sleep_tile_cycles=sleep_tile_cycles,
        max_queue_depth=max_queue_depth,
    )
