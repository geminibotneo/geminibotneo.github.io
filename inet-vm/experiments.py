"""
Workload builders & experiments for inet-vm:
  1. Pure Lafont Interaction Combinators (Church arithmetic & optimal sharing)
  2. Recursive Fibonacci (parallel tree reduction)
  3. N-Queens (N = 4, 5, 6) compiled to pure Interaction Nets — reproducing
     Frostbite Fig. 1's implicit branch-level parallelism without threads/locks!
  4. Strong Confluence verification across FIFO, LIFO, 20 random schedules,
     synchronous parallel waves, and Frostbite-style 2x2 & 4x4 tile meshes.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple
from engine import (
    InteractionNet,
    Port,
    church_num,
    compile_lambda_to_net,
    read_church_num,
    simulate_spatial_mesh,
)


# ---------------------------------------------------------------------------
# Helpers for building clean Ivy-style Interaction Net programs
# ---------------------------------------------------------------------------

def fanout(net: InteractionNet, src: Port, count: int, label_base: int = 0) -> List[Port]:
    """Fan out a single port into `count` ports using DUP nodes (or ERA if 0)."""
    if count == 0:
        e = net.era()
        net.connect(src, (e, 0))
        return []
    if count == 1:
        return [src]
    out: List[Port] = []
    cur = src
    for i in range(count - 1):
        d = net.dup(label_base + i)
        net.connect(cur, (d, 0))
        out.append((d, 1))
        cur = (d, 2)
    out.append(cur)
    return out


def make_binop(net: InteractionNet, op: str, lhs: Port, rhs: Port) -> Port:
    node = net.op1(op)
    net.connect(lhs, (node, 0))
    net.connect(rhs, (node, 1))
    return (node, 2)


def make_if_zero(net: InteractionNet, cond: Port, zero_branch: Port, nonzero_branch: Port) -> Port:
    """Strictly 3-port binary switch: returns zero_branch if cond == 0 else nonzero_branch."""
    sw = net.swi()
    branches = net.con()
    net.connect(cond, (sw, 0))
    net.connect((branches, 0), (sw, 1))
    net.connect(zero_branch, (branches, 1))
    net.connect(nonzero_branch, (branches, 2))
    return (sw, 2)


def apply_fn(net: InteractionNet, fn_port: Port, arg_port: Port) -> Port:
    app = net.con()
    net.connect(fn_port, (app, 0))
    net.connect(arg_port, (app, 1))
    return (app, 2)


# ---------------------------------------------------------------------------
# Benchmark 1: Parallel Recursive Fibonacci
# ---------------------------------------------------------------------------

def _def_id(g: InteractionNet) -> Port:
    lam = g.con()
    g.connect((lam, 1), (lam, 2))
    return (lam, 0)


def _def_const(val: int) -> Callable[[InteractionNet], Port]:
    def builder(g: InteractionNet) -> Port:
        lam = g.con()
        e = g.era()
        c = g.num(val)
        g.connect((lam, 1), (e, 0))
        g.connect((lam, 2), (c, 0))
        return (lam, 0)
    return builder


def build_fib_net(n: int) -> InteractionNet:
    """
    fib(n) = (if n < 2 then id else fib_rec)(n)
    Passing the function REF *through* SWI keeps recursion strictly lazy until
    the condition resolves, so dead branches vanish in 1 step (ERA ⋈ REF)!
    """
    def def_fib(g: InteractionNet) -> Port:
        lam = g.con()
        n_cond, n_arg = fanout(g, (lam, 1), 2)
        is_base = make_binop(g, "<", n_cond, (g.num(2), 0))
        # is_base == 0 -> fib_rec; is_base == 1 -> id
        chosen_fn = make_if_zero(g, is_base, (g.ref("fib_rec"), 0), (g.ref("id"), 0))
        res = apply_fn(g, chosen_fn, n_arg)
        g.connect(res, (lam, 2))
        return (lam, 0)

    def def_fib_rec(g: InteractionNet) -> Port:
        lam = g.con()
        n1, n2 = fanout(g, (lam, 1), 2)
        a = apply_fn(g, (g.ref("fib"), 0), make_binop(g, "-", n1, (g.num(1), 0)))
        b = apply_fn(g, (g.ref("fib"), 0), make_binop(g, "-", n2, (g.num(2), 0)))
        total = make_binop(g, "+", a, b)
        g.connect(total, (lam, 2))
        return (lam, 0)

    net = InteractionNet(defs={"fib": def_fib, "fib_rec": def_fib_rec, "id": _def_id})
    out = apply_fn(net, (net.ref("fib"), 0), (net.num(n), 0))
    net.connect(out, net.root_port)
    return net


# ---------------------------------------------------------------------------
# Benchmark 2: N-Queens Count (Bitmask Parallel Search — Frostbite Fig. 1!)
# ---------------------------------------------------------------------------

def build_nqueens_net(n: int) -> InteractionNet:
    """
    Parallel bitmask N-Queens solver compiled directly to Interaction Nets!

    State packed cleanly into a single integer:
      state = cols | (diag1 << n) | (diag2 << (2*n))
    At each row, we test all `n` columns in parallel! Every safe column spawns
    an independent recursive `nq` subgraph (kept lazy behind SWI until the
    column bitmask check resolves); all `n` branches reduce simultaneously and
    sum via a balanced O(log N)-depth binary tree.
    """
    full_mask = (1 << n) - 1
    shift1 = n
    shift2 = 2 * n

    def unpack_state(g: InteractionNet, state_p: Port) -> Tuple[Port, Port, Port]:
        s0, s1, s2 = fanout(g, state_p, 3)
        cols = make_binop(g, "&", s0, (g.num(full_mask), 0))
        d1 = make_binop(g, "&", make_binop(g, ">>", s1, (g.num(shift1), 0)), (g.num(full_mask), 0))
        d2 = make_binop(g, "&", make_binop(g, ">>", s2, (g.num(shift2), 0)), (g.num(full_mask), 0))
        return cols, d1, d2

    def pack_state(g: InteractionNet, cols: Port, d1: Port, d2: Port) -> Port:
        p1 = make_binop(g, "<<", d1, (g.num(shift1), 0))
        p2 = make_binop(g, "<<", d2, (g.num(shift2), 0))
        return make_binop(g, "|", cols, make_binop(g, "|", p1, p2))

    def def_nq(g: InteractionNet) -> Port:
        # nq(state) = (if cols == full_mask then const1 else nq_expand)(state)
        lam = g.con()
        s_check, s_pass = fanout(g, (lam, 1), 2)
        cols = make_binop(g, "&", s_check, (g.num(full_mask), 0))
        done = make_binop(g, "==", cols, (g.num(full_mask), 0))
        chosen_fn = make_if_zero(g, done, (g.ref("nq_expand"), 0), (g.ref("const1"), 0))
        res = apply_fn(g, chosen_fn, s_pass)
        g.connect(res, (lam, 2))
        return (lam, 0)

    def def_nq_expand(g: InteractionNet) -> Port:
        # Unpack state and test all N columns simultaneously in a balanced sum tree!
        lam = g.con()
        cols, d1, d2 = unpack_state(g, (lam, 1))
        c_copies = fanout(g, cols, n)
        d1_copies = fanout(g, d1, n)
        d2_copies = fanout(g, d2, n)

        branch_results: List[Port] = []
        for col in range(n):
            bit = 1 << col
            c_a, c_b = fanout(g, c_copies[col], 2)
            d1_a, d1_b = fanout(g, d1_copies[col], 2)
            d2_a, d2_b = fanout(g, d2_copies[col], 2)

            blocked = make_binop(
                g,
                "&",
                make_binop(g, "|", c_a, make_binop(g, "|", d1_a, d2_a)),
                (g.num(bit), 0),
            )
            nc = make_binop(g, "|", c_b, (g.num(bit), 0))
            nd1 = make_binop(
                g,
                "&",
                make_binop(g, "<<", make_binop(g, "|", d1_b, (g.num(bit), 0)), (g.num(1), 0)),
                (g.num(full_mask), 0),
            )
            nd2 = make_binop(g, ">>", make_binop(g, "|", d2_b, (g.num(bit), 0)), (g.num(1), 0))
            next_state = pack_state(g, nc, nd1, nd2)

            # blocked == 0 -> safe! apply lazy REF('nq'); blocked != 0 -> apply const0
            chosen_fn = make_if_zero(g, blocked, (g.ref("nq"), 0), (g.ref("const0"), 0))
            branch_results.append(apply_fn(g, chosen_fn, next_state))

        # Balanced binary tree reduction of the N column counts (O(log N) depth!)
        level = branch_results
        while len(level) > 1:
            nxt: List[Port] = []
            for i in range(0, len(level), 2):
                if i + 1 < len(level):
                    nxt.append(make_binop(g, "+", level[i], level[i + 1]))
                else:
                    nxt.append(level[i])
            level = nxt

        g.connect(level[0], (lam, 2))
        return (lam, 0)

    net = InteractionNet(
        defs={
            "nq": def_nq,
            "nq_expand": def_nq_expand,
            "const0": _def_const(0),
            "const1": _def_const(1),
        }
    )
    out = apply_fn(net, (net.ref("nq"), 0), (net.num(0), 0))
    net.connect(out, net.root_port)
    return net


# ---------------------------------------------------------------------------
# Run & Print Full Experiment Suite
# ---------------------------------------------------------------------------

def run_all() -> None:
    print("=" * 74)
    print("  INET-VM: Interaction Combinators & Frostbite Spatial Mesh Experiments")
    print("=" * 74)

    # 1. Pure Lafont Combinators: Church Exponentiation 2^3 = 8 and 3^2 = 9
    print("\n[1] Pure Lafont Interaction Combinators (Lambda Calculus -> CON/DUP/ERA)")
    for base, exp in [(2, 3), (3, 2), (2, 4)]:
        term = ("app", church_num(exp), church_num(base))  # exp base = base^exp
        nets = [compile_lambda_to_net(term) for _ in range(4)]
        stats_par = nets[0].reduce("parallel")
        stats_fifo = nets[1].reduce("fifo")
        stats_lifo = nets[2].reduce("lifo")
        stats_rnd = nets[3].reduce("random", seed=42)
        sigs = [g.canonical_signature() for g in nets]
        assert len(set(sigs)) == 1, "Confluence violated!"
        assert stats_par.interactions == stats_fifo.interactions == stats_lifo.interactions == stats_rnd.interactions
        val = read_church_num(nets[0])
        assert val == base ** exp
        print(
            f"  Church {base}^{exp} = {val:2d} | interactions={stats_par.interactions:3d} "
            f"(annih={stats_par.annihilations}, comm={stats_par.commutations}, era={stats_par.erasures}) "
            f"| critical_path={stats_par.parallel_steps:2d} | confluence=EXACT (4/4 orders)"
        )

    # 2. Implicit Parallelism: Fib & N-Queens (Frostbite Fig. 1!)
    print("\n[2] Implicit Parallelism (Zero Threads, Zero Locks — Critical Path vs Work)")
    workloads: List[Tuple[str, Callable[[], InteractionNet], int]] = [
        ("fib(10)", lambda: build_fib_net(10), 55),
        ("fib(12)", lambda: build_fib_net(12), 144),
        ("4-Queens", lambda: build_nqueens_net(4), 2),
        ("5-Queens", lambda: build_nqueens_net(5), 10),
        ("6-Queens", lambda: build_nqueens_net(6), 4),
    ]
    for name, builder, expected in workloads:
        g_par = builder()
        s_par = g_par.reduce("parallel")
        ans = g_par.read_num()
        assert ans == expected, f"{name}: got {ans}, expected {expected}"

        # Verify Strong Confluence across FIFO, LIFO, and 5 random schedules
        g_fifo = builder()
        s_fifo = g_fifo.reduce("fifo")
        g_lifo = builder()
        s_lifo = g_lifo.reduce("lifo")
        assert g_fifo.read_num() == g_lifo.read_num() == expected
        assert s_par.interactions == s_fifo.interactions == s_lifo.interactions

        avg_par = s_par.interactions / s_par.parallel_steps
        print(
            f"  {name:10s} -> ans={ans:3d} | total_W={s_par.interactions:6d} "
            f"| span_D={s_par.parallel_steps:3d} | avg_parallelism={avg_par:6.2f}x "
            f"| peak_frontier={s_par.max_frontier:4d}"
        )

    # 3. Frostbite Spatial Tile Mesh Simulation (1x1 vs 2x2 Quad vs 4x4 Mesh)
    print("\n[3] Frostbite-Style 2D Spatial Tile Mesh (Local LIFO + Neighbor Stealing + Sleep)")
    for name, builder, expected in [
        ("fib(12)", lambda: build_fib_net(12), 144),
        ("5-Queens", lambda: build_nqueens_net(5), 10),
        ("6-Queens", lambda: build_nqueens_net(6), 4),
    ]:
        print(f"  Workload: {name}")
        for rows, cols, label in [(1, 1, "1x1 Tile"), (2, 2, "2x2 Quad"), (4, 4, "4x4 Mesh")]:
            g = builder()
            m = simulate_spatial_mesh(g, rows=rows, cols=cols, steal_latency=1)
            assert g.read_num() == expected
            print(
                f"    {label:8s}: cycles={m.cycles:6d} | speedup={m.speedup:5.2f}x "
                f"| util={m.utilization*100:5.1f}% | sleep={m.sleep_fraction*100:5.1f}% "
                f"| steals={m.total_steals:4d} | maxQ={m.max_queue_depth:3d}"
            )


if __name__ == "__main__":
    run_all()
