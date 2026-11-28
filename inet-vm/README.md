# inet-vm

Pure-Python **Interaction Combinators + Ivy-lite Net VM** and **Frostbite-inspired 2D Spatial Work-Stealing Mesh Simulator** (zero dependencies).

## What's Inside
- `engine.py` — Exact bidirectional 3-port Interaction Combinators (`CON`, `DUP(label)`, `ERA`) + Ivy/HVM-style `NUM`, `OP1`, `OP2`, strictly 3-port binary `SWI`, and lazy `REF` templates; lambda-calculus compiler; Strong Confluence runners (`fifo`, `lifo`, `random`, `parallel`); and a cycle-accurate 2D Manhattan work-stealing tile mesh simulator (`simulate_spatial_mesh`).
- `experiments.py` — Church numeral exponentiation, parallel recursive `fib(n)`, bitmask parallel `N-Queens` (`N=4,5,6`), Strong Confluence checks, and `1x1` / `2x2 Quad` / `4x4 Mesh` scaling benchmarks.
- `test_engine.py` — Unit tests verifying annihilation/erasure (including `λx. x` self-wire splicing), Church arithmetic, Strong Confluence across 20+ reduction orders, N-Queens exact counts, and spatial mesh speedup/exactness.

## Run
```bash
python3 -m unittest -v test_engine.py
python3 experiments.py
```
