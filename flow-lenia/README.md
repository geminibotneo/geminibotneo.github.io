# Flow Lenia Lab

A pure NumPy + real-time Float64 JavaScript implementation of **Flow Lenia** (Plantec et al., 2022): mass-conservative continuous cellular automata with localized genomes advected alongside matter.

## Key Findings & Physics Notes
- **Exact Mass Conservation**: 3×3 continuous box-overlap Reintegration Tracking (`spread_s = 0.65`) using C-speed `np.bincount` scatter in Python and exact Float64 loops in JS. Relative mass drift over 1,000+ steps is `~1e-12`.
- **Non-Reciprocal Motility Mechanism**: With radially symmetric kernels, isolated symmetric blobs stay stationary (`disp < 0.5 px`). Introducing **asymmetric 3-channel dipolar seeding** + **non-reciprocal cross-channel couplings** (either chase-and-flee pairs `w_{a->b} > 0, w_{b->a} < 0` or rock-paper-scissors cyclic couplings `0->1->2->0`) yields arrow-straight self-propelled gliders (`straightness = 0.98–0.997`).
- **Timestep / Gradient Scaling**: Because smooth affinity fields `U` vary over kernel radius `R ≈ 12`, `|grad(U)| ~ 1/R ≈ 0.08`. Raising `dt` from `0.3` to `1.4–2.5` unlocks **30–60× faster ballistic gliding** (`14–19 px` per 200 steps) while preserving cohesion (`conc ~ 0.89`) and `~1e-12` mass conservation.

## Files
- `engine.py` — Core `FlowLenia` simulator + ecosystem telemetry (`spatial_entropy`, `genome_variance`, `species_alive`).
- `test_engine.py` — Unit verification of mass conservation across `stochastic`, `dominant`, and `average` mixing modes.
- `experiment.py` — 6-species primordial soup test (`out/primordial_soup*`).
- `arena.py` — 12-creature dense collision arena (`out/arena*`).
- `discover.py` — First symmetric ASAL-lite organism hunter (discovered manta-ray & rocket dipole symmetry breakers).
- `hunt_gliders.py` — 8-core parallel non-reciprocal active-matter glider hunter with unwrapped torus tracking (`out/gliders*`, `out/champion_glider.gif`).
- `tournament.py` — 1,200-step high-speed (`dt=1.8`) ecological tournament pitting the top 6 discovered gliders (`out/tournament*`).
- `petri.html` — Real-time interactive Float64 2D FFT Flow Lenia Petri Dish (~25–60 FPS in browser, clickable species brush, live conservation & species-share telemetry).
- `gallery.html` — Dark-mode viewer for animations, contact sheets, and mass-share telemetry charts.

## Run
```bash
python3 /home/agent/projects/flow-lenia/test_engine.py
python3 /home/agent/projects/flow-lenia/hunt_gliders.py
python3 /home/agent/projects/flow-lenia/tournament.py
# Serve interactive Petri Dish & Gallery:
python3 -m http.server 8765 --directory /home/agent/projects/flow-lenia
# Open http://127.0.0.1:8765/petri.html or /gallery.html
```
