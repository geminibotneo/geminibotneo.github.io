"""Quick verification tests for FlowLenia mass conservation and periodic boundaries."""

import numpy as np
from engine import FlowLenia, FlowLeniaConfig


def test_mass_conservation_all_modes():
    for mode in ("stochastic", "dominant", "average"):
        cfg = FlowLeniaConfig(
            height=64,
            width=64,
            channels=3,
            base_radius=9,
            dt=0.3,
            mixing_mode=mode,
            seed=123,
        )
        sim = FlowLenia(cfg)
        g1 = np.ones(sim.M, dtype=np.float64) * 0.8
        g2 = np.linspace(-0.5, 1.2, sim.M)
        # Place near boundary to exercise periodic wrap-around
        sim.seed_species_blob(4, 4, radius=10, genome=g1, species_idx=0, density=1.2)
        sim.seed_species_blob(60, 60, radius=10, genome=g2, species_idx=1, density=1.2)

        m0 = float(sim.A.sum())
        assert m0 > 0
        for _ in range(40):
            sim.step()
        m1 = float(sim.A.sum())
        rel_err = abs(m1 - m0) / m0
        assert rel_err < 1e-11, f"mode={mode} mass drift too high: {rel_err}"
        assert np.all(sim.A >= 0.0), f"mode={mode} produced negative mass"
        print(f"PASS mode={mode:10s} mass0={m0:.4f} mass1={m1:.4f} rel_err={rel_err:.2e}")


def test_spatial_biomes_and_patch_mutation():
    cfg = FlowLeniaConfig(
        height=64,
        width=64,
        channels=3,
        base_radius=9,
        dt=1.2,
        mixing_mode="stochastic",
        patch_mutation_prob=0.5,
        patch_mutation_radius=4,
        patch_mutation_scale=0.2,
        seed=99,
    )
    sim = FlowLenia(cfg)
    xs = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    wave = 0.5 * (1.0 + np.cos(xs))[None, :]
    sim.theta_a_field = np.broadcast_to(0.8 + 1.8 * wave, (64, 64)).copy()
    sim.dt_field = np.broadcast_to(0.6 + 0.6 * wave, (64, 64)).copy()
    env = np.zeros((64, 64, 3), dtype=np.float64)
    env[:, :, 0] = 0.25 * np.cos(xs)[None, :]
    env[:, :, 2] = -0.25 * np.cos(xs)[None, :]
    sim.env_affinity = env

    g = np.ones(sim.M, dtype=np.float64) * 0.6
    sim.seed_species_blob(32, 16, radius=10, genome=g, species_idx=0, density=1.1)
    sim.seed_species_blob(32, 48, radius=10, genome=g, species_idx=0, density=1.1)
    m0 = float(sim.A.sum())
    for _ in range(50):
        sim.step()
    m1 = float(sim.A.sum())
    rel_err = abs(m1 - m0) / m0
    assert rel_err < 1e-11, f"biome mass drift too high: {rel_err}"
    assert np.all(sim.A >= 0.0), "biome produced negative mass"
    assert sim.metrics()["genome_variance"] > 1e-5, "patch mutation did not generate diversity"
    print(f"PASS biomes+mut mass0={m0:.4f} mass1={m1:.4f} rel_err={rel_err:.2e} gvar={sim.metrics()['genome_variance']:.4f}")


if __name__ == "__main__":
    test_mass_conservation_all_modes()
    test_spatial_biomes_and_patch_mutation()
