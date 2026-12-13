"""Optional checks against official Lab 3 source. No Kit, physics views or doubles."""

import argparse

import pytest

from scripts import validate_install, verify_in_isaac

pytest.importorskip("isaaclab", reason="requires the Lab 3 source checkout on PYTHONPATH")


def test_cuboid_configuration_and_kit_selection():
    from isaaclab.app import validate_launch
    from isaaclab.cloner.cloner_cfg import expand_env_regex_ns
    from isaaclab.sim import SimulationCfg
    from isaaclab.sim.utils.queries import path_expr_to_glob
    from isaaclab_physx.physics import PhysxCfg

    assert validate_install.lab_version().startswith("3.")
    validate_install.check_binding()
    install = validate_install.parse_launch_args(argparse.ArgumentParser(), ["--headless"])
    smoke = verify_in_isaac.parse_args(["--headless", "--robot", "cuboid", "--out", "/repo/runs/cuboid"])
    for args, cfg in ((install, PhysxCfg()), (smoke, SimulationCfg(physics=PhysxCfg()))):
        scan, kit_sources = validate_launch(cfg, args)
        assert args.visualizer == [] and kit_sources and scan.has_kit_physics
    scene, _ = verify_in_isaac.scene_config(smoke)
    scene.validate()
    assert scene.robot.prim_path == scene.nose.prim_path == scene.imu.prim_path
    assert path_expr_to_glob(expand_env_regex_ns(scene.nose.prim_path)) == "/World/envs/env_*/Robot"


def test_fixed_probe_exposure_vs_same_seed_zero_input():
    """One second of CPU transport at the cuboid's nominal pose, independent of PhysX."""
    import torch
    from scentience_isaaclab._torch import quat_apply
    from scentience_isaaclab.backends import build_backends

    scene, _ = verify_in_isaac.scene_config(verify_in_isaac.parse_args(["--headless"]))
    cfg = scene.nose
    center = torch.tensor(scene.robot.init_state.pos) + torch.tensor(cfg.offset.pos)
    offsets = torch.tensor([cfg.left_probe_pos, cfg.right_probe_pos])
    probes = center + quat_apply(torch.tensor(cfg.offset.rot), offsets)
    ids = torch.arange(scene.num_envs)
    plume, device, _ = build_backends(cfg, scene.num_envs, "cpu")
    _, blank, _ = build_backends(cfg, scene.num_envs, "cpu")
    red = [device.channel_names.index(f"chem_{side}_red") for side in ("left", "right")]
    concentrations, changes = [], []
    for _ in range(20):
        for _ in range(6):
            plume.step(1 / 120)
        conc, _ = plume.sample(probes.expand(scene.num_envs, -1, -1), ids)
        output = device.step(conc[:, 0], cfg.update_period, conc[:, 1], ids)
        zero = torch.zeros_like(conc[:, 0])
        control = blank.step(zero, cfg.update_period, zero, ids)
        assert torch.isfinite(output).all() and torch.isfinite(control).all()
        concentrations.append(conc[..., 0])
        changes.append((output - control)[:, red].abs())
    ppm, delta = torch.stack(concentrations), torch.stack(changes)
    assert torch.isfinite(ppm).all() and (ppm.amax(0) > 0).all()
    assert (delta.amax(0) > 0).all()
    plume.reset(ids[:1])
    after, _ = plume.sample(probes.expand(scene.num_envs, -1, -1), ids)
    assert not after[0].any() and torch.equal(after[1:], conc[1:])
    print("CPU only, L/R peak ppm:", ppm.amax((0, 1)).tolist())
    print("CPU only, L/R peak absolute RED ratio change vs zero input:", delta.amax((0, 1)).tolist())
