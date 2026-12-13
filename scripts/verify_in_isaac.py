"""Live Sim 6 / Lab 3 sensor-mount smoke test. New robot runs are PENDING.

./isaaclab.sh -p /repo/scripts/verify_in_isaac.py --headless --robot cuboid --out /repo/runs/cuboid
Robots are held on a fixed-root fixture for sensor verification, not controlled
by a locomotion/flight policy. Asset downloads require access to NVIDIA assets.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

if __package__:
    from . import validate_install
else:
    import validate_install

# Paths checked against official v3.0.0-beta2 task configs. --body-path can adapt
# a locally modified USD. The actual prim must still resolve at runtime.
ROBOTS = {
    "go2": ("isaaclab_assets.robots.unitree:UNITREE_GO2_CFG", "base"),
    "h1": ("isaaclab_assets.robots.unitree:H1_CFG", "torso_link"),
    "crazyflie": ("isaaclab_assets.robots.quadcopter:CRAZYFLIE_CFG", "body"),
}


def scene_config(args):
    """Construct the fixture without creating a stage or opening any physics views."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import ImuCfg
    from isaaclab.utils.configclass import configclass

    from scentience_isaaclab.olfactory_sensor import OlfactorySensorCfg
    from scentience_olfaction.plume.filament import FilamentPlumeConfig

    if args.robot == "cuboid":
        robot_cfg = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.CuboidCfg(
                size=(0.2, 0.2, 0.2),
                rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True)],
                mass_props=[sim_utils.MassCfg(mass=1)],
                collision_props=[sim_utils.UsdPhysicsCollisionCfg()],
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0., 1.)),
        )
        body = ""
    else:
        target, body = ROBOTS[args.robot]
        module, name = target.split(":")
        robot_cfg = getattr(importlib.import_module(module), name).copy()
        robot_cfg.prim_path = "{ENV_REGEX_NS}/Robot"
        robot_cfg.init_state.pos = (0.3, 0., 1.)
        # This is deliberately a fixed fixture; no unimplemented action model.
        robot_cfg.spawn.articulation_props.fix_root_link = True
        if args.robot == "crazyflie":
            robot_cfg.init_state.joint_vel = {".*": 0.0}
    if args.body_path is not None:
        body = args.body_path.strip("/")
    mount_path = "{ENV_REGEX_NS}/Robot" + ("/" + body if body else "")
    # Nonzero 3-D translation/roll; identity rotation is xyzw in Lab 3.
    offset_pos = (0.04, 0.01, 0.06)
    offset_rot = (0.2588190451, 0., 0., 0.9659258263)

    @configclass
    class SmokeSceneCfg(InteractiveSceneCfg):
        # The kinematic cuboid needs no ground USD or robot asset download.
        if args.robot != "cuboid":
            ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
        robot = robot_cfg
        nose = OlfactorySensorCfg(
            prim_path=mount_path, update_period=0.05,
            offset=OlfactorySensorCfg.OffsetCfg(pos=offset_pos, rot=offset_rot),
            left_probe_pos=(0., 0.02, 0.), right_probe_pos=(0., -0.02, 0.),
            transport_backend=args.transport_backend, device_backend=args.device_backend,
            device_profile=args.device_profile, species=(args.species,),
            plume=FilamentPlumeConfig(species=args.species, max_filaments=2048,
                                      source_pos=(0., 0., 1.), max_age_s=10.),
            expose_ground_truth=True, randomize_per_episode=False, seed=0,
        )
        imu = ImuCfg(prim_path=mount_path, update_period=0.,
                     offset=ImuCfg.OffsetCfg(pos=offset_pos, rot=offset_rot))

    return SmokeSceneCfg(num_envs=args.num_envs, env_spacing=20.), body


def summarize(result, channel_names):
    """Keep simulated exposure separate from raw device readings (including noise)."""
    import numpy as np

    valid = result["valid"]
    if not valid.any(axis=0).all():
        raise ValueError("missing valid observations in one or more environments")
    left = result["ground_truth"][valid]
    right = result["ground_truth_right"][valid]
    channels = result["channels"][valid]
    if not all(np.isfinite(a).all() for a in (left, right, channels)):
        raise ValueError("nonfinite concentration or channel")
    peak = max(float(left.max()), float(right.max()))
    return {
        "exposure": "binding-only" if peak <= 0 else "positive concentration",
        "max_ground_truth_ppm": peak,
        "max_left_ppm": float(left.max()),
        "max_right_ppm": float(right.max()),
        "channel_ranges": {name: [float(col.min()), float(col.max())]
                           for name, col in zip(channel_names, channels.T, strict=True)},
    }


def observations(data, imu):
    return dict(channels=data.channels, ground_truth=data.concentration_gt,
                ground_truth_right=data.concentration_right_gt, pos_w=data.pos_w,
                probe_pos_w=data.probe_pos_w, quat_w=data.quat_w, capture_time=data.timestamp,
                sample_dt=data.sample_dt, valid=data.valid, imu_force=imu.specific_force,
                imu_gyro=imu.angular_velocity, imu_time=imu.timestamp, imu_valid=imu.valid)


def run(args, sim_cfg):
    import numpy as np
    import torch
    import warp as wp
    from isaaclab.sim import SimulationContext
    from isaaclab.scene import InteractiveScene
    from scentience_isaaclab._torch import as_torch
    from scentience_isaaclab.imu import read_imu

    if validate_install.run_checks():
        raise RuntimeError("target version/binding checks failed")
    sim = SimulationContext(sim_cfg)
    cfg, body = scene_config(args)
    scene = InteractiveScene(cfg)
    nose = scene["nose"]
    nose.set_env_origins(scene.env_origins)
    sim.reset()
    if nose.num_instances != args.num_envs:
        raise AssertionError("wrong rigid-body view count")
    dt = sim.get_physics_dt()
    records = {"t": []}
    subset_checks = 0
    for step in range(args.steps):
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)
        data, imu = nose.data, read_imu(scene["imu"])
        values = observations(data, imu)
        for key, value in values.items():
            if not bool(torch.isfinite(value).all()):
                raise AssertionError(f"nonfinite {key} at physics step {step}")
        ready = as_torch(nose._timestamp) + 1e-6 >= nose.cfg.update_period
        if (not bool(data.valid[ready].all()) or not bool(imu.valid.all())
                or not bool((data.sample_dt[data.valid] > 0).all())
                or not bool((data.timestamp[data.valid] > 0).all())):
            raise AssertionError("sensors did not produce valid post-step captures")
        if not torch.allclose((data.probe_pos_w[:, 0] - data.probe_pos_w[:, 1]).norm(dim=-1),
                              torch.full((args.num_envs,), .04, device=args.device), atol=1e-4):
            raise AssertionError("stereo baseline was not preserved by mount transforms")
        held = data.channels.clone()
        if not torch.equal(nose.data.channels, held):
            raise AssertionError("repeated lazy read mutated device state")
        records["t"].append((step + 1) * dt)
        for key, value in values.items():
            records.setdefault(key, []).append(value.detach().cpu().numpy().copy())
        if step in (args.steps // 3, 2 * args.steps // 3):
            # Snapshot before reset. Sensor buffers may be updated in place.
            untouched = {key: value[1:].clone() for key, value in values.items()}
            reset_ids = torch.tensor([0], device=args.device)
            if subset_checks == 0:
                scene.reset(env_ids=reset_ids)
            else:
                mask = torch.zeros(args.num_envs, dtype=torch.bool, device=args.device)
                mask[0] = True
                env_mask = wp.from_torch(mask, dtype=wp.bool)
                nose.reset(env_mask=env_mask)
                scene["imu"].reset(env_mask=env_mask)
            reset_data, reset_imu = nose.data, read_imu(scene["imu"])
            if (reset_data.valid[0] or reset_data.timestamp[0] != 0
                    or reset_imu.valid[0] or reset_imu.timestamp[0] != 0
                    or as_torch(nose._timestamp)[0] != 0):
                raise AssertionError("selected sensor clocks/validity did not reset")
            for key, value in observations(reset_data, reset_imu).items():
                if not torch.equal(untouched[key], value[1:]):
                    raise AssertionError(f"reset changed {key} outside environment 0")
            subset_checks += 1
    if subset_checks != 2 or not bool(nose.data.valid.all()):
        raise AssertionError("incomplete subset resets or missing capture after reset")
    result = {key: np.asarray(value) for key, value in records.items()}
    # No-positive-plume can be legitimate at a remote mount; report it explicitly.
    metadata = {"robot": args.robot, "body_path": body, "fixed_root_fixture": True,
                "steps": args.steps, "num_envs": args.num_envs,
                "device": args.device, "transport_backend": args.transport_backend,
                "device_backend": args.device_backend, "species": list(data.species_names),
                "channel_names": list(data.channel_names), "quaternion_order": "xyzw",
                "subset_reset_checks": subset_checks,
                "versions": validate_install.versions(), "physics": "isaacsim_physx",
                "device_profile": args.device_profile,
                **summarize(result, data.channel_names)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out) + ".npz", **result)
    Path(str(out) + ".json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print("[PASS] live sensor mounting, finite captures, lazy reads, index and Warp-mask resets")
    print(json.dumps(metadata, indent=2))
    if metadata["max_ground_truth_ppm"] <= 0:
        print("[NOTE] no gas reached this mount; this run proves binding, not chemical response")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("cuboid", *ROBOTS), default="cuboid")
    parser.add_argument("--body-path", help="override rigid body/child frame relative to Robot")
    parser.add_argument("--num-envs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--transport-backend", choices=("numpy", "warp"), default="warp")
    parser.add_argument("--device-backend", choices=("numpy", "torch"), default="torch")
    parser.add_argument("--device-profile", default="scentience_v1")
    parser.add_argument("--species", default="ethanol")
    parser.add_argument("--out", default="runs/isaac_smoke")
    args = validate_install.parse_launch_args(parser, argv)
    if args.num_envs < 2 or args.steps < 36:
        parser.error("select at least two environments and 36 physics steps for subset reset/recovery")
    return args


def main():
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    args = parse_args()
    sim_cfg = SimulationCfg(dt=1 / 120, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        return run(args, sim_cfg)


if __name__ == "__main__":
    raise SystemExit(main())
