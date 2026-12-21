"""Live dependency and class-binding checks for Isaac Sim 6 / Isaac Lab 3.

Run with Isaac Lab's Python: isaaclab -p /repo/scripts/validate_install.py --headless
This launches the real application. It does not create a scene; follow with
verify_in_isaac.py to exercise views, sensors, real robot assets and resets.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import inspect


def parse_launch_args(parser, argv=None):
    from isaaclab.app import add_launcher_args

    add_launcher_args(parser)
    # Lab 3.0 GA uses --viz none. Keep the documented Scentience command line.
    parser.add_argument("--headless", action="store_true", help="Disable visualizers (--viz none)")
    args = parser.parse_args(argv)
    if args.headless:
        if args.visualizer not in (None, [], ["none"]):  # "--viz none": [] in Lab 3.0, ["none"] in 3.1
            parser.error("--headless conflicts with a requested visualizer")
        args.visualizer = []
    return args


def physx_physics():
    """Lab's Kit PhysX physics module: isaaclab_isaacsim in Lab 3.1, isaaclab_physx in Lab 3.0."""
    try:
        return importlib.import_module("isaaclab_isaacsim.physics")
    except ModuleNotFoundError:
        return importlib.import_module("isaaclab_physx.physics")


def lab_version():
    from isaaclab.paths import ISAACLAB_ROOT

    # The v3.0.0 checkout installs the independently versioned isaaclab 28.0.0.
    release = ISAACLAB_ROOT / "VERSION"
    if release.is_file():
        return release.read_text().strip()
    return importlib.metadata.version("isaaclab")


def versions():
    import isaacsim

    try:
        sim = importlib.metadata.version("isaacsim")
    except importlib.metadata.PackageNotFoundError:
        sim = getattr(isaacsim, "__version__", "unknown")
    lab = lab_version()
    if not sim.startswith("6.") or not lab.startswith("3."):
        raise ValueError(f"expected Sim 6.x / Lab 3.x, detected Sim {sim} / Lab {lab}")
    return {"isaacsim": sim, "isaaclab": lab,
            "isaaclab_package": importlib.metadata.version("isaaclab"),
            "scentience-olfaction": importlib.metadata.version("scentience-olfaction")}


def check_binding():
    from isaaclab.sensors import SensorBase, ImuCfg
    from scentience_isaaclab.olfactory_sensor import OlfactorySensor, OlfactorySensorCfg

    if "env_mask" not in inspect.signature(SensorBase._update_buffers_impl).parameters:
        raise ValueError("requires Lab 3 env_mask API")
    cfg = OlfactorySensorCfg(prim_path="{ENV_REGEX_NS}/Robot/base")
    cfg.validate()
    if not issubclass(OlfactorySensor, SensorBase) or cfg.class_type is not OlfactorySensor:
        raise ValueError("invalid sensor binding")
    if not cfg.offset.rot == ImuCfg.OffsetCfg().rot == (0., 0., 0., 1.):
        raise ValueError("expected xyzw offsets")
    if cfg.copy().to_dict() != cfg.to_dict():
        raise ValueError("sensor configuration round trip failed")
    return "SensorBase/configclass, xyzw offset, config round trip"


def run_checks():
    checks = []

    def check(name, fn):
        try:
            detail = fn()
            print(f"[PASS] {name}: {detail}")
            checks.append(True)
        except Exception as exc:
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            checks.append(False)

    def devices():
        import torch
        import warp as wp
        return {"torch": torch.__version__, "warp": wp.__version__,
                "torch_cuda": torch.cuda.is_available(), "warp_cuda_count": wp.get_cuda_device_count()}

    check("target versions", versions)
    check("sensor and standard Imu bindings", check_binding)
    check("tensor backends (CPU is allowed for diagnostic runs)", devices)
    print("Binding checks only; live scene verification still requires verify_in_isaac.py.")
    return int(not all(checks))


def main():
    from isaaclab.app import launch_simulation

    args = parse_launch_args(argparse.ArgumentParser(description=__doc__))
    with launch_simulation(physx_physics().PhysxCfg(), args):
        # Kit can terminate the interpreter on context exit. Propagate failure first.
        if run_checks():
            raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
