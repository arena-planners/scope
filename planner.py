"""SCOPE predictor + DRL-VO policy wrapper for the arena_planners bridge.

SCOPE (so-scope variant) is a predictor-only front-end. It accumulates a 10-frame
history of ego-centric 64x64 occupancy grids built from the laser scan, runs the
ConvLSTM predictor once to obtain a predicted future OGM, resizes 64->80 and
thresholds it to a binary 2x80x80 ped-map, then feeds that ped-map into the
reused DRL-VO PPO policy (which normally zeroes the ped channel) to produce
[v, omega].
"""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import torch
from arena_planners.geometry import lookahead_on_path, world_to_robot_frame
from arena_planners.sdk import load_manifest, main_loop

# bring vendored upstream scripts onto path
_SCRIPTS = pathlib.Path(__file__).parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))

from local_occ_grid_map import LocalMap  # noqa: E402
from model import so_scope  # noqa: E402
from policy import DrlVoPolicy  # noqa: E402

# --- SCOPE OGM constants (mirror decode_demo.py:58-75, model.py:72-74) ---
_IMG_SIZE: int = 64
_SEQ_LEN: int = 10
_RANGE_LIMIT: float = 30.0
_MAP_X_LIMIT = [0.0, 6.4]
_MAP_Y_LIMIT = [-3.2, 3.2]
_RESOLUTION: float = 0.1
_P_PRIOR: float = 0.5
# upstream lidar FOV: -135deg .. +135deg (270deg, Hokuyo); decode_demo.py:168
_FOV_HALF_RAD: float = 135.0 * np.pi / 180.0

# --- DRL-VO policy constants (mirror drlvo/planner.py) ---
_VX_LIMIT: float = 0.5
_WZ_LIMIT: float = 0.7
_SCAN_BEAMS: int = 720
_GOAL_MAX_DIST: float = 2.0
# DRL-VO ped channel: 2 x 80 x 80 = 12800 (policy.py forward: reshape(-1,2,80,80))
_PED_GRID: int = 80
_OCC_THRESHOLD: float = 0.5

_SCOPE_WEIGHTS = os.path.join(os.path.dirname(__file__), "model", "so_scope_model.pth")
# DRL-VO weights dest is model/drl_vo.zip; PPO.load also accepts the bare stem.
_DRL_WEIGHTS = os.path.join(os.path.dirname(__file__), "model", "drl_vo")

_device = torch.device("cpu")

_scope_model: so_scope | None = None
_drl_policy: DrlVoPolicy | None = None

# DRL-VO scan history (10 frames of raw scan)
_scan_history_buffer: list[list[float]] = []
# SCOPE OGM history (10 frames of 64x64 tensors)
_ogm_history: list[torch.Tensor] = []


def _get_scope() -> so_scope:
    global _scope_model
    if _scope_model is None:
        m = so_scope(input_channels=1, latent_dim=512, output_channels=1)
        checkpoint = torch.load(_SCOPE_WEIGHTS, map_location=_device)
        m.load_state_dict(checkpoint["model"])
        m.to(_device).eval()
        _scope_model = m
    return _scope_model


def _get_drl() -> DrlVoPolicy:
    global _drl_policy
    if _drl_policy is None:
        _drl_policy = DrlVoPolicy(
            weights_path=_DRL_WEIGHTS,
            range_limit=_RANGE_LIMIT,
            vx_limit=_VX_LIMIT,
            wz_limit=_WZ_LIMIT,
        )
    return _drl_policy


def _scan_to_ogm(scan: list[float]) -> torch.Tensor:
    """Convert one lidar scan to an ego-centric 64x64 binary OGM tensor.

    Mirrors the OGM-building half of decode_demo.py:155-203 for a single frame
    at the robot's own (zero) reference pose: build a LocalMap, project the scan
    to cartesian via lidar_scan_xy with zero odom, discretize to a binary grid.
    The multi-step prediction loop in decode_demo (211-214) is NOT mirrored: so
    SCOPE does the temporal modelling internally over the OGM history.
    """
    distances = np.asarray(scan, dtype=np.float32)
    distances = np.clip(distances, 0.0, _RANGE_LIMIT)
    n_pts = distances.shape[0]

    grid_map = LocalMap(
        X_lim=_MAP_X_LIMIT,
        Y_lim=_MAP_Y_LIMIT,
        resolution=_RESOLUTION,
        p=_P_PRIOR,
        size=[1, 1],
        device=_device,
    )
    # distances/odom shaped [batch=1, time=1, n_pts] as lidar_scan_xy expects.
    dist_t = torch.from_numpy(distances).to(_device).reshape(1, 1, n_pts)
    angles = torch.linspace(-_FOV_HALF_RAD, _FOV_HALF_RAD, n_pts, device=_device)
    zeros = torch.zeros(1, 1, device=_device)
    dx, dy = grid_map.lidar_scan_xy(dist_t, angles, zeros, zeros, zeros)
    binary_map = grid_map.discretize(dx, dy)  # [1, 1, 64, 64]
    return binary_map.reshape(_IMG_SIZE, _IMG_SIZE)


def _scope_predict(ogm_seq: list[torch.Tensor]) -> np.ndarray:
    """Run so_scope on a 10-frame OGM sequence. Returns a [64,64] float array.

    so_scope.forward (model.py:530-553) returns a SINGLE tensor [B,1,64,64]
    (ConvLSTM -> 1x1 conv -> sigmoid). It does NOT return (pred, kl_loss); only
    the teacher `scope`/`scope_plus_plus` classes do. Input is reshaped
    internally to [-1, SEQ_LEN, 1, 64, 64], so a flat [1, SEQ_LEN, 64, 64] feed
    is sufficient.
    """
    model = _get_scope()
    seq = torch.stack(ogm_seq, dim=0).reshape(1, _SEQ_LEN, 1, _IMG_SIZE, _IMG_SIZE)
    with torch.no_grad():
        pred = model(seq.to(_device))
    return pred.reshape(_IMG_SIZE, _IMG_SIZE).cpu().numpy()


def _ogm_to_ped_map(ogm: np.ndarray) -> np.ndarray:
    """Resize 64x64 predicted OGM to 80x80, threshold to binary, tile to 2x80x80.

    DRL-VO CustomCNN.forward reshapes the first 12800 obs floats to (2,80,80)
    (policy.py:208-212). Original DRL-VO zeroes this; SCOPE supplies a binary
    occupancy prediction. Threshold at 0.5 keeps the encoding binary, matching
    DRL-VO's training distribution shape.
    """
    import cv2

    resized = cv2.resize(
        ogm.astype(np.float32), (_PED_GRID, _PED_GRID), interpolation=cv2.INTER_LINEAR
    )
    binary = (resized >= _OCC_THRESHOLD).astype(np.float32)
    return np.tile(binary.reshape(-1), 2).astype(np.float32)  # (12800,)


def step(features: dict) -> list[float]:
    """Compute [v, omega] from raw obs via SCOPE prediction + DRL-VO policy."""
    scan_raw = features.get("laser_scan")
    if scan_raw is not None and len(scan_raw) > 0:
        current_scan = np.asarray(scan_raw, dtype=np.float32).tolist()
    else:
        current_scan = [_RANGE_LIMIT] * _SCAN_BEAMS

    # update DRL-VO scan history
    _scan_history_buffer.append(current_scan)
    if len(_scan_history_buffer) > _SEQ_LEN:
        del _scan_history_buffer[0]
    while len(_scan_history_buffer) < _SEQ_LEN:
        _scan_history_buffer.insert(0, current_scan)
    scan_history = [v for frame in _scan_history_buffer for v in frame]

    # update SCOPE OGM history
    ogm = _scan_to_ogm(current_scan)
    _ogm_history.append(ogm)
    if len(_ogm_history) > _SEQ_LEN:
        del _ogm_history[0]
    while len(_ogm_history) < _SEQ_LEN:
        _ogm_history.insert(0, ogm)

    pred_ogm = _scope_predict(_ogm_history)
    ped_map = _ogm_to_ped_map(pred_ogm)

    # sub-goal extraction (identical to drlvo/planner.py)
    robot_pose = features.get("robot_pose")
    global_plan = features.get("global_plan")
    goal_pose = features.get("goal_pose")

    target_world: tuple[float, float] | None = None
    if (
        robot_pose is not None
        and global_plan is not None
        and len(robot_pose) >= 3
        and len(global_plan) > 0
    ):
        target_world = lookahead_on_path(global_plan, robot_pose, lookahead=_GOAL_MAX_DIST)

    sub_goal_rf: tuple[float, float] | None = None
    if target_world is not None and robot_pose is not None:
        sub_goal_rf = world_to_robot_frame(target_world, robot_pose)

    if (
        sub_goal_rf is None
        and robot_pose is not None
        and goal_pose is not None
        and len(robot_pose) >= 3
        and len(goal_pose) >= 2
    ):
        dx = float(goal_pose[0] - robot_pose[0])
        dy = float(goal_pose[1] - robot_pose[1])
        theta = float(robot_pose[2])
        dist = float(np.hypot(dx, dy))
        angle = (np.arctan2(dy, dx) - theta + np.pi) % (2 * np.pi) - np.pi
        sub_goal_rf = (
            float(np.cos(angle) * min(dist, _GOAL_MAX_DIST)),
            float(np.sin(angle) * min(dist, _GOAL_MAX_DIST)),
        )

    sub_goal = [sub_goal_rf[0], sub_goal_rf[1]] if sub_goal_rf is not None else [0.0, 0.0]

    vx, wz = _get_drl().compute_velocity_commands_with_ped_map(
        ped_map=ped_map,
        scan_history=scan_history,
        current_scan=current_scan,
        sub_goal=sub_goal,
    )
    return [vx, wz]


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    global _scope_model, _drl_policy
    _scope_model = None
    _drl_policy = None
    _scan_history_buffer.clear()
    _ogm_history.clear()


if __name__ == "__main__":
    manifest = load_manifest(pathlib.Path(__file__).parent / "planner.yaml")
    main_loop(step, manifest=manifest, on_reset=on_reset)
