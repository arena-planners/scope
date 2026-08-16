# scope

Arena wrapper for the **SCOPE** (Stochastic Cartographic Occupancy Prediction Engine, so-scope variant) predictor paired with the **DRL-VO** policy. SCOPE is adapted from [TempleRAIL/scope](https://github.com/TempleRAIL/scope) (so-scope branch); the DRL-VO policy is reused from the `drlvo` planner.

SCOPE builds a 10-frame history of ego-centric 64x64 occupancy grids from the laser scan, runs a ConvLSTM predictor to obtain a predicted future occupancy map, and feeds that map into DRL-VO's pedestrian channel (which DRL-VO normally zeroes) to produce `[vx, wz]`.

## Run

```sh
arena launch robot.mobile:=drl robot.mobile.planner:=scope
```

Requires a global plan. Defaults to `nav2/navfn`.

## Files

- `planner.py`: entry point. Scan -> SCOPE OGM prediction -> DRL-VO policy produces `[vx, wz]`.
- `policy.py`: vendored DRL-VO ResNet+PPO loader, with an added `compute_velocity_commands_with_ped_map()` that accepts SCOPE's predicted ped-map instead of zeros.
- `scripts/`: vendored SCOPE predictor (`model.py`, `convlstm.py`, `local_occ_grid_map.py`, `bresenham_torch.py`).
- `planner.yaml`: observation manifest (`obs_policy: lossless` so the scan/OGM history buffers stay coherent).
- `weights.yaml`: pulls `so_scope_model.pth` from [arena-rosnav/scope](https://huggingface.co/arena-rosnav/scope) and reuses `drl_vo.zip` from [arena-rosnav/drlvo](https://huggingface.co/arena-rosnav/drlvo) on `arena feature planners add scope`.
- See [ATTRIBUTION.md](ATTRIBUTION.md) for code provenance. Weight metadata lives on the HF repos.

## License

GPL-3.0. The SCOPE predictor is MIT and the DRL-VO policy is GPL-3.0; combined in one process, the submodule is GPL-3.0 (the more restrictive of the two). See [LICENSE](LICENSE).
