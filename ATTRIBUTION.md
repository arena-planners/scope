SCOPE predictor adapted from TempleRAIL/scope (so-scope branch, commit dc9792a5).
Source: https://github.com/TempleRAIL/scope
License: MIT (Copyright 2022 Temple Robotics and Artificial Intelligence Lab).
Vendored files: scripts/{model,convlstm,local_occ_grid_map,bresenham_torch}.py.

DRL-VO policy reused from arena-planners/drlvo (GPL-3.0), itself adapted from
TempleRAIL/drl_vo_nav (humble branch). Vendored file: policy.py (with an added
compute_velocity_commands_with_ped_map() variant).

The SCOPE predictor (MIT) and the DRL-VO policy (GPL-3.0) are combined and loaded
in the same process, so this submodule is licensed GPL-3.0 (the more restrictive
of the two). See LICENSE.

Paper: Xie, Z. & Dames, P. "SCOPE: Stochastic Cartographic Occupancy Prediction
Engine for Uncertainty-Aware Dynamic Navigation." IEEE T-RO 41, 4139-4158 (2025).
doi:10.1109/TRO.2025.3578234
