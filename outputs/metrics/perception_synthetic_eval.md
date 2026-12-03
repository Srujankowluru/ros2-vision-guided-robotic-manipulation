# Localization comparison (synthetic, NOT Gazebo, NOT a real sensor)

Scenes per noise level: 150. Error = distance between the estimated and true box centre (mm); yaw error is modulo 90 deg. 'gtmask' = ground-truth mask with a perturbed boundary; 'heuristic' = depth/table foreground rule.

## noise: ideal

occlusion buckets (target pixel visibility): {'none': 121, 'light': 22, 'heavy': 7}

| method | poses | 3D err mean [95% CI] | median | p95 | within 10 mm | yaw median / p95 (deg) | stability RMS (mm) | heavy-occlusion median 3D err |
|---|---|---|---|---|---|---|---|---|
| A_box_centre_depth | 150/150 | 34.5 [32.9, 36.7] | 33.1 | 37.2 | 1% | 23.1 / 42.0 | 0.00 | 38.0 (n=7) |
| B_mask_depth_gtmask | 150/150 | 11.9 [10.7, 13.6] | 10.3 | 16.5 | 44% | 0.0 / 0.3 | 0.00 | 17.9 (n=7) |
| C_mask_pointcloud_gtmask | 150/150 | 1.2 [1.0, 1.5] | 0.5 | 3.2 | 99% | 0.3 / 0.7 | 0.00 | 0.4 (n=7) |
| B_mask_depth_heuristic | 150/150 | 24.0 [19.9, 28.6] | 10.1 | 87.5 | 47% | 0.0 / 32.9 | 0.00 | 83.4 (n=7) |
| C_mask_pointcloud_heuristic | 150/150 | 15.3 [10.3, 21.3] | 0.5 | 103.3 | 84% | 0.3 / 31.2 | 0.00 | 93.2 (n=7) |
| D_box_points_existing | 150/150 | 13.5 [9.6, 18.2] | 0.1 | 74.5 | 77% | 0.0 / 27.7 | 0.00 | 73.8 (n=7) |

Method C uncertainty: median sigma 0.5 mm; error within 2 sigma in 68% of 150 cases; error/sigma correlation 0.52.

| decision stage | accept | reobserve | reject | accepted with xy error > 10 mm | accepted with error > 25 mm (jaw slack) |
|---|---|---|---|---|---|
| pipeline, gt masks | 144 | 4 | 2 | 0 of 144 | 0 of 144 |
| pipeline, heuristic masks | 125 | 16 | 9 | 0 of 125 | 0 of 125 |
| baseline D, act on every pose | 150 | 0 | 0 | 35 of 150 | 26 of 150 |

## noise: moderate

occlusion buckets (target pixel visibility): {'none': 113, 'light': 26, 'heavy': 11}

| method | poses | 3D err mean [95% CI] | median | p95 | within 10 mm | yaw median / p95 (deg) | stability RMS (mm) | heavy-occlusion median 3D err |
|---|---|---|---|---|---|---|---|---|
| A_box_centre_depth | 150/150 | 33.9 [32.4, 35.9] | 32.6 | 36.2 | 5% | 20.2 / 43.6 | 0.42 | 31.8 (n=11) |
| B_mask_depth_gtmask | 150/150 | 12.3 [11.0, 13.9] | 11.1 | 15.5 | 37% | 0.9 / 13.8 | 0.12 | 15.2 (n=11) |
| C_mask_pointcloud_gtmask | 150/150 | 3.2 [2.4, 4.2] | 1.8 | 6.0 | 96% | 0.8 / 3.1 | 0.19 | 3.1 (n=11) |
| B_mask_depth_heuristic | 150/150 | 25.5 [21.5, 29.7] | 10.9 | 84.5 | 33% | 1.2 / 34.4 | 0.20 | 68.9 (n=11) |
| C_mask_pointcloud_heuristic | 150/150 | 15.6 [10.6, 20.8] | 1.6 | 91.5 | 81% | 0.9 / 30.6 | 0.22 | 86.5 (n=11) |
| D_box_points_existing | 150/150 | 18.8 [14.8, 23.0] | 4.4 | 77.0 | 70% | 1.4 / 31.4 | 2.35 | 65.5 (n=11) |

Method C uncertainty: median sigma 2.4 mm; error within 2 sigma in 94% of 150 cases; error/sigma correlation 0.66.

| decision stage | accept | reobserve | reject | accepted with xy error > 10 mm | accepted with error > 25 mm (jaw slack) |
|---|---|---|---|---|---|
| pipeline, gt masks | 147 | 0 | 3 | 0 of 147 | 0 of 147 |
| pipeline, heuristic masks | 117 | 17 | 16 | 0 of 117 | 0 of 117 |
| baseline D, act on every pose | 150 | 0 | 0 | 45 of 150 | 24 of 150 |

## noise: heavy

occlusion buckets (target pixel visibility): {'none': 121, 'light': 16, 'heavy': 13}

| method | poses | 3D err mean [95% CI] | median | p95 | within 10 mm | yaw median / p95 (deg) | stability RMS (mm) | heavy-occlusion median 3D err |
|---|---|---|---|---|---|---|---|---|
| A_box_centre_depth | 150/150 | 36.0 [33.6, 39.0] | 32.7 | 38.9 | 2% | 21.8 / 43.8 | 0.81 | 91.8 (n=13) |
| B_mask_depth_gtmask | 150/150 | 14.4 [13.1, 16.0] | 12.9 | 15.7 | 32% | 2.2 / 25.0 | 0.31 | 15.8 (n=13) |
| C_mask_pointcloud_gtmask | 149/150 | 4.8 [4.1, 5.8] | 4.0 | 7.8 | 97% | 1.4 / 6.5 | 0.45 | 5.4 (n=12) |
| B_mask_depth_heuristic | 150/150 | 27.6 [23.2, 31.9] | 13.1 | 91.6 | 26% | 3.3 / 33.9 | 0.30 | 85.1 (n=13) |
| C_mask_pointcloud_heuristic | 150/150 | 17.8 [12.7, 22.8] | 3.8 | 104.2 | 84% | 1.5 / 31.7 | 0.36 | 96.6 (n=13) |
| D_box_points_existing | 150/150 | 21.8 [18.0, 25.7] | 10.5 | 78.4 | 69% | 22.4 / 42.3 | 1.61 | 76.3 (n=13) |

Method C uncertainty: median sigma 5.1 mm; error within 2 sigma in 99% of 149 cases; error/sigma correlation 0.88.

| decision stage | accept | reobserve | reject | accepted with xy error > 10 mm | accepted with error > 25 mm (jaw slack) |
|---|---|---|---|---|---|
| pipeline, gt masks | 140 | 2 | 8 | 1 of 140 | 0 of 140 |
| pipeline, heuristic masks | 127 | 11 | 12 | 1 of 127 | 0 of 127 |
| baseline D, act on every pose | 150 | 0 | 0 | 46 of 150 | 14 of 150 |
