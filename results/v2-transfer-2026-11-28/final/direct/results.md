# Transfer study results

3 of 3 planned policy evaluations have complete raw rows.

| Policy | Panel | Correct at 16k | Attempts | Generated tokens, full panel |
|---|---|---:|---:|---:|
| direct-8b | fresh | 495 | 576 | 11,557,821 |
| direct-8b | extrapolation | 764 | 960 | 11,557,821 |
| rep-8b-joint_lr | fresh | 535 | 576 | 10,480,249 |
| rep-8b-joint_lr | extrapolation | 806 | 960 | 10,480,249 |
| rep-8b-uniform | fresh | 532 | 576 | 11,396,926 |
| rep-8b-uniform | extrapolation | 805 | 960 | 11,396,926 |

## Paired effects

Differences are percentage points at 16,384 tokens. The 95% intervals resample paired puzzles within cells and condition on the trained policies.

- mixed_lr minus joint_lr, fresh -6.94 [-10.24, -3.82]
- mixed_lr minus joint_lr, extrapolation -4.38 [-7.29, -1.56]
- mixed_lr minus uniform, fresh -6.42 [-9.55, -3.47]
- mixed_lr minus uniform, extrapolation -4.27 [-7.29, -1.25]
