# Saved policies and their base models

6 of 6 planned policy evaluations have complete raw rows.

| Policy | Panel | Correct at 16k | Attempts | Generated tokens, full panel |
|---|---|---:|---:|---:|
| saved-8b-uniform | fresh | 543 | 576 | 11,058,775 |
| saved-8b-uniform | extrapolation | 813 | 960 | 11,058,775 |
| saved-8b-joint_lr | fresh | 524 | 576 | 12,524,988 |
| saved-8b-joint_lr | extrapolation | 810 | 960 | 12,524,988 |
| saved-8b-base | fresh | 504 | 576 | 14,933,522 |
| saved-8b-base | extrapolation | 746 | 960 | 14,933,522 |
| saved-14b-uniform | fresh | 559 | 576 | 9,941,982 |
| saved-14b-uniform | extrapolation | 876 | 960 | 9,941,982 |
| saved-14b-joint_lr | fresh | 570 | 576 | 8,258,476 |
| saved-14b-joint_lr | extrapolation | 918 | 960 | 8,258,476 |
| saved-14b-base | fresh | 522 | 576 | 12,302,157 |
| saved-14b-base | extrapolation | 830 | 960 | 12,302,157 |

## Paired effects

Differences are percentage points at 16,384 tokens. The 95% intervals resample paired puzzles within cells and condition on the trained policies.

- saved-8b, fresh -3.30 [-5.90, -0.69]
- saved-8b, extrapolation -0.31 [-3.12, +2.40]
- saved-8b-uniform minus base, fresh +6.77 [+3.65, +10.07]
- saved-8b-uniform minus base, extrapolation +6.98 [+4.06, +9.90]
- saved-8b-joint_lr minus base, fresh +3.47 [+0.69, +6.42]
- saved-8b-joint_lr minus base, extrapolation +6.67 [+3.85, +9.48]
- saved-14b, fresh +1.91 [+0.52, +3.47]
- saved-14b, extrapolation +4.38 [+2.19, +6.56]
- saved-14b-uniform minus base, fresh +6.42 [+3.99, +9.20]
- saved-14b-uniform minus base, extrapolation +4.79 [+2.29, +7.40]
- saved-14b-joint_lr minus base, fresh +8.33 [+5.56, +11.46]
- saved-14b-joint_lr minus base, extrapolation +9.17 [+6.77, +11.56]
- saved-interaction, fresh +5.21 [+1.91, +8.85]
- saved-interaction, extrapolation +4.69 [+1.25, +8.54]
