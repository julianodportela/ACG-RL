# Transfer study results

17 of 17 planned policy evaluations have complete raw rows.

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
| rep-8b-uniform | fresh | 532 | 576 | 11,396,926 |
| rep-8b-uniform | extrapolation | 805 | 960 | 11,396,926 |
| rep-8b-joint_lr | fresh | 535 | 576 | 10,480,249 |
| rep-8b-joint_lr | extrapolation | 806 | 960 | 10,480,249 |
| rep-14b-uniform | fresh | 557 | 576 | 9,875,930 |
| rep-14b-uniform | extrapolation | 851 | 960 | 9,875,930 |
| rep-14b-joint_lr | fresh | 565 | 576 | 9,858,307 |
| rep-14b-joint_lr | extrapolation | 899 | 960 | 9,858,307 |
| parent | feedback | 164 | 288 | 3,269,078 |
| block-11-easy | feedback | 147 | 288 | 3,359,303 |
| block-11-frontier | feedback | 151 | 288 | 3,294,584 |
| block-11-hard | feedback | 162 | 288 | 3,327,634 |
| block-29-hard | feedback | 163 | 288 | 3,285,576 |
| block-29-easy | feedback | 155 | 288 | 3,323,937 |
| block-29-frontier | feedback | 151 | 288 | 3,368,254 |

## Paired effects

Differences are percentage points at 16,384 tokens. The 95% intervals resample paired puzzles within cells and condition on the trained policies.

- saved-8b, fresh -3.30 [-5.90, -0.69]
- saved-8b, extrapolation -0.31 [-3.12, +2.40]
- saved-14b, fresh +1.91 [+0.52, +3.47]
- saved-14b, extrapolation +4.38 [+2.19, +6.56]
- saved-interaction, fresh +5.21 [+1.91, +8.85]
- saved-interaction, extrapolation +4.69 [+1.25, +8.54]
- rep-8b, fresh +0.52 [-2.08, +3.12]
- rep-8b, extrapolation +0.10 [-2.50, +2.71]
- rep-14b, fresh +1.39 [-0.17, +2.96]
- rep-14b, extrapolation +5.00 [+2.71, +7.29]
- rep-interaction, fresh +0.87 [-1.91, +3.82]
- rep-interaction, extrapolation +4.90 [+1.04, +8.65]

## Checkpoint interventions

Change in feedback accuracy in percentage points per million sampled training tokens. Each block contrast compares frontier training with the mean of easy and hard training.

- block-11-easy -0.73 [-1.56, +0.09]
- block-11-frontier -0.56 [-1.33, +0.26]
- block-11-hard -0.09 [-0.86, +0.69]
- block-29-hard -0.04 [-0.82, +0.77]
- block-29-easy -0.39 [-1.08, +0.34]
- block-29-frontier -0.56 [-1.34, +0.17]
- Block 11, frontier advantage -0.15 [-0.86, +0.54]
- Block 29, frontier advantage -0.35 [-1.04, +0.39]
