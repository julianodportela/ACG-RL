# Structural overlap in the frozen panels

This audit uses puzzle definitions and historical training IDs. Two puzzles match if their alphabet size, code length and repetition rule agree and a global symbol renaming and position permutation make every scored clue identical. Clue order and generator overlap do not enter the puzzle ID. The script enumerates every relabeling and checks its original puzzle ID against the recorded training journals.

| Panel | Cell | Puzzles | Distinct structures | In any historical training run | In the four saved policies' training | In the parent's training | In original evaluation grid | In the other new panel |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fresh | L2S5NO8 | 24 | 16 | 23 | 18 | 11 | 21 | 13 |
| fresh | L2S6RO0 | 24 | 22 | 7 | 3 | 3 | 3 | 1 |
| fresh | L3S4NO8 | 24 | 19 | 22 | 13 | 7 | 14 | 8 |
| fresh | L3S5RO0 | 24 | 24 | 0 | 0 | 0 | 0 | 0 |
| fresh | L4S4RO8 | 24 | 24 | 0 | 0 | 0 | 0 | 0 |
| fresh | L4S5NO0 | 24 | 24 | 1 | 1 | 0 | 0 | 0 |
| fresh | all | 144 | 129 | 53 | 35 | 21 | 38 | 22 |
| feedback | L2S5NO8 | 12 | 8 | 12 | 8 | 6 | 10 | 10 |
| feedback | L2S6RO0 | 12 | 12 | 3 | 0 | 0 | 0 | 1 |
| feedback | L3S4NO8 | 12 | 10 | 11 | 8 | 4 | 9 | 6 |
| feedback | L3S5RO0 | 12 | 12 | 0 | 0 | 0 | 0 | 0 |
| feedback | L4S4RO8 | 12 | 12 | 0 | 0 | 0 | 0 | 0 |
| feedback | L4S5NO0 | 12 | 12 | 0 | 0 | 0 | 0 | 0 |
| feedback | all | 72 | 66 | 26 | 16 | 10 | 19 | 17 |

The comparison covers 17,852 distinct puzzle IDs from 26 training journals. All fresh and feedback puzzles have new exact IDs. The saved-policy column uses the union of the four high-learning-rate 8B and 14B training runs. Counts refer to puzzles and can overlap across columns. All 240 extrapolation puzzles belong to logical domains absent from historical training. The study reuses that previously defined extrapolation panel. This audit describes the historical runs and preserves every puzzle in the frozen prospective endpoints.

## Historical sensitivity at 16,384 tokens

This exploratory comparison includes only original held-out puzzles whose structure was absent from all four saved policies' training histories.

117 puzzles across six held-out cells. Each cell has equal weight in accuracy and paired effects. Raw response totals weight individual responses equally.

| Policy | Correct | Attempts | Equal-cell accuracy |
|---|---:|---:|---:|
| 8b-uniform | 436 | 468 | 94.43% |
| 8b-joint_lr | 408 | 468 | 89.24% |
| 14b-uniform | 443 | 468 | 95.47% |
| 14b-joint_lr | 463 | 468 | 99.13% |

Paired differences in percentage points with 95% puzzle-bootstrap intervals.

- 8b, -5.19 [-8.14, -2.38]
- 14b, +3.66 [+1.56, +5.92]
- 14b minus 8b, +8.85 [+4.81, +13.04]

For the same four saved policies, the fresh-panel analysis uses the corresponding common subset defined before a full fresh policy evaluation was available. The committed JSON fixes the included IDs. The independent-seed policies have their own training histories and are outside this diagnostic.

The JSON records the equivalence class and matching training runs for each new puzzle. [Puzzle-level results](structure-overlap.json)

```bash
PYTHONPATH=src python scripts/v2_structure_overlap.py --bundle results/v2-completed-2026-11-28 --study results/v2-transfer-2026-11-28
```

To score saved-adapter rows, append `--saved-runs PATH_TO_RUNS --out OUTPUT_DIRECTORY` to the command. This also checks the adapter and base revision against the archive.
