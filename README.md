# Using One Opponent Model Twice: saved results and verification

Saved results and a verification script for the paper
*Using One Opponent Model Twice: When More Search Hurts in Imperfect-Information Games* by Zening Li.

## Quick start

Python 3.10 or later and NumPy are required.

```
python -m pip install -r requirements.txt
python verify.py
```

The script finishes in a few seconds and ends with `mismatches` equal to 0 when every check passes.

## What the script checks

- SHA-256 hashes of the files in this repository, listed in `SHA256SUMS`.
- Tables 1 and 2, computed from the formulas of the constructed games.
- Tables 3 to 6, recomputed from the saved results. This includes the Hoeffding intervals of Table 3, the paired *t* intervals of Table 5 and the 10,000-resample bootstrap of Table 6.
- The 64 points of Figure 1.
- The main numbers quoted in Sections 4 and 5.

The printed table and figure values are stored in `paper_values.json`.

## What it does not check

The script starts from saved results. It does not play games, rerun searches or retrain models, and the code that produced the results is not included here. The proofs are in the paper.

## Files in `results/`

| File | Used for |
|---|---|
| `small_budget_2026-12-13.json` | Table 3 and Section 4.2 |
| `continuation_cells_2026-12-13.json` | Table 4 (original panel), Table 5 (Flat MC), Section 4.5 |
| `v51_public_2026-12-14.json` | Table 4 (second group) |
| `v51_summary_2026-12-14.json` | Section 4.2 (second group) |
| `mccfr_local_2026-12-14.json` | Six MCCFR seeds, Sections 4.3 and 4.5 |
| `continuation_transfer_2026-12-13.json` | Fold-biased and uniform opponents, Sections 4.3 and 4.5 |
| `search_extension_2026-12-13.json` | Table 5 (Root-UCB1 and UCT), Figure 1 |
| `round_budgets_2026-12-13.json` | Uniform opponent, Section 4.5 |
| `p2_stage1_formal_724dd77_public.json` | Table 6 and Section 5 |

Names inside the files differ from those in the paper. `self_ref` is the reference policy, `dev_handcrafted_v1` and `handcrafted` are the hand-written opponent, `polar` is Polarised, `root` is Root-UCB1, `tree` is information-set UCT, `univ_6r2s` is the six-rank Leduc game, and `S` and `M` are the MLP and the GRU. In cell names, the first digit is the belief and the second the response, with 1 for fitted. Some hash fields refer to source files and intermediate results not included here. `small_budget_2026-12-13.json` was originally named `receipt.json`.

In the neural-screen file, host names and device identifiers were replaced by placeholders before release. No scientific value was changed.

## Status of the evidence

All results are development results. The independent evaluation protocol mentioned in the paper has not been executed, and no held-out opponent was evaluated. The 768 to 12,288 budget window was chosen after looking at part of the data.

## Licence

Copyright (c) 2026 Zening Li.

- `verify.py` is released under the MIT License, see `LICENSE`.
- The files in `results/`, `paper_values.json` and this README are released under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/), see `LICENSE-DATA`.

The paper itself is not part of this repository and is not covered by these licences.
