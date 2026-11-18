# DataSentry project benchmarks

These are measured project runs, separate from the submitted regression paper.
Each CSV has 720 fitted arms: five grouped split seeds, three training-feature
corruption mechanisms, four levels (0%, 5%, 15%, 30%), four fixed/heuristic
cleaning strategies, and three model families. The adjacent JSON file records
the source CSV hash, task, feature exclusions, model settings, and package
versions. The input datasets and UCI attribution are in [data/README.md](../data/README.md).

| Run | Task | Primary metric | Clean 0% median/mode means across five splits |
| --- | --- | --- | --- |
| `student_regression.csv` | Predict early `G3`; exclude `G1`, `G2`, `absences` | RMSE, lower better | Ridge 2.805; forest 2.783; MLP 2.765 |
| `wine_classification.csv` | Classify six ordered red-wine ratings | Macro F1, higher better | Logistic 0.330; forest 0.280; MLP 0.289 |
| `energy_regression.csv` | Predict heating load; encode `X6`, `X8` as categories | RMSE, lower better | Ridge 2.833; forest 0.649; MLP 3.632 |

The fixed training-guided rule improved/tied/worsened versus median/mode in
9/12/6 student conditions, 12/12/3 wine conditions, and 11/15/1 energy
conditions. Each set has 27 positive-corruption condition means (three
mechanisms × three positive levels × three models), averaged over five paired
seeds. These counts describe different metrics and are **not pooled**.

All stored primary scores are finite. Within each seed, mechanism, and level,
the four strategies share the same split and corruption-mask hashes. The
student run's RMSE, MAE, R², and hashes match all 720 submitted-paper student
arms exactly; the energy run deliberately changes treatment of the numeric
category codes. Wine is newly evaluated as classification. Do not substitute
these wine scores for the paper's regression RMSE.

The six wine classes are imbalanced. In the clean 0% median/mode condition,
none of the three models predicted a rating of 8 across the five held-out
splits, although rating 8 was present in each. Read the per-run confusion
matrices and macro F1 alongside accuracy. All 240 wine MLP fits reached the
250-iteration limit; the run records expose convergence warnings. These are
fixed-budget comparison results, not evidence that a neural network is
intrinsically unsuitable or that rare ratings are impossible to learn.

Recreate these files using the three full commands in the repository README
(remove `--quick` and set each output path). Synthetic corruption is restricted
to training features; the target and held-out data are not synthetically
corrupted. The heuristic is measured, not assumed to be the best cleaning
method. Naturally corrupted inputs and deployment-time drift require separate
evaluation.
