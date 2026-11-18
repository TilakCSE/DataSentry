# DataSentry backend contract

DataSentry accepts a tabular CSV with one supervised target. The user chooses
`regression` or `classification` explicitly; a numeric target is not, by itself,
evidence that regression is the intended task. Quality profiling works even
before a task is chosen. The submitted research benchmark remains reproducible
with the default regression configuration.

## Supported comparison

- Regression targets are finite numbers. Its models are Ridge, random forest
  regressor, and MLP regressor, plus an optional median-only dummy reference.
  Report RMSE, MAE, and R-squared; lower RMSE is better.
- Classification targets are nonmissing finite labels (strings or numeric
  categories), with at least two classes. Its models are logistic regression,
  random forest classifier, and MLP classifier, plus an optional most-frequent
  dummy reference. Report accuracy, balanced accuracy, macro F1, and weighted
  F1; higher macro F1 is better. Report class support and the confusion matrix
  so rare classes are visible. For numeric ordered ratings, an explicit
  `ordinal_target` option adds class-distance MAE as a supplementary measure.
- Numeric columns can be designated categorical when their numbers are codes,
  such as the energy dataset's orientation and glazing distribution fields.
- A target is never imputed. Columns unavailable at prediction time must be
  excluded by the user or the dataset preset.

Every cleaning strategy in a condition receives the same training/test split
and synthetic corruption mask. Exact feature duplicates stay on one side of
the split. Classification additionally checks class representation. Synthetic
corruption touches only training features. Fitted imputers, encoders, scalers,
clipping bounds, and models see training data only. Held-out scores are used
for evaluation, never to choose the recommended recipe.

The `adaptive` arm is the frozen rule used in the submitted research. The
separate `validated` arm tries median/mode, IQR, and KNN with three grouped
folds inside the outer training partition. It selects the lowest mean RMSE
for regression or highest mean macro F1 for classification, then refits that
recipe on the whole outer training partition. Its inner validation features
are the available (possibly corrupted) training features; no clean reference
is assumed for a user's uploaded CSV.

`summarize_results` pairs each arm with median/mode on the same seed,
mechanism, corruption level, and model. Its `improvement_vs_median` is positive
when the alternative is better: lower RMSE for regression or higher macro F1
for classification. Cross-task raw scores are never averaged.

The original red-wine research experiment treated its ordinal rating as a
numeric regression outcome. The final project also supports wine as a
six-class classification task. Their metrics and results must stay separate.

## Backend completion criteria

The interactive upload path accepts UTF-8 CSV with common comma, semicolon,
tab, or pipe separators. Its initial limits are 20 MiB, 20,000 rows, and 100
columns. A preflight check caps interactive work at 120 estimated model fits,
500 encoded features, and 3,000 rows for KNN-based comparisons. These limits
protect a shared process; the research CLI remains available for larger
controlled runs. The UI must show the estimate and the reason if a run is
rejected.

1. Both tasks run through the same auditable comparison interface.
2. A wine classification run succeeds with all six observed rating classes.
3. Existing student and energy regression runs and tests remain valid.
4. Invalid targets, unsupported model/task pairs, impossible splits, and
   invalid feature-role overrides produce clear errors. Users still need to
   exclude domain-specific target proxies themselves.
5. Recommendation uses training-only validation; outer held-out scores are
   reported without being used for selection.
