# DataSentry AI

**Detecting unreliable data before machine learning**

DataSentry is a Python and Streamlit application for checking a tabular CSV and measuring whether cleaning improves prediction. It reports missing cells, exact duplicate rows, possible numeric outliers, and conservative text-pattern variants. It compares cleaning strategies on matched train/test splits, with synthetic damage applied only to training features. The same untouched held-out rows score every strategy in a condition.

## Research paper

[Read the submitted DataSentry AI research paper (PDF)](paper/DataSentry_AI_Research_Paper.pdf) · [Paper source and replication guide](paper/README.md)

The paper reports wine quality as a regression experiment with RMSE. The current app treats the six wine ratings as classification labels and reports macro F1.

## Screenshots

**Dataset preview and task setup.** The student preset selects `G3` as the regression target and excludes columns unavailable for early prediction.

![DataSentry student dataset preview with the G3 regression target and feature exclusions selected](docs/screenshots/data-quality.jpg)

**Cleaning comparison.** The chart compares held-out macro F1 for four cleaning strategies under synthetic numeric extremes in the red wine example.

![DataSentry chart of wine classification macro F1 versus the percentage of training cells changed](docs/screenshots/cleaning-comparison.jpg)

**Wine classification results.** Per-class support and the confusion matrix show which ratings the classifier predicted and where it missed rare ratings.

![DataSentry wine classification scores, support for six ratings, and a confusion matrix showing no predictions of rating 8](docs/screenshots/wine-classification.jpg)

## Run locally in VS Code

Use Python 3.11 or newer. Open this repository in VS Code (`code .`), open its terminal, and run from the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Select `.venv\Scripts\python.exe` as the VS Code Python interpreter. Open the local address printed by Streamlit, usually `http://localhost:8501`. Run the checks with `.\.venv\Scripts\python.exe -m pytest -q`.

## Choose an example or upload a CSV

| Example | Task and target | Preset feature decisions |
| --- | --- | --- |
| Student grades | Regression: final Portuguese-course grade `G3` | Exclude `G1`, `G2`, and total `absences` for an early prediction. |
| Red wine quality | Six-class classification: ordered ratings `3`–`8` | Use all 11 physicochemical predictors; show ordinal rating error as a supplementary measure. |
| Building heating load | Regression: `heating_load` | Treat orientation `X6` and glazing distribution `X8` as categorical codes. The other response, cooling load, is absent from this project CSV. |

The bundled datasets and their UCI sources are described in [data/README.md](data/README.md). For your own dataset, upload a UTF-8 CSV, confirm the target and whether it represents a number to predict or a class to identify, and exclude ID columns or features that would not be available when a real prediction is made. Mark numeric codes as categorical when their numbers are labels rather than quantities. DataSentry cannot automatically know every source of target leakage.

The app accepts comma, semicolon, tab, and pipe separators and offers automatic delimiter detection. Its interactive upload limits are 20 MiB, 20,000 rows, and 100 columns. It also checks the estimated fit count, encoded feature count, and KNN workload before a run. The command-line research runner is separate from these interactive limits.

## Read the workflow

1. **Data quality:** inspect the table preview, missing values, duplicates, potential IQR outliers, and text variants. A flag asks for review; it does not prove a value is wrong. Download the quality profile as JSON if needed.
2. **Configure comparison:** select corruption type and affected training-cell percentage, cleaning strategies, models, and the number of repeated grouped splits. The app estimates the work before running it.
3. **Compare cleaning:** median/mode is the fixed reference; KNN fills missing numeric cells from similar training rows; IQR clips numeric extremes using training-derived bounds. The frozen `adaptive` rule uses training features, while `validated` chooses among median/mode, IQR, and KNN using three grouped folds within the outer training partition. Optional duplicate removal and categorical text normalization are separate exploratory arms.
4. **Inspect results:** a positive “improvement vs median/mode” favors the alternative on the *same* model, split, and corruption mask. Inspect individual runs and download the run records as CSV.

Regression uses Ridge, random forest, and a small neural MLP, with an optional median-only dummy reference. **RMSE** and **MAE** measure numeric prediction error (lower is better); **R²** compares the fit with a constant prediction. Classification uses logistic regression, random forest, and an MLP, with an optional most-frequent-class reference. **Macro F1** is the primary classification comparison (higher is better); balanced accuracy, accuracy, weighted F1, class support, and a confusion matrix show more detail. For ordered numeric ratings, ordinal MAE reports the average rating points missed. Rare wine ratings mean ordinary accuracy alone can be misleading.

The `validated` recipe is chosen without the outer test rows, but it can still perform worse on those rows. Numeric errors and class scores have different units and must not be pooled.

## Reproduce project runs from the terminal

`--quick` runs one seed and a compact grid. Remove it to run five seeds, three corruption mechanisms, four levels, four cleaning strategies, and three predictive models. Each full dataset grid yields 720 run records; the three datasets have different tasks and metrics.

```powershell
.\.venv\Scripts\python.exe experiments\run_study.py data\student-por.csv --target G3 --drop G1 G2 absences --quick --output results\student_project.csv
.\.venv\Scripts\python.exe experiments\run_study.py data\winequality-red.csv --target quality --task classification --ordinal --quick --output results\wine_project.csv
.\.venv\Scripts\python.exe experiments\run_study.py data\energy-heating.csv --target heating_load --categorical X6 X8 --quick --output results\energy_project.csv
```

Use `--strategies median validated` to evaluate training-validation selection, or choose factors with `--seeds`, `--mechanisms`, `--levels`, `--strategies`, and `--models`. Each output CSV gets a JSON manifest containing its input hash and configuration.

The measured five-seed project grids and their audit manifests are in [benchmarks/README.md](benchmarks/README.md). These include the wine classification run and the energy run with categorical design codes.

## Scope and privacy

The app currently supports one target and supervised tabular regression or classification. Its synthetic missingness and extreme values test controlled training-data damage; naturally missing or unusual values may have other causes. Repeated rows can be legitimate. The energy table is simulated, and rare wine classes make individual split results less stable. The neural models use a fixed training budget and may report convergence warnings, recorded per run.

In the stored clean wine benchmark, no classifier predicted the rare rating 8, and every wine MLP fit reached its 250-iteration limit. The project reports these limits through macro F1, class support, confusion matrices, and warning records; it does not claim accurate recognition of every rating.

An uploaded CSV is processed by the **Streamlit server running the app**. Run it locally for sensitive data; a public deployment needs an explicit hosting and retention policy before users are asked to upload private records. The app does not currently provide accounts, permanent dataset storage, or a trained-model download. Backend details and limits are in [docs/BACKEND_CONTRACT.md](docs/BACKEND_CONTRACT.md).

## Team

- Tilaksinh Chauhan (23000740)
- Kavya Jariwala (23000543)
- Bhargav Panchal (23000502)
- Om Nathani (23000883)

## License

The software is under the MIT License; see [LICENSE](LICENSE). The notice credits all four team members. Bundled datasets retain their original UCI licenses and attribution, listed in [data/README.md](data/README.md).
