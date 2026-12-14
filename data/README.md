# Expected input files

Patient data is **not** part of this repository. Put your own copies of the tables below under
`./data/` (the directory is git-ignored) and keep the file names and the target column names.
Each notebook names its file(s) in its config cell (`DATA_FILE`, or `BUNDANG_FILE` / `HALLYM_FILE`
for PSCI); set `CFL_DATA_DIR` to read them from another folder.

| File | Used by | Target column | Shape in our cohort |
|---|---|---|---|
| `DB_CAD_hallymsev.xlsx` | `cad/any_cad`, `cad/obs_cad`, `cad/cad_level` | `any_cad` / `obs_cad` / `cad_level` | 1,601 rows × 48 cols |
| `DB_PAOD_hallym.xlsx` | `paod/paod_train.ipynb`, `paod/PAOD_train_and_infer.ipynb` | `paod` | 2,426 rows × 43 cols |
| `PSCI_Bundang_Stroke_VCI.xlsx` | `psci/` | `PSCI_raw` | 666 rows, 39 features after cleaning |
| `PSCI_Hallym_Stroke_VCI.xlsx` | `psci/` | `PSCI_raw` | 1,285 rows, 39 features after cleaning |
| `Poor_3m_dataset.csv` | `stroke_prognosis/poor_3m` | `PoorOutcome` (+ `hospital`) | 2 × 48 cols, two sites |
| `Poor_1y_dataset.csv` | `stroke_prognosis/poor_1y` | `Poor_1y` (+ `hospital`) | 2 × 48 cols, two sites |

## What the code expects

- **One row per patient, one column per variable.** Identifiers and dates (`고유번호`, `on_d`), lesion-location
  codes and the other outcome columns are dropped explicitly in each notebook, so the input must
  still carry those column names.
- **Missing values** are coded as blank, `?`, `999`/`9999`, or height/weight `0`. The CAD and PAOD
  pipelines handle these in the notebook (`?` → numeric coercion, `ht`/`wt` = 0 dropped); the PSCI
  and stroke pipelines use `dropna` after numeric coercion or median imputation.
- **Binary labels** must be 0/1; the CAD level label is 0/1/2. `hospital` in the stroke CSVs is the
  site code used for the two-client split.
- **Column order does not matter** for the notebooks (features are selected by name), but the
  number of features fixes the first layer of the network. The notebooks read the width from the
  data (`in_dim`), so a table with extra columns will run — with a different model.

## Why this file exists

The columns of a hospital table are themselves sensitive: they reveal which measurements a
department records and how outcomes are coded. This page therefore lists only what a reader needs
to substitute equivalent data, and no distributional statistics of the published cohorts beyond
row counts.
