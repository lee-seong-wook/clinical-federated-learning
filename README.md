# Clinical Federated Learning for Vascular and Stroke Prediction

Experiment code for comparing **privacy-preserving federated learning** against a **centralized
baseline** on multi-hospital tabular clinical data — coronary artery disease (CAD), peripheral
arterial disease (PAOD), post-stroke cognitive impairment (PSCI), and functional outcome after
stroke. Hallym University Medical AI Collaboration, 2025–2026.

No patient data and no model checkpoints are included in this repository (see
[Data availability](#data-availability)).

## Overview

Hospital electronic health records cannot simply be pooled. In a multi-center study the records
of one institution may not leave that institution without IRB approval and a data-sharing
agreement, so the usual answer — copy every table to one server and train there — is either
forbidden or takes longer than the study. Three concrete problems follow:

1. **Data silos.** Each hospital holds a slice of the cohort, and the slice cannot be moved. A
   model trained at one site sees only that site's patients and its own coding conventions.
2. **Non-IID labels and features.** Sites differ in disease prevalence, referral path, measurement
   practice and missingness, so the local objectives are not the same as the global one.
3. **Severe class imbalance.** The clinical endpoints are rare: PAOD has 190 positives in about
   2,420 records (7.8%), and the PSCI and functional-outcome labels are similarly skewed. Accuracy
   and even AUROC hide this.

The question this project asks is narrow and practical: **when the data cannot move, how much
predictive performance is actually lost?** The answer decides whether a hospital consortium can
keep its records in place and still train jointly useful risk models.

## Approach

- **Same model, same protocol, two training regimes.** Every task is trained (a) centrally on the
  pooled cohort, as the upper bound that ignores privacy, and (b) federated with **FedAvg**
  (McMahan et al., 2017), where each client trains locally for one epoch per round and only model
  weights leave the site. Architecture, optimizer, learning rate grid, seed, split and test set
  are held fixed between the two, so the difference is attributable to federation.
- **Weighted aggregation for unequal sites.** For the two-site cohorts the sample-size weighted
  variant (`Σ nₖ/n · wₖ`) is compared with the plain average, because a 3,000-patient hospital and
  a 1,500-patient hospital should not contribute equally to the global weights.
- **Preprocessing as part of the protocol.** Body-mass index derived from height and weight,
  non-positive heights and weights dropped, `?` coded as missing, missing-value handling compared
  as **drop-NA** versus **median imputation**, collinear features screened out by variance
  inflation factor before modelling (stroke prognosis), then `StandardScaler`.
- **Imbalance-aware reporting.** AUROC, sensitivity, specificity, accuracy and confusion matrices at
  a fixed 0.5 threshold; `pos_weight` in the loss for PSCI. Below, sensitivity and specificity are
  read together, because accuracy alone rewards the majority class.
- **Models.** A small MLP (two hidden layers, 64 units) with LayerNorm (CAD, PAOD) or BatchNorm
  (PSCI) and dropout 0.3/0.5, `BCEWithLogitsLoss` (binary) or cross-entropy (CAD level).
- **Explainability.** SHAP summary plots for the central and federated PAOD and PSCI models, as a
  sanity check that the federated model learned clinically sensible features rather than an
  artifact of the split.

## Tasks

| Task | Directory | Cohort | Clients | Label | Features |
|---|---|---|---|---|---|
| Any CAD | `cad/any_cad` | 1,601 patients | 10 IID clients | `any_cad` | 47 |
| Obstructive CAD | `cad/obs_cad` | 1,601 patients | 10 IID clients | `obs_cad` | 47 |
| CAD level (3 classes) | `cad/cad_level` | 1,601 patients (589 / 584 / 428) | 10 IID clients | `cad_level` | 47 |
| PAOD | `paod` | 2,426 patients (190 positive, 7.8%) | 10 IID clients | `paod` | 42 |
| PSCI | `psci` | 2 sites: 666 + 1,285 patients | 2 sites | `PSCI_raw` | 39 |
| Stroke outcome, 3 months | `stroke_prognosis/poor_3m` | 2 sites: 1,483 + 3,413 | 2 sites | `PoorOutcome` | 47 |
| Stroke outcome, 1 year | `stroke_prognosis/poor_1y` | 2 sites: 1,270 + 3,046 | 2 sites | `PoorOutcome` | 47 |

IID clients for the single-cohort tasks are formed by shuffling the training split and cutting it
into ten equal parts; the two-site tasks keep each hospital as one client, which is the
site-heterogeneous setting the project is about.

## Results

### Held-out test protocol

Preprocessing statistics are fitted on the training split only, a validation split is used for
monitoring, and the numbers below are on a test split never seen during training (PAOD and PSCI:
200 global rounds; stroke: 2,000 rounds).

| Task | Centralized AUROC | Federated AUROC | Note |
|---|---|---|---|
| PAOD | **0.6568** | 0.6140 | FedAvg, 10 IID clients |
| PSCI | 0.7667 | **0.7675** | FedAvg, 2 sites |
| Stroke, poor outcome @3m | 0.8640 | **0.8677** | FedAvg, 2 sites |
| Stroke, poor outcome @3m | 0.8608 | 0.8590 | weighted FedAvg, 2 sites (weights from the 1-year cohort; see notes) |
| Stroke, poor outcome @1y | 0.8942 | 0.9199 | not FedAvg as run, test rows overlap training; see notes |

Full metrics at threshold 0.5:

| Task | Model | AUROC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|
| PAOD | Centralized | 0.6568 | 0.7428 | 0.3947 | 0.7723 |
| PAOD | FedAvg | 0.6140 | 0.7963 | 0.2368 | 0.8437 |
| PSCI | Centralized | 0.7667 | 0.7263 | 0.4715 | 0.8433 |
| PSCI | FedAvg | 0.7675 | 0.7315 | 0.4065 | 0.8806 |

### Early IID sweep (1,000 rounds)

The first pass over the CAD and PAOD cohorts ran 1,000 global rounds with 10 IID clients. In these
runs the imputer and scaler were fitted on the pooled dataset before the split — a shortcut the
notebooks flag in place — so the AUROC values are optimistic and are **not** comparable with the
held-out table above. They are kept because they are the runs whose curves and CSVs are in this
repository (`*/results/*_result_data.csv`, one row per round).

| Task | Centralized AUROC | FedAvg AUROC |
|---|---|---|
| Any CAD | 0.9799 | 0.9788 |
| Obstructive CAD | 0.9295 | 0.9359 |
| CAD level (3-class) | 0.9985 | 0.9956 |
| PAOD | 0.9771 | 0.9508 |

The PAOD sweep also keeps the ankle-brachial index (`abi_rt`, `abi_lt`), the measurement PAOD is
diagnosed from, as input features; the held-out PAOD notebook removes them.

### What the comparison shows

- **Federation is close to free when the sites are real and the endpoint is hard.** On the two-site
  PSCI cohort FedAvg ends 0.0008 AUROC above the pooled model, with higher specificity
  (0.881 vs 0.843) at slightly higher accuracy. On 3-month functional outcome after stroke, FedAvg is
  level with centralized training. The 1-year figure (+0.026 AUROC) does not support this claim:
  that run did not train a federated model as intended (see *Notes on the record*).
- **The PAOD gap is a decision-threshold story, not a capacity story.** At 7.8% positives, the
  federated model stays conservative at 0.5: accuracy 0.796 and specificity 0.844 (versus 0.743 and
  0.772 centralized) but sensitivity drops to 0.237 (versus 0.395). Reporting AUROC alone would have
  hidden that trade-off.
- **Aggregation weight matters when site sizes differ by 2×.** Plain averaging and sample-size
  weighting move 3-month outcome AUROC by ~0.009 in opposite directions relative to centralized
  training, which is the same order as the federated–central gap itself.
- **One split is not a result.** Every number here comes from a single stratified split; no repeated
  seeds or cross-validation, so differences below ~0.01 AUROC should be read as ties.

## Figures

PSCI, pooled test set (from the 1,000-round early-stopping run, hence different from the table
values above):

![PSCI ROC curve comparison](psci/results/roc_curve_comparison.png)

![PSCI confusion matrices](psci/results/confusion_matrices.png)

![PSCI metrics comparison](psci/results/metrics_comparison_bar.png)

PAOD, 1,000-round IID sweep — AUROC per round (left) and class distribution (right):

![PAOD training curves and class distribution](paod/results/paod_result_combined.png)

Any CAD, 1,000-round IID sweep:

![Any CAD training curves and class distribution](cad/any_cad/results/any_cad_result_combined.png)

Stroke functional outcome, AUROC and loss per round for the federated, pooled and per-site models:

![3-month poor outcome, FedAvg](stroke_prognosis/poor_3m/Poor_3m_fed_auc.png)

![1-year poor outcome, weighted FedAvg as run (see notes)](stroke_prognosis/poor_1y/Poor_1y_w_fed_auc.png)

## Repository layout

```
fl_common/    shared code used by every notebook and script
  data.py         per-cohort cleaning, splits, imputation/scaling, loaders
  models.py       the two-hidden-layer MLP (LayerNorm or BatchNorm, logits or sigmoid head)
  federated.py    IID client splits, local training, FedAvg (plain or weighted)
  metrics.py      AUROC / accuracy / sensitivity / specificity at a fixed threshold
  checkpoints.py  save, reload, random-sample inference
  plots.py        training curves, SHAP summaries
  paths.py, runtime.py   data/output folders, seeding, device, round counts
cad/
  any_cad/    any_cad_train.ipynb        + results/any_cad_result_{combined.png,data.csv}
  obs_cad/    obs_cad_train.ipynb        + results/obs_cad_result_{combined.png,data.csv}
  cad_level/  cad_level_train.ipynb      + results/cad_level_result_{combined.png,data.csv}
paod/
  paod_train.ipynb                1,000-round IID sweep
  PAOD_train_and_infer.ipynb      200-round train/val/test version with SHAP
  results/paod_result_{combined.png,data.csv}, paod_shap_{beeswarm,bar}_central.png
psci/
  psci_train.py                   early-stopping run, weighted FedAvg
  visualize_models.py             ROC / confusion matrix / metric bars from saved checkpoints
  psci_train_and_infer.ipynb      200-round train/val/test version with SHAP
  results/{roc_curve_comparison,confusion_matrices,metrics_comparison_bar}.png,
          psci_shap_{beeswarm,bar}_central.png
stroke_prognosis/
  poor_3m/  Poor_3m_fed_avg.ipynb, Poor_3m_fed_w_avg.ipynb  + AUROC/loss curves
  poor_1y/  Poor_1y_fed_w_avg.ipynb                          + AUROC/loss curves
data/       expected input files (not tracked; see data/README.md)
```

Each notebook holds only what is specific to its task: the config, the training loops and the
order in which models are built and trained. Everything they share (cleaning, splits, the model,
FedAvg, metrics, checkpoints, plots) lives in `fl_common/`, so a fix there reaches every task.
Notebooks are stored without outputs; the reported numbers are in the tables above and the figures
and per-round CSVs in each task's `results/` folder.

## Data availability

The cohorts are hospital records. They include patient identifiers, admission dates, imaging
reports and outcome codes, and they are covered by the collaborating hospitals' IRB approvals and
data-sharing agreements. **No patient-level data is published here** — not as `.xlsx`, not as
`.csv`, not in notebook outputs. Model checkpoints (`.pth`) are likewise excluded.

To run the code on your own data, put the files listed in [`data/README.md`](data/README.md) under
`./data/` and keep the column names, or point `CFL_DATA_DIR` at the folder that holds them. Each
notebook names its input file(s) in its config cell.

## Running the code

```bash
pip install -e ".[notebooks]"      # installs fl_common and the dependencies
# place your tables in ./data (see data/README.md)
jupyter notebook cad/any_cad/any_cad_train.ipynb
python psci/psci_train.py          # then psci/visualize_models.py for the figures
```

A CUDA device is used when available and CPU works otherwise. Checkpoints and figures go to
`saved_models/<task>/` (ignored by git; `CFL_SAVE_DIR` moves it). Earlier files are never
overwritten: a second run writes `…_v2`.

For a quick end-to-end check, `CFL_MAX_ROUNDS=2` caps every epoch and round count. Every notebook
and script was run this way on randomly generated tables with the expected columns after the
code was reorganised into `fl_common/`; the real cohorts were not re-run.

## Notes on the record

- The code was reorganised after the runs: duplicated helpers moved into `fl_common/` and the
  notebooks were stripped of outputs. The protocol of every run is kept as it was, including its
  quirks (pre-split imputation in the early sweeps, the hard-coded `pos_weight` for PAOD, the
  stroke notebooks' Sigmoid head and site weights). The aggregation code was checked numerically
  against each original version; the full pipelines were checked only on synthetic data, and the
  stroke notebooks now set a seed where the originals did not, so a re-run will not repeat the
  reported numbers digit for digit. The SHAP figures that existed only as notebook output were
  saved to `results/`.
- The stroke-prognosis notebooks evaluate on the pooled test set at every round and report both the
  final-round and best-round values; the best-round numbers are optimistic because the test set was
  watched.
- **The 1-year stroke run is not a valid FedAvg result.** Found while reorganising the code, and
  kept unchanged in `Poor_1y_fed_w_avg.ipynb` so the reported number stays tied to it:
  (1) both clients update the *same* model object one after the other, so the two "client" weight
  sets are the same tensors and the plain average is a no-op, which makes this sequential training
  across the sites; (2) the weighted variant also divided by the number of clients, which with those
  identical tensors halves every weight and BatchNorm statistic each round; (3) the pooled test set
  was drawn from the whole table separately from the site splits, so some test rows are in the
  clients' training data. The 0.9199 should not be read as federated performance; re-running it as
  real FedAvg on the site test splits is the next step.
- The 3-month weighted run hard-codes the 1-year cohort's site sizes (1,270 / 3,046) instead of its
  own (1,483 / 3,413), i.e. weights of 0.294 / 0.706 instead of 0.303 / 0.697. The effect is small
  but the label "sample-size weighted" is approximate.
- In `stroke_prognosis/poor_3m/Poor_3m_fed_loss.png` the Chuncheon and Hallym curve labels are
  swapped; the notebook now labels them correctly.
- Only the sample-size weighted 1-year run is published. The unweighted 1-year variant in the
  archive turned out to be an unmodified copy of the 3-month experiment (same CSV, same figures),
  so it is omitted rather than presented as a separate result.
- In the original run of `paod/PAOD_train_and_infer.ipynb` the checkpoint-reload cell reported
  unexpected keys (`net.2.*`, `net.6.*`). The cause was SHAP: its DeepExplainer attaches tensors to
  the ReLU layers of the model it explains, and the model was saved after SHAP had run. SHAP now
  works on a copy, so the saved checkpoint reloads cleanly. The TEST numbers were computed in-run,
  before SHAP and saving, and are unaffected.
- These experiments established feasibility, not a deployable model: single split, no external
  validation, two of the tasks use IID client splits that are more benign than real site
  heterogeneity. The next step is site-level splits for the single-cohort tasks, repeated splits,
  and calibration.

## Contact

Hallym University Medical AI Collaboration · [@lee-seong-wook](https://github.com/lee-seong-wook)
