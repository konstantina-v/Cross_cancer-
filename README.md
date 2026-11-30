# Early metastasis prediction from electronic health records

This repository contains the code to predict metastasis from longitudinal
electronic health records, and to test whether models trained on common
cancers transfer to rarer ones.

The pipeline turns raw, de-identified electronic health records into one
dataset per cancer cohort, with one row per patient. It pools four common
cancers into a **source** cohort, trains and evaluates models on it, and keeps
final source models for transfer to three **target** cohorts.

**Prediction task.** For each patient, the models predict whether a metastasis
diagnosis (ICD-10 C77–C79) will be recorded. They use only data from the six
months M7–M2 before a reference date. The month just before the reference
date (M1) is left out as a prediction gap.

---

## Contents

```
.
├── config.yaml                  model and evaluation settings (single source of truth)
├── requirements.txt
├── slurm-run-cpu.sh             example Slurm job script (one step per job)
├── slurm-run-analyses.sh        Slurm job running all analyses after training, in order
├── run_pipeline.sh              submits every step as a chain of Slurm jobs
└── src/
    ├── common/                  code shared by all steps
    │   ├── pipeline_common.py   paths, cohorts, time window, helpers, config loader
    │   ├── evaluation.py        metrics, confidence intervals, results table
    │   ├── evaluate_predictions.py  recompute results from saved predictions
    │   └── text_cleaning.py     sentence censoring and date removal for the notes
    ├── preprocessing/           from raw records to model-ready data
    │   ├── filtering_pipeline.py    steps 1–3
    │   ├── feature_pipeline.py      steps 4–6
    │   ├── source_cv_pipeline.py    step 7
    │   ├── text_censoring.py        censoring of the clinical notes
    │   └── target_preparation.py    target halves and source-aligned target data
    ├── source_training/         models trained on the source cohort
    │   ├── tabular_models.py        LR, XGBoost, DNN
    │   ├── timeseries_models.py     ROCKET + LR, KNN, GRU
    │   ├── tfidf_rf.py              TF-IDF + Random Forest
    │   ├── swedeclinbert.py         SweDeClin-BERT + GRU
    │   └── early_fusion.py          early fusion: LR, XGBoost, DNN (final models only)
    ├── target_strategies/       use of the target cohorts
    │   ├── source_models.py         loads final source models, builds target inputs
    │   ├── direct_transfer.py       source models applied unchanged to the targets
    │   ├── fine_tuning.py           source models adapted to each target cohort
    │   └── cohort_only.py           models trained on the target cohort only
    ├── fusion/
    │   └── late_fusion.py           mean of the best model per data type
    └── analysis/
        ├── strategy_comparison.py   paired bootstrap differences between strategies
        ├── nemenyi.py               Friedman + Nemenyi tests, critical difference diagrams
        ├── shap_early_fusion.py     SHAP explanation of the best model per cohort
        ├── table_one.py             patient characteristics per cohort (tableone)
        ├── results_tables.py        supplementary results tables with confidence intervals
        └── figures.py               figures of the target results
```

---

## Pipeline overview

```
corpus + demographics
        │
        ▼
Step 1  Split the corpus into one file per cancer cohort            → data/interim/cancer_cohorts/
Step 2  Set the reference date and keep the 7 months before it     → data/interim/event_windows_7_months/
Step 3  One cohort per patient + eligibility filters                → data/interim/eligible_cohorts/
Step 4  Patient-level features from months M7–M2                    → data/interim/feature_datasets/
Step 5  Gender check (safety check)                                 → data/interim/feature_datasets/gender_cleaned/
Step 6  Remove missing age, encode age and gender                   → data/processed/model_ready_datasets/
Step 7  Pool breast/colon/lung/prostate, 5 CV folds, lab imputation → data/processed/source_cross_validation/
        Text censoring of the notes                                 → data/interim/censored_notes/
        Target halves and source-aligned target data               → data/processed/target_cohorts/
        │
        ▼
Source models   5-fold cross-validation + final model per model type → data/predictions/, models/source/, reports/
                (early fusion: final model only)
        │
        ▼
Target strategies   direct transfer, fine-tuning, cohort-only        → data/predictions/, models/fine_tuned/, reports/
        │
        ▼
Late fusion         mean of the best model per data type             → data/predictions/late_fusion/, reports/
        │
        ▼
Strategy comparison paired bootstrap differences vs cohort-only     → reports/strategy_comparison/
Friedman + Nemenyi  rank tests of models and strategies              → reports/nemenyi/
SHAP                explanation of the best model per cohort         → reports/shap/
Table 1, figures    patient characteristics, result figures          → reports/tables/, reports/figures/
```

---

## Part 1: Preprocessing

### Step 1: cancer cohorts
Patients with a diagnosis (event type `D`) starting with one of the cancer
codes below are written to that cohort's file, together with their age and
gender. At this point a patient can still be in more than one cohort.

| Cohort | ICD-10 | Role | Cohort | ICD-10 | Role |
|---|---|---|---|---|---|
| breast | C50 | source | melanoma | C43 | target |
| colon | C18 | source | pancreas | C25 | target |
| lung | C34 | source | soft_tissue | C49 | target |
| prostate | C61 | source | | | |

### Step 2: reference date and 7-month window
- **Outcome `y`:** 1 if the patient has any C77–C79 diagnosis, otherwise 0.
- **Reference date:** the date of the first C77–C79 diagnosis if `y = 1`;
  otherwise the date of the patient's last recorded event.
- **Window:** the 7 months before the reference date, split into calendar
  months M7 (oldest) to M1 (most recent). M7–M2 are used as features; M1 is
  excluded. Events on or after the reference date are never used.
- **Eligibility:** the latest recorded event must be at least 7 months after
  the first primary-cancer diagnosis, and the patient must have at least one
  event in the window.
- **Age at reference** = calendar year of the reference date − birth year.
  Values outside 0–120 are treated as missing.

### Step 3: one cohort per patient and eligibility filters
1. Patients with more than one cancer are assigned to the cohort of their
   **earliest** primary-cancer diagnosis. If two diagnoses share a date, the
   cohort that comes first in `COHORTS` wins.
2. Patients with missing or invalid age, or gender other than `M`, `K` or `O`,
   are excluded. Prostate keeps only `M`.
3. Patients must have **all four data types** in M7–M2, each with at least
   one usable event:
   - `M` medication: a valid ATC code
   - `L` laboratory: a valid test code and a numeric value
   - `D` diagnosis: a valid ICD-10 code
   - `T` clinical text: a non-empty note
4. **Leakage check:** the pipeline stops if any C77–C79 diagnosis appears in
   M7–M2.

Every excluded patient is listed with the reason in
`{cohort}_excluded_patients.csv`.

### Step 4: patient-level features (months M7–M2)
| Feature group | Columns | Definition |
|---|---|---|
| Diagnoses | `comorbidity_<code>` | 0/1 per diagnosis. Non-cancer codes are shortened to 3 characters (I10.1 → I10); cancer codes (C00–C97, D00–D49) keep one decimal (C50.12 → C50.1) |
| Medications | `M7_med_<ATC>` … `M2_med_<ATC>` | Number of prescriptions per month per ATC pharmacological subgroup (N02BE01 → N02B). Every subgroup has all six months |
| Laboratory | `lab_<test>_mean`, `_last`, `_count` | Mean, most recent value and number of numeric results per test. Censored values keep the limit ("<0,05" → 0.05). Mean and last stay **missing** when a test was not done; count is 0 |
| Clinical text | `clinical_text_M7_to_M2` | The 20 most recent non-blank notes, oldest first, joined into one document |

The same 20 notes are also saved with one row per note in
`{cohort}_clinical_note_sequences_M7_to_M2.csv`. The text models read the
censored version of this file (see [Text censoring](#text-censoring)).

### Step 5: gender check
Keeps `M`, `K` and `O` (only `M` for prostate). Step 3 already applies this
rule, so normally nobody is removed here; a warning is logged if anyone is.

### Step 6: age and gender encoding
Patients with missing age are removed. Age becomes `age_youth` (< 25),
`age_adult` (25–64) and `age_senior` (> 64). Gender becomes `gender_M`,
`gender_K` and `gender_O`.

### Step 7: pooled source cohort and cross-validation
Breast, colon, lung and prostate form one **source** population.

1. **Shared feature set:**
   - diagnoses and medications: union over the four cohorts; a feature that
     never occurs in a cohort is 0 for its patients
   - laboratory tests: only tests with mean, last value and count in **all
     four** cohorts
2. **Folds:** every patient gets one of 5 folds (`cv_fold` 0–4), stratified
   jointly by cohort and outcome (seed 42). Rows are sorted by cohort and `pid`
   before splitting, so the folds are identical on every run.
3. **Lab imputation per fold:** missing lab mean and last values are filled
   with the **median of the training patients** of that fold, and the same
   medians are applied unchanged to the validation patients.
4. **Final source dataset:** imputed with medians from all source patients,
   for training the final source models used in direct transfer and
   fine-tuning. It must not be used to estimate performance.

Clinical text is not in these files. Text models use the same folds through
`big_four_patient_cv_folds.csv`, so every model is evaluated on exactly the
same patients.

### Text censoring
Sentences that state the outcome or the tumour stage would let a text model
read the answer instead of predicting it. Before any text model is trained,
`text_censoring.py` removes from the notes of all seven cohorts every sentence
that matches a pattern in `config.yaml` (`text_censoring.sentence_patterns`):

| Pattern | Removes sentences with |
|---|---|
| `(\s[tnmTNM]\d\|(?i:metastas))` | a TNM stage such as " T2", " N1", " M1" (case as written), or a word containing "metastas" in any case |
| `(?i)\bmet\b` | the abbreviation "met", in any case |

- A sentence ends at `.`, `!` or `?` followed by whitespace, or at a line break.
- The 20 notes selected in step 4 are not re-selected; censoring only shortens
  them. A note left empty is dropped.
- A patient whose notes are all emptied keeps one empty note, so the patient
  population of the text models matches that of the other models.
- `reports/text_censoring_summary.csv` reports, per cohort, the sentences and
  notes removed and the patients left without text.

### Target preparation
`target_preparation.py` prepares the three target cohorts once, so every
target strategy and every model uses the same patients, halves and features.

1. **Halves:** each target cohort is split 50/50 into half 0 and half 1,
   stratified by outcome (`train_test_split`, seed 42; rows sorted by `pid`
   first, so the halves are identical on every run). Fine-tuning and
   cohort-only training train on one half and evaluate on the other; direct
   transfer evaluates on both.
2. **Source-aligned target data** (for direct transfer and fine-tuning): the
   target features are put into exactly the source feature set of step 7, in
   the same order, using source-derived rules only:
   - diagnoses, medications, lab counts, age and gender absent from a target
     cohort are 0
   - missing lab mean and last values (including tests never done in a target
     cohort) are filled with the medians of all source patients
   - target features that do not exist in the source are dropped

   `target_feature_alignment.csv` reports, per cohort, how many source
   features were absent. Cohort-only training does not use this file; it
   prepares the target data from its own training half.

---

## Part 2: Source models

Every model is trained in two parts:

1. **5-fold cross-validation** on the source cohort with the folds of step 7:
   trained on four folds, the model predicts the fifth, for every fold. Every
   patient therefore gets exactly one held-out prediction. These predictions
   are used to estimate performance.
2. **Final source model**, trained once on all source patients with the same
   settings. It is never used to estimate source performance; it is the
   starting point for direct transfer and fine-tuning.

All settings come from `config.yaml` (no hyperparameter search). Every model
is trained with seed 42, set again before each model, so each model can be
reproduced on its own.

| Script | Models (`model` in the results) | Input |
|---|---|---|
| `tabular_models.py` | `tabular_lr`, `tabular_xgboost`, `tabular_dnn` | age group, gender, diagnoses, lab mean/last/count |
| `timeseries_models.py` | `rocket_lr`, `knn`, `timeseries_gru` | monthly medication counts M7–M2, shape (patients, 6 months, ATC subgroups) |
| `tfidf_rf.py` | `tfidf_rf` | censored notes, joined per patient |
| `swedeclinbert.py` | `swedeclinbert_gru` | censored notes, one embedding per note |
| `early_fusion.py` | `early_fusion_lr`, `early_fusion_xgboost`, `early_fusion_dnn` | structured features + TF-IDF of the censored notes |

### Tabular models
- **LR**: logistic regression; lab mean/last/count standardised (scaler
  fitted on the training data only), 0/1 features unchanged.
- **XGBoost**: gradient-boosted trees on the unscaled features.
- **DNN**: feed-forward network (Linear → LayerNorm → ReLU → Dropout blocks),
  same scaling as LR.

### Medication time-series models
- **ROCKET + LR**: random convolutional kernels summarise each sequence; the
  summary features are standardised and classified by logistic regression.
- **KNN**: k-nearest neighbours on the flattened 6-month sequence.
- **GRU**: a recurrent network reads the six months in order.

For KNN and the GRU, medication counts are divided by their standard deviation
without centring, so a count of zero ("not recorded") stays zero. The GRU uses
one scale per ATC subgroup, shared by all six months; its scaler is saved with
the final model and reused unchanged on the target cohorts.

### Text models
- **TF-IDF + Random Forest**: each patient's censored notes are joined,
  oldest first, into one document. Before tokenisation, four-digit years
  (1900–2099) and full dates (for example 2014-03-12, 12/03/2014, 20140312)
  are removed, so they never enter the TF-IDF vocabulary. TF-IDF is fitted on
  the training patients only. The final model's most important words are
  written to `reports/tfidf_rf/`.
- **SweDeClin-BERT + GRU**: the frozen SweDeClin-BERT model encodes each
  censored note into one vector (the `[CLS]` embedding of its first 256
  tokens). A GRU reads each patient's sequence of up to 20 note vectors; only
  the GRU and the classifier are trained. Needs a GPU.

### Early fusion
Each patient is one feature vector made of two blocks joined side by side: all
structured features of step 7 (age group, gender, diagnoses, the flattened
monthly medication counts M7–M2, lab mean/last/count) and the TF-IDF of the
censored notes, with years and full dates removed (the same TF-IDF settings as
TF-IDF + Random Forest). The structured block uses exactly the step 7 features,
so laboratory tests are the intersection over the four source cohorts, as for
the tabular models.

- **LR**: logistic regression on the scaled vector.
- **XGBoost**: gradient-boosted trees on the unscaled vector.
- **DNN**: feed-forward network (LayerNorm blocks) on the scaled vector.

Scaling divides each feature by its standard deviation without centring, so
zeros stay zero and the TF-IDF block stays sparse. Only **final models** are
trained, on all source patients; early fusion has no source cross-validation.
The TF-IDF vocabulary, the scaler and the structured feature list are fitted
on the source and saved with the models, so target patients are transformed
with source rules only.

### Class balance
All models except KNN give both outcome classes equal weight in training:
logistic regression and Random Forest through `class_weight`, XGBoost through
`scale_pos_weight`, and the neural networks through `pos_weight`, each equal to
the number of negatives per positive in the training data. KNN has no class
weighting.

---

## Part 3: Target strategies

All strategies use the halves of [Target preparation](#target-preparation), so
they are evaluated on exactly the same patients.

### Direct transfer
`direct_transfer.py` applies every final source model, unchanged, to every
patient of the target cohorts. Nothing is trained or refitted on target data:
the source feature set, medians, scalers, TF-IDF vocabulary, medication codes,
SweDeClin-BERT and network weights are all used as they are. Metrics are
computed on each half and averaged.

`source_models.py` holds, for every model family, a loader for the saved final
source models and a builder that turns target patients into that family's
input. Fine-tuning reuses it.

All three strategy scripts take `--families` to run selected model families:

| Family (`--families`) | Models |
|---|---|
| `tabular` | `tabular_lr`, `tabular_xgboost`, `tabular_dnn` |
| `timeseries` | `rocket_lr`, `knn`, `timeseries_gru` |
| `tfidf_rf` | `tfidf_rf` |
| `swedeclinbert_gru` | `swedeclinbert_gru` |
| `early_fusion` | `early_fusion_lr`, `early_fusion_xgboost`, `early_fusion_dnn` |

### Fine-tuning
`fine_tuning.py` adapts each final source model to each target cohort in two
directions: the untouched source model is reloaded, fine-tuned on half 0 and
evaluated on half 1, then reloaded again, fine-tuned on half 1 and evaluated
on half 0. Metrics are averaged over the two halves.

| Kind of model | Models | Fine-tuning (settings in `config.yaml`, `fine_tuning`) |
|---|---|---|
| XGBoost | `tabular_xgboost`, `early_fusion_xgboost` | source trees kept, `extra_trees` new trees added |
| Random Forest | `tfidf_rf` | warm start: source trees kept, new trees grown up to `total_trees` |
| Neural networks | `tabular_dnn`, `timeseries_gru`, `swedeclinbert_gru`, `early_fusion_dnn` | training continues from the source weights with a smaller learning rate; SweDeClin-BERT stays frozen |

Class balance follows the target training half: the added XGBoost trees
(`scale_pos_weight`) and the networks (`pos_weight`) weight the positive class
by the number of negatives per positive in that half, and the Random Forest's
balanced class weights are recomputed for its new trees.

Models without a `fine_tuning` block (`tabular_lr`, `rocket_lr`, `knn`,
`early_fusion_lr`) are not fine-tuned. Everything that turns patients into
model input stays from the source: feature set, medians, scalers, TF-IDF
vocabulary and medication codes. The fine-tuned models are saved in
`models/fine_tuned/<family>/`.

### Cohort-only training
`cohort_only.py` trains every model from scratch on one half of a target
cohort and evaluates it on the other half, in both directions. No source data
or source model is used. The model settings are the same as for the source
models, so the three strategies differ only in the data the models learn from.
Everything learned from data comes from the training half only:

- features: the columns of the target cohort itself
- missing lab mean/last values: median of the training half (0 if a test was
  never measured in it); absent diagnoses, medications and lab counts are 0
- scalers, TF-IDF vocabulary and medication codes: fitted on the training half
- SweDeClin-BERT stays frozen; only the GRU on top is trained

---

## Part 4: Late fusion

`late_fusion.py` trains nothing. For each data type it takes the model with
the highest source cross-validation AUPRC (candidates in `config.yaml`,
`late_fusion.params.candidates`) and averages the held-out probabilities of
these three models per patient, with equal weights:

```
p_late = (p_tabular + p_timeseries + p_text) / 3
```

This is done for every target strategy, from the predictions those strategies
saved; under fine-tuning the components are the fine-tuned models (a component
without fine-tuning stays the unchanged source model). The chosen components
are written to `reports/late_fusion/late_fusion_components.csv`.

---

## Part 5: SHAP analysis

`shap_early_fusion.py` explains, for each target cohort, the model and strategy
with the highest AUPRC in `reports/results_long.csv`. Each patient is
explained once, by a model that never trained on them: the final source model
under direct transfer, and the model trained on the other half under
fine-tuning and cohort-only training (cohort-only models are rebuilt exactly as
`cohort_only.py` trains them). SHAP values come from TreeExplainer on the raw
XGBoost output (log-odds); the model input stays sparse, as in training.

Per cohort it reports every feature's mean absolute SHAP value and its mean
signed SHAP value (positive: pushes towards metastasis; negative: towards no
metastasis), the share of tabular, medication and text features, and
medication importance by month (M7–M2). It is implemented for early-fusion
XGBoost and stops if another model has the highest AUPRC.

The feature space depends on the explained strategy. Direct-transfer and
fine-tuned models use the source feature space (structured features of step 7
and the source TF-IDF vocabulary of up to 5,000 terms). A cohort-only model
uses the target cohort's own features and a vocabulary fitted on each training
half (up to 5,000 terms per half); its SHAP tables combine the features of the
two half models.

---

## Part 6: Strategy comparison

`strategy_comparison.py` tests, for every target cohort and model, whether a
strategy differs from training on the cohort alone:

- direct transfer − cohort-only
- fine-tuning − cohort-only (only for models that are fine-tuned)

Every strategy predicts every target patient once, in the same halves, so the
two strategies are compared on the same patients (paired bootstrap). Each
replicate draws one stratified resample per half and uses it for both
strategies; the metric is computed per half, averaged over the halves, and
the two strategies are subtracted. The interval is the percentile interval of
these differences; the p-value is two-sided (twice the smaller share of
replicates at or below / at or above zero). A difference whose interval
excludes 0 is significant at the 5% level. Output:
`reports/strategy_comparison/strategy_differences.csv`
(`dataset, model, comparison, metric, value_strategy, value_cohort_only,
difference, ci_low, ci_high, p_value, n_patients`).

### Friedman and Nemenyi tests
`nemenyi.py` compares several methods over several blocks by their ranks
(Demšar, 2006). Within each block the methods are ranked (1 = best); the
Friedman test (with the Iman–Davenport correction) asks whether the average
ranks differ, and the Nemenyi post-hoc test calls two methods different if
their average ranks differ by more than the critical difference
`CD = q_α · √(k(k+1) / 6N)` (α = 0.05). The metric is computed per held-out
half from the saved predictions.

| Comparison | Methods (k) | Blocks (N) |
|---|---|---|
| Models, per strategy | the models run under that strategy | target cohort × half (6) |
| Strategies | direct transfer, fine-tuning, cohort-only | target cohort × model × half, for models run under all three strategies |

The two halves of a cohort are different patients from the same cohort, so
they are not fully independent datasets. With three target cohorts, the model
comparison has a large CD and little power; it is descriptive, and the paired
bootstrap above is used for individual comparisons. Outputs in
`reports/nemenyi/` (`per_half_metrics.csv`, `friedman_tests.csv`,
`average_ranks.csv`, `nemenyi_pairwise.csv`) and critical difference diagrams
in `reports/figures/` (`cd_models_<strategy>_<metric>`,
`cd_strategies_<metric>`). Default metrics: AUPRC and F2 (`--metrics` to
change).

---

## Part 7: Patient characteristics and figures

**Table 1.** `table_one.py` builds the patient characteristics with
[tableone](https://pypi.org/project/tableone/): age at the reference date
(median [Q1, Q3]), age group, sex and outcome. The source table has one
column per source cancer and an *Overall* column for the pooled source
cohort; the target table has one column per target cohort. It uses exactly
the modelling patients (step 6 files). Output in `reports/tables/`:
`table_one_source` and `table_one_target` (`.csv`, `.tex`, `.html`) and
`table_one_counts.csv` (plain counts, for checking).

**Supplementary results tables.** `results_tables.py` writes all results with
their 95% intervals, as `value (low–high)`: the pooled source cohort (S1), one
table per target cohort with all models under the three strategies (S2–S4),
and the transfer effects on AUPRC with paired intervals and p-values (S5).
Output in `reports/tables/`: `supplementary_tables.tex` (for `\input{}`;
needs `booktabs`, `multirow`, `rotating`) and one CSV per table.

**Figures.** `figures.py` reads every value from the pipeline outputs
(`reports/results_long.csv`, the saved predictions and `reports/shap/`), so no
number is typed in by hand. Each figure is saved as PDF and 300-dpi PNG in
`reports/figures/`:

| File | Content |
|---|---|
| `model_comparison_auprc`, `model_comparison_f2` | One model per family, three strategies, three cohorts |
| `early_fusion_xgboost_strategies` | Early-fusion XGBoost AUPRC and F2 across the strategies |
| `transfer_effect_heatmap` | Direct transfer − cohort-only, AUPRC and F2, all models |
| `best_model_pr_curves` | Precision–recall curves of the best model per cohort (highest AUPRC) |
| `best_model_confusion_matrices` | Confusion matrices of the best model per cohort (threshold 0.5) |
| `top_shap_features` | Ten features with the highest mean absolute SHAP value |
| `shap_by_data_type` | Share of SHAP importance per data type |

---

## Evaluation

`src/common/evaluation.py` evaluates every model in the same way.

- **Threshold:** 0.5 for all models, never tuned.
- **Metrics:** accuracy, precision, recall, specificity, F1, F2, AUROC, AUPRC.
- **Source cross-validation:** metrics are computed once on the pooled
  held-out predictions of all 5 folds.
- **Target cohorts:** metrics are computed on each of the two held-out halves
  and averaged.
- **95% confidence intervals:** stratified percentile bootstrap with 2,000
  resamples (seed 42). Within each held-out set (all pooled source
  predictions, or each target half), positives and negatives are resampled
  with replacement separately, so every replicate keeps the prevalence; the
  metric is recomputed per set and, for the target cohorts, averaged over the
  halves.
- **Paired replicates:** patients are sorted by ID before resampling and the
  generator starts from the same seed every time, so all models and
  strategies evaluated on the same patients use the same replicates.

All results end up in one long-format table, `reports/results_long.csv`:

| dataset | model | strategy | metric | value | ci_low | ci_high |
|---|---|---|---|---|---|---|
| source | tabular_xgboost | source_cv | auprc | 0.836 | 0.822 | 0.850 |

*(illustrative row)*

Each script writes its own part to `reports/results_long/<family>_<strategy>.csv`,
and all parts are combined into `reports/results_long.csv`. Re-running a
script replaces only its own part.

In the results, `dataset` is `source` for source cross-validation and the
target cohort (`melanoma`, `pancreas`, `soft_tissue`) for the target
strategies; `strategy` is `source_cv`, `direct_transfer`, `fine_tuning` or
`cohort_only`; `model` includes `late_fusion`.

**Held-out predictions** are saved per patient for every model, in
`data/predictions/<family>/<model>_<strategy>_predictions.csv`: with a `fold`
column for source cross-validation and a `half` column for the target
strategies, plus `patient_column_id, pid, cohort, y_true, y_prob`. After a
change to the evaluation (for example the number of bootstrap resamples),
all results can be recomputed from them without retraining; only the
confidence intervals change:

```bash
python -m src.common.evaluate_predictions                          # all strategies
python -m src.common.evaluate_predictions --strategies source_cv   # selected strategies
```

---

## Input data

Both files are read from `RAW_DATA_DIR` (see [Configuration](#configuration)).
They are only read, never changed.

### Event file (corpus), comma-separated, one row per event
| Column | Content |
|---|---|
| `pid` | Patient identifier. Read as text, so leading zeros are kept |
| `date1` | Event date |
| `date2` | Alternative date, used when `date1` is missing |
| `etype` | Event type: `D` diagnosis, `M` medication, `L` laboratory, `T` clinical text |
| `ecode` | ICD-10 code (`D`), ATC code (`M`) or laboratory test code (`L`) |
| `evalue` | Lab result (`L`, decimal comma or point; censored values like "<5" allowed); note text for `T` if `clinical_note` is empty |
| `clinical_note` | *(optional)* Note text for `T` events |

Example (made-up values):
```
pid,date1,date2,etype,ecode,evalue,clinical_note
00012,2010-03-04,,D,C50.1,,
00012,2010-05-11,,M,N02BE01,1,
00012,2010-05-11,,L,NPU02319,"<5",
00012,2010-05-12,,T,NOTE,,Patienten mår bra.
```

### Demographics file, whitespace-separated, one row per patient
| Column | Content |
|---|---|
| `patientnr` | Patient identifier (same values as `pid`) |
| `fodelsear` | Birth year |
| `kon` | Gender: `M` (male), `K` (female), `O` (other) |

### Pretrained language model
SweDeClin-BERT (tokenizer and weights) in a local folder, by default
`RAW_DATA_DIR/SweDeClinBERT/model` (or set `BERT_MODEL_DIR`).

---

## Output

Code and data are kept apart. All outputs are written below the project
folder (`PROJECT_DIR`), one folder per kind of output, following the
Cookiecutter Data Science convention:

```
PROJECT_DIR/
├── data/
│   ├── interim/                     intermediate datasets
│   │   ├── cancer_cohorts/          step 1
│   │   ├── event_windows_7_months/  step 2
│   │   ├── eligible_cohorts/        step 3: eligible patients, their events, exclusions
│   │   ├── feature_datasets/        step 4: features, note sequences; gender_cleaned/ (step 5)
│   │   └── censored_notes/          censored note sequences, all cohorts
│   ├── processed/                   final datasets
│   │   ├── model_ready_datasets/    step 6: {cohort}_model_ready_M7_to_M2.csv
│   │   ├── source_cross_validation/ step 7: folds, imputed train/validation files,
│   │   │                            feature manifest, final_source_model/
│   │   └── target_cohorts/          target halves, source-aligned target data
│   └── predictions/                 held-out predictions per model family and late_fusion/
├── models/
│   ├── source/                      final source models per model family
│   └── fine_tuned/                  source models fine-tuned on a target cohort
├── reports/
│   ├── results_long.csv             all results, long format with confidence intervals
│   ├── results_long/                one part per model family and strategy
│   ├── <family>/                    per-fold metrics, confusion matrices, feature importance
│   ├── late_fusion/                 chosen components
│   ├── strategy_comparison/         paired differences between strategies
│   ├── nemenyi/                     Friedman and Nemenyi tests
│   ├── shap/                        SHAP importance per cohort
│   ├── tables/                      patient characteristics (Table 1)
│   └── figures/                     figures (PDF and PNG)
└── logs/                            log files and run manifests
```

`data/`, `models/`, `reports/` and `logs/` contain or derive from patient data
and must never be committed to version control (they are listed in
`.gitignore`).

**Run manifests** (`logs/run_manifest_*.json`) record when each script ran,
the settings, the Python/pandas/numpy versions, the git commit (if any) and the
size and date of each input file.

---

## Requirements

- Python ≥ 3.9
- Packages in `requirements.txt`: pandas, numpy, scikit-learn, xgboost,
  joblib, torch, transformers, sktime, numba, pyyaml, shap, tableone,
  matplotlib

```bash
pip install -r requirements.txt
```

For exact reproducibility, record the versions you used
(`pip freeze > requirements.txt`).

---

## Usage

All scripts are run as modules **from the project folder** (the folder that
contains `src/` and `config.yaml`):

```bash
# Part 1: preprocessing
python -m src.preprocessing.filtering_pipeline      # steps 1–3
python -m src.preprocessing.feature_pipeline        # steps 4–6
python -m src.preprocessing.source_cv_pipeline      # step 7
python -m src.preprocessing.text_censoring          # censored notes
python -m src.preprocessing.target_preparation      # target halves, aligned target data

# Part 2: source models (any order, after part 1)
python -m src.source_training.tabular_models
python -m src.source_training.timeseries_models
python -m src.source_training.tfidf_rf
python -m src.source_training.swedeclinbert         # needs a GPU
python -m src.source_training.early_fusion

# Part 3: target strategies (after part 2; need a GPU for SweDeClin-BERT)
python -m src.target_strategies.direct_transfer                          # all families
python -m src.target_strategies.direct_transfer --families early_fusion  # selected families
python -m src.target_strategies.fine_tuning
python -m src.target_strategies.cohort_only

# Part 4 to 7: late fusion and analyses (after part 3)
python -m src.fusion.late_fusion
python -m src.analysis.strategy_comparison
python -m src.analysis.nemenyi
python -m src.analysis.shap_early_fusion
python -m src.analysis.table_one          # needs only part 1
python -m src.analysis.figures            # reads results, predictions and SHAP
python -m src.analysis.results_tables     # supplementary tables
```

Run single preprocessing steps, for example after changing a setting:

```bash
python -m src.preprocessing.filtering_pipeline --steps 2 3
python -m src.preprocessing.feature_pipeline --steps 6
python -m src.preprocessing.filtering_pipeline --hash-inputs   # also store SHA-256 checksums
```

Each step reads the output of the step before, so a later step can only be
re-run after the earlier ones have run at least once.

### On a Slurm cluster
The corpus is large and some models are slow, so run the scripts as batch
jobs, not on the login node. `slurm-run-cpu.sh` passes its arguments to Python;
adapt its partition, account and environment path to your cluster:

```bash
sbatch slurm-run-cpu.sh -m src.source_training.tabular_models
sbatch slurm-run-cpu.sh -m src.source_training.swedeclinbert
```

Submit from the project folder.

**Whole pipeline.** `run_pipeline.sh` submits every step as its own job; each
job waits until the previous one has finished successfully
(`--dependency=afterok`), so the steps run one at a time and in order, and a
failed step cancels all later ones. Run it with `bash`, not `sbatch`:

```bash
bash run_pipeline.sh              # everything, from the raw data to the figures
bash run_pipeline.sh --list       # numbered steps
bash run_pipeline.sh --from 16    # restart from step 16
```

**Analyses only.** After the models and strategies have run,
`slurm-run-analyses.sh` runs, in one job, the recomputation of the results,
the strategy comparison, the Friedman and Nemenyi tests, SHAP, the figures and
the supplementary tables:

```bash
sbatch slurm-run-analyses.sh
```

---

## Configuration

### Model and evaluation settings: `config.yaml`
`config.yaml` is the single source of truth for everything that defines a
model or its evaluation. The same settings are used for source training,
direct transfer, fine-tuning and cohort-only training.

| Section | Meaning |
|---|---|
| `seed` | Random seed for all models, folds and bootstrap |
| `evaluation` | Classification threshold, bootstrap resamples, confidence level |
| `cross_validation` | Number of source folds |
| `text_censoring` | Sentence patterns removed from the notes |
| `tfidf` | TF-IDF settings, including year and date removal |
| `models.<name>.params` | Settings of each model |
| `models.<name>.class_balance` | `none` or `negatives_per_positive` |
| `models.<name>.fine_tuning` | How a source model continues training on a target cohort (absent = not fine-tuned) |
| `models.late_fusion.params` | Late-fusion weights and the candidate models per data type |

### Paths and study design: `pipeline_common.py` and the step scripts
| Setting | File | Meaning |
|---|---|---|
| `RAW_DATA_DIR` | `pipeline_common.py` | Folder with the input files (or set `PIPELINE_DATA_DIR`) |
| `BERT_MODEL_DIR` | `pipeline_common.py` | Folder with SweDeClin-BERT (or set `BERT_MODEL_DIR`) |
| `PROJECT_DIR` | `pipeline_common.py` | The project folder; all outputs go below it |
| `INTERIM_DIR`, `PROCESSED_DIR`, `PREDICTIONS_DIR`, `MODELS_DIR`, `REPORTS_DIR`, `LOGS_DIR` | `pipeline_common.py` | Output folders by kind |
| `CORPUS_FILE`, `DEMO_FILE` | `pipeline_common.py` | Input file names |
| `COHORTS`, `CANCER_MAP`, `PRIMARY_CODES` | `pipeline_common.py` | Cohorts and their ICD-10 codes; order of `COHORTS` breaks ties |
| `SOURCE_COHORTS` | `pipeline_common.py` | Cohorts pooled as the source population |
| `FEATURE_MONTHS`, `MODALITY_MONTHS` | `pipeline_common.py` | Months used for features and for the data-type check |
| `REQUIRED_MODALITIES` | `pipeline_common.py` | Data types every patient must have |
| `CHUNKSIZE` | `pipeline_common.py` | Rows read at a time from the corpus |
| `METS_PREFIXES`, `WINDOW_MONTHS`, `GAP_MONTHS` | `filtering_pipeline.py` | Outcome codes, window length, prediction gap |
| `NOTES_PER_PATIENT`, `YOUTH_MAX_AGE`, `SENIOR_MIN_AGE` | `feature_pipeline.py` | Number of notes, age-group limits |
| `N_SPLITS`, `RANDOM_STATE` | `source_cv_pipeline.py` | Number of folds, random seed for the folds |

### Pointing the pipeline to the data

```bash
export PIPELINE_DATA_DIR=/path/to/folder/with/input/files
export BERT_MODEL_DIR=/path/to/SweDeClinBERT/model
python -m src.preprocessing.filtering_pipeline
```

Or change the defaults in `pipeline_common.py`. If the input files have other
names, also change `CORPUS_FILE` and `DEMO_FILE`. Outputs are always written
inside the project folder, so it can be renamed or moved freely. Other
datasets must follow the [input format](#input-data) above.

---

## Data availability

The pipeline was developed for the de-identified SU-ADE dataset: electronic
health records from Karolinska University Hospital, 2006–2014, used under
Regional Ethical Review Board approval 2014/1882-31/5. Because it contains
sensitive health information, **no data, trained models or pipeline outputs
are included in this repository.**

## Citation

*Add citation information here.*

## License

*Add a license here (for example MIT) before publishing.*