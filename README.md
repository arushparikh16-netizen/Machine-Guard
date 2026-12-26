# MachineGuard — Two-Stage Predictive Maintenance Dashboard

MachineGuard is a Streamlit application built around two scikit-learn pipelines trained on the AI4I 2020 predictive-maintenance dataset.

## What it does

1. **Model 1 — machine-failure detection:** the saved Gradient Boosting pipeline predicts whether a machine failure is likely and returns the model-estimated probability for the positive class.
2. **Model 2 — failure-mode identification:** only when Model 1 predicts a failure, a multi-label Random Forest model estimates the probabilities of four supported failure modes: TWF, HDF, PWF, and OSF. More than one mode can be predicted for the same record.

The app includes an overview dashboard, live single-record analysis, CSV batch scoring, holdout evaluation for both models, and a technical model card.

## Project structure

```text
MachineGuard/
├── app.py
├── Machine_guard.pkl
├── Machine_guard_failure_modes.pkl
├── ai4i2020.csv
├── PROJECT1.ipynb
├── requirements.txt
├── requirements-notebook.txt
└── README.md
```

Keep both model files and the CSV in the same folder as `app.py`.

## Run the Streamlit app (Windows)

Open Anaconda Prompt or PowerShell in this folder:

```bash
conda create -n machineguard python=3.12 -y
conda activate machineguard
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Re-run the notebook

The notebook retains the original Model 1 code and appends Model 2 training/evaluation cells after it. Install the notebook dependencies when you want to run the complete notebook from top to bottom:

```bash
python -m pip install -r requirements-notebook.txt
```

Open `PROJECT1.ipynb` in Jupyter Notebook or JupyterLab, run the cells in order, and make sure the working directory is this project folder. The notebook saves:

- `Machine_guard.pkl` — Model 1, saved by the original notebook section.
- `Machine_guard_failure_modes.pkl` — Model 2, saved by the new final cells.

The notebook now checks for `ai4i2020.csv` beside itself first, then falls back to the original `../DATASET/ai4i2020.csv` location.

## Model 1 — machine-failure detection

Model 1 uses the six columns below, in this exact order:

1. `Type`
2. `Air temperature [K]`
3. `Process temperature [K]`
4. `Rotational speed [rpm]`
5. `Torque [Nm]`
6. `Tool wear [min]`

Its saved pipeline contains the notebook preprocessing (`ColumnTransformer`) and the tuned `GradientBoostingClassifier`. The Streamlit app passes raw feature values to the pipeline; it does not duplicate preprocessing.

The supplied notebook's holdout metrics for Model 1 are approximately:

| Metric | Result |
|---|---:|
| Accuracy | 98.68% |
| Precision | 87.14% |
| Recall | 71.76% |
| F1 score | 78.71% |
| Average precision | 0.836 |

## Model 2 — multi-label failure-mode identification

Model 2 is trained only on the 339 records where `Machine failure = 1`. It uses the same six input features and predicts four independent binary labels:

| Label | Meaning |
|---|---|
| TWF | Tool Wear Failure |
| HDF | Heat Dissipation Failure |
| PWF | Power Failure |
| OSF | Overstrain Failure |

The failure-mode labels are not mutually exclusive. In the supplied failed-machine subset, 24 records have more than one of these failure flags, so a multi-label model is more appropriate than a five-class, single-choice classifier.

The Model 2 pipeline uses `MultiOutputClassifier(RandomForestClassifier(...))`, with 500 trees per output, `class_weight='balanced_subsample'`, `max_features='sqrt'`, and `min_samples_leaf=2`.

On the fixed 25% failed-record holdout split (`random_state=42`), the generated artifact produced:

| Failure mode | Precision | Recall | F1 |
|---|---:|---:|---:|
| TWF | 93.33% | 82.35% | 0.875 |
| HDF | 100.00% | 81.48% | 0.898 |
| PWF | 77.78% | 82.35% | 0.800 |
| OSF | 92.86% | 96.30% | 0.945 |

Overall Model 2 metrics on that same holdout: macro F1 **0.880**, micro F1 **0.889**, and exact-match accuracy **82.35%**. This is a conditional evaluation on true failed-machine records; it does not include Model 1 false negatives or false-positive gating effects. It is one fixed holdout split, not a guarantee of future performance; validate the full cascade on independent data before making production claims.

### Why RNF is not currently predicted

The original CSV contains 19 rows with `RNF = 1`, but only **one** of those rows is also labelled `Machine failure = 1`. Model 2 is trained conditionally on machine-failure records, so that leaves only one positive RNF example. That is far too little data to train and validate an RNF classifier. RNF is therefore excluded rather than presenting a misleading prediction. Add more correctly labelled RNF failure examples before attempting to support it.

## UI behaviour

- **Live prediction:** enter the six inputs; Model 1 predicts failure. If failure is predicted, Model 2 returns TWF/HDF/PWF/OSF probabilities. A threshold slider controls which labels are shown as predicted.
- **Batch analysis:** upload a CSV containing the six required columns. Results include Model 1 failure probability, predicted failure modes, and a probability column for each supported mode. Model 2 is not run on rows Model 1 does not flag.
- **Model performance:** reports Model 1 classification metrics and Model 2 per-mode precision, recall, and F1 on the notebook's matching holdout split settings.
- **Model details:** documents both architectures, the multi-label rationale, and the RNF data limitation.

## Model compatibility

The original `Machine_guard.pkl` was serialized with scikit-learn **1.9.0**, so `requirements.txt` pins that version. The Model 2 artifact bundled with this package was generated in the available build environment using scikit-learn **1.8.0**. To recreate it under the pinned **1.9.0** version, install `requirements-notebook.txt`, restart the notebook, run the data-loading and preprocessing cells that define `df`, `x`, and `pre`, then run the appended Model 2 cells. This regenerates `Machine_guard_failure_modes.pkl` without repeating the Model 1 hyperparameter searches. Do not ignore persistent pickle compatibility errors—regenerate artifacts in the same environment used to run the app.

## Disclaimer

MachineGuard is an educational predictive-maintenance project, not a certified industrial safety system. Model probabilities are estimates, not calibrated guarantees or confirmed physical diagnoses. Use physical inspection, maintenance procedures, and safety controls for operational decisions.
