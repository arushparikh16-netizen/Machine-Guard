# ⚙️ MachineGuard – AI-Powered Predictive Maintenance

<p align="center">
  <b>A Two-Stage Machine Learning System for Machine Failure Detection and Failure Mode Prediction</b>
</p>

<p align="center">
  <a href="https://machine-guard-p36xomqivlxctmwmdxvvss.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge" />
</p>

---

## 🚀 Live Application

**Try MachineGuard here:**

🔗 https://machine-guard-p36xomqivlxctmwmdxvvss.streamlit.app/

MachineGuard is a machine learning-based predictive maintenance system that detects potential machine failures and identifies their possible failure modes using machine operating conditions.

The project uses a two-stage machine learning architecture:

- **Model 1:** Predicts whether a machine is likely to experience a failure.
- **Model 2:** Identifies the possible type of failure if Model 1 predicts a failure.

The application is built using Python, Scikit-learn and Streamlit.

---

## 📌 Project Overview

Unexpected machine failures can cause production downtime, equipment damage and increased maintenance costs.

MachineGuard aims to address this problem by analysing machine operating parameters and predicting potential failures before they occur.

Instead of using a single classification model, the project implements two separate machine learning models that work together in a sequential workflow.

The system takes six machine parameters as input and generates a machine failure prediction along with the estimated probabilities of supported failure modes.

---

## 🧠 Two-Stage ML Architecture

```text
       Machine Operating Parameters
                   |
                   |
            Six Input Features
                   |
                   v
       +------------------------+
       |       MODEL 1          |
       |                        |
       | Gradient Boosting      |
       | Classifier             |
       +------------------------+
                   |
                   |
          Machine Failure?
                   |
           +-------+-------+
           |               |
          NO              YES
           |               |
           v               v
     No Failure       +----------------------+
     Predicted        |       MODEL 2        |
                      |                      |
                      | Multi-Output         |
                      | Random Forest        |
                      +----------------------+
                                |
                                v
                       Failure Mode Prediction
                                |
                  +-------------+-------------+
                  |       |       |           |
                  v       v       v           v
                 TWF     HDF     PWF         OSF
```

### Model 1 – Machine Failure Detection

The first model predicts whether the machine is likely to experience a failure.

**Algorithm:** Gradient Boosting Classifier

The model takes six machine operating parameters as input and predicts:

- 0 – No machine failure predicted
- 1 – Machine failure predicted

It also provides the estimated probability of machine failure.

**Holdout Test Results:**

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 98.68% |
| Precision | 87.14% |
| Recall | 71.76% |
| F1 Score | 78.71% |
| Average Precision | 0.836 |

### Model 2 – Failure Mode Identification

Model 2 runs only when Model 1 predicts a machine failure.

It uses a Multi-Output Random Forest classifier to identify the possible failure modes.

Unlike ordinary multi-class classification, this model supports multi-label predictions, meaning that multiple failure modes can be predicted for the same machine.

**Algorithm:** Multi-Output Random Forest Classifier

The model currently supports four failure modes:

| Failure Code | Failure Type | Description |
|---|---|---|
| TWF | Tool Wear Failure | Failure associated with excessive tool wear |
| HDF | Heat Dissipation Failure | Failure associated with inadequate heat dissipation |
| PWF | Power Failure | Failure associated with power-related operating conditions |
| OSF | Overstrain Failure | Failure associated with excessive mechanical stress |

**Model 2 Holdout Results:**

| Failure Mode | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| TWF | 93.33% | 82.35% | 0.875 |
| HDF | 100.00% | 81.48% | 0.898 |
| PWF | 77.78% | 82.35% | 0.800 |
| OSF | 92.86% | 96.30% | 0.945 |

**Overall Model 2 Metrics:**

| Metric | Score |
|---|---:|
| Macro F1 Score | 0.880 |
| Micro F1 Score | 0.889 |
| Exact Match Accuracy | 82.35% |

*Note: Model 2 metrics are calculated on a separate 25% holdout set containing actual machine-failure records. They represent conditional failure-mode performance, not the end-to-end performance of the complete two-stage system.*

### Why is RNF excluded?

The original dataset contains five failure-mode labels, including Random Failure (RNF).

However, only one RNF-positive record occurs among the 339 records labelled as actual machine failures.

This is insufficient data to meaningfully train and validate an RNF classifier.

Therefore, RNF has been excluded from Model 2 rather than producing unreliable predictions.

---

## 📊 Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Source:** UCI Machine Learning Repository

🔗 https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset contains 10,000 records representing machine operating conditions and failure information.

### Input Features

The models use the following six input features:

| Feature | Description |
|---|---|
| Type | Product quality category (L, M, H) |
| Air temperature [K] | Air temperature in Kelvin |
| Process temperature [K] | Process temperature in Kelvin |
| Rotational speed [rpm] | Machine rotational speed |
| Torque [Nm] | Machine torque |
| Tool wear [min] | Accumulated tool wear in minutes |

### Target Variables

**Model 1:**
- Machine failure (0 or 1)

**Model 2:**
- TWF
- HDF
- PWF
- OSF

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Saving and loading trained models |
| Streamlit | Interactive web application |

### Machine Learning Algorithms

- Gradient Boosting Classifier
- Random Forest Classifier
- Multi-Output Classification

### ML Concepts Implemented

- Exploratory Data Analysis (EDA)
- Data preprocessing
- Feature engineering
- ColumnTransformer
- One-Hot Encoding
- Missing value imputation
- Feature scaling and transformations
- Stratified train-test splitting
- Class imbalance handling
- Hyperparameter tuning
- Model evaluation
- Multi-label classification
- Model serialization

---

## 🖥️ Application Features

MachineGuard provides a simple and interactive Streamlit interface.

### 1. Machine Operating Inputs

Users can enter six machine operating parameters:

- Product category
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

### 2. Machine Failure Detection

Model 1 analyses the inputs and displays:

- Predicted machine status
- Machine failure probability

### 3. Failure Mode Prediction

When Model 1 predicts a failure, Model 2 analyses the possible failure modes and displays:

- TWF probability
- HDF probability
- PWF probability
- OSF probability
- Predicted failure modes

Multiple failure modes can be predicted simultaneously.

### 4. Interactive Dashboard

The application includes:

- Dark-themed interface
- Machine parameter input form
- Two-stage prediction workflow
- Probability visualizations
- Model architecture and performance information

---

## 📂 Project Structure

```text
Machine-Guard/
│
├── app.py
│
├── PROJECT1.ipynb
│
├── Machine_guard.pkl
├── Machine_guard_failure_modes.pkl
│
├── ai4i2020.csv
│
├── requirements.txt
├── requirements-notebook.txt
│
├── .gitignore
│
├── .vscode/
│
└── README.md
```

### File Description

| File | Description |
|---|---|
| app.py | Streamlit application |
| PROJECT1.ipynb | Complete machine learning workflow and model training |
| Machine_guard.pkl | Trained Model 1 pipeline |
| Machine_guard_failure_modes.pkl | Trained Model 2 pipeline |
| ai4i2020.csv | Original AI4I 2020 dataset |
| requirements.txt | Application dependencies |
| requirements-notebook.txt | Notebook dependencies |

---

## ⚙️ Installation and Setup

Follow these steps to run MachineGuard locally.

### 1. Clone the Repository

```bash
git clone https://github.com/arushparikh16-netizen/Machine-Guard.git
```

### 2. Navigate to the Project Folder

```bash
cd Machine-Guard
```

### 3. Create a Conda Environment

```bash
conda create -n machineguard python=3.12 -y
```

### 4. Activate the Environment

```bash
conda activate machineguard
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

**Important:** Both `.pkl` files must remain in the same directory as `app.py`.

---

## 📓 Running the Jupyter Notebook

The complete model development process is available in `PROJECT1.ipynb`.

To run the notebook:

1. Open the project folder in VS Code or Jupyter Notebook.
2. Select the Python environment containing the required dependencies.
3. Install the notebook requirements:

```bash
pip install -r requirements-notebook.txt
```

4. Open `PROJECT1.ipynb`.
5. Execute the notebook cells in sequence.

The notebook contains the data analysis, preprocessing, model training, evaluation and saving steps for both models.

For reproducibility, use the same Scikit-learn version specified in `requirements.txt` when regenerating the model artifacts.

---

## 📈 Model Evaluation and Observations

The AI4I 2020 dataset is imbalanced, with machine failures representing approximately 3.39% of the records.

Therefore, accuracy alone is not sufficient to evaluate the first model.

Precision, recall, F1 score and average precision are also considered.

Although Model 1 achieves 98.68% accuracy, its recall is 71.76%, meaning that some actual machine failures are missed.

This is an important limitation of the current system.

Model 2 is evaluated separately on actual failed-machine records. Its metrics should not be interpreted as the performance of the complete two-stage pipeline.

---

## ⚠️ Limitations

- Model 1 may fail to identify some actual machine failures.
- Model 2 only runs when Model 1 predicts a failure.
- Model 2 supports four failure modes; RNF is excluded due to insufficient positive examples.
- Model predictions are based on the AI4I 2020 dataset and may not generalize to every real-world industrial machine.
- Failure probabilities are model estimates and are not guaranteed to be calibrated probabilities.
- The system is intended for educational and experimental predictive-maintenance purposes, not as a certified industrial safety system.

---

## 🔮 Future Improvements

- Improve Model 1 recall and reduce missed failure cases.
- Collect additional data for underrepresented failure modes.
- Evaluate the complete two-stage pipeline on an independent test set.
- Improve model explainability using SHAP.
- Introduce model monitoring and performance tracking.
- Explore real-time machine sensor integration.
- Improve deployment and model version management.

---

## 👨‍💻 Author

**Arush Parikh**

- GitHub: https://github.com/arushparikh16-netizen
- Project Repository: https://github.com/arushparikh16-netizen/Machine-Guard
- Live Application: https://machine-guard-p36xomqivlxctmwmdxvvss.streamlit.app/

---

## ⭐ Acknowledgements

- UCI Machine Learning Repository for providing the AI4I 2020 Predictive Maintenance Dataset.
- Scikit-learn for machine learning tools and algorithms.
- Streamlit for application development and deployment.

---

<p align="center">
  <b>MachineGuard – Making Machine Maintenance Smarter with Machine Learning ⚙️</b>
</p>
