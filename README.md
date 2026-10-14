# 💳 Loan Default Predictor

An end-to-end **Machine Learning project for predicting whether a loan applicant is likely to default** using a **Logistic Regression classification model** and an interactive **Streamlit web application**.

The project covers the complete workflow from data exploration and preprocessing to model training, evaluation, model serialization, and deployment through a user-friendly prediction interface.

---

## 🚀 Project Overview

The goal of this project is to estimate the risk that a borrower will fail to repay a loan, based on applicant and loan characteristics such as:

- Age
- Annual income
- Months employed
- Education
- Employment type
- Marital status
- Loan amount
- Interest rate
- DTI (debt-to-income) ratio
- Loan term
- Loan purpose
- Co-signer availability
- Credit score
- Number of credit lines
- Mortgage status
- Dependents

The problem is framed as a **binary classification** task:

| Label | Meaning |
|---|---|
| `0` | Not Default – applicant is likely to repay |
| `1` | Default – applicant is likely to default |

The trained model is saved as a `.pkl` file and loaded by the Streamlit application to generate predictions along with default probabilities.

---

## 🧠 Machine Learning Workflow

```text
Raw Loan Default Dataset
        │
        ▼
Data Loading & Exploration
        │
        ▼
Data Cleaning
        │
        ├── Remove irrelevant column (LoanID)
        ├── Check missing values
        └── Check duplicate rows
        │
        ▼
Outlier Analysis (IQR method)
        │
        ▼
Feature / Target Separation
        │
        ▼
Train-Test Split (80 / 20)
        │
        ▼
Feature Preprocessing
        │
        ├── Ordinal Encoding (Education)
        ├── Ordinal Encoding (Nominal categories)
        └── Standard Scaling (Numerical features)
        │
        ▼
Class Imbalance Handling
        │
        ├── SMOTE (explored)
        └── Class weights (used in final models)
        │
        ▼
Model Training & Hyperparameter Tuning
        │
        ├── Random Forest
        ├── XGBoost
        └── Logistic Regression
        │
        ▼
Model Evaluation (ROC-AUC, Precision, Recall, F1)
        │
        ▼
Save Trained Artifacts
        │
        ├── model.pkl
        └── preprocessor.pkl
        │
        ▼
Streamlit Application
        │
        ▼
Loan Default Prediction
```

---

## 📊 Dataset

The notebook uses a loan default dataset (`Loan_default.csv`) containing **255,347 records and 18 columns** before preprocessing.

After dropping the `LoanID` identifier, the dataset has **16 input features and 1 target column**.

| Type | Features |
|---|---|
| **Numerical** | `Age`, `Income`, `LoanAmount`, `CreditScore`, `MonthsEmployed`, `NumCreditLines`, `InterestRate`, `LoanTerm`, `DTIRatio` |
| **Ordinal** | `Education` |
| **Categorical** | `EmploymentType`, `MaritalStatus`, `LoanPurpose`, `HasMortgage`, `HasDependents`, `HasCoSigner` |
| **Target** | `Default` |

### Target Distribution

| Class | Share |
|---|---|
| Not Default (`0`) | ~88.4% |
| Default (`1`) | ~11.6% |

The dataset is **imbalanced**, which strongly influences how the models are trained and evaluated.

---

## 🧹 Data Preprocessing

The notebook performs several preprocessing steps.

### 1. Removing Irrelevant Columns

The `LoanID` column is a unique identifier with no predictive value, so it is dropped.

### 2. Missing Values & Duplicates

The dataset was checked for:

- Missing values → **none found**
- Duplicate rows → **none found**

So no imputation or row removal was required.

### 3. Outlier Analysis

Outliers were checked on all numerical columns using the **IQR method**:

```text
Lower bound = Q1 - 1.5 × IQR
Upper bound = Q3 + 1.5 × IQR
```

No outliers were found in any input feature, so no filtering was applied.

### 4. Train-Test Split

```text
Training set : 204,277 rows (80%)
Test set     :  51,070 rows (20%)
random_state : 42
```

---

## 🔬 Feature Preparation

The target variable is:

```text
Default
```

All remaining columns are used as model features.

| Feature Group | Columns | Transformation |
|---|---|---|
| Ordinal | `Education` | `OrdinalEncoder` with order: High School < Bachelor's < Master's < PhD |
| Nominal | `EmploymentType`, `MaritalStatus`, `LoanPurpose`, `HasMortgage`, `HasDependents`, `HasCoSigner` | `OrdinalEncoder` (unknown categories → `-1`) |
| Numerical | 9 numeric columns | `StandardScaler` |

All transformations are combined using a:

```text
ColumnTransformer
```

The fitted preprocessing object is saved as:

```text
preprocessor.pkl
```

### Handling Class Imbalance

- **SMOTE** was applied to the training set during experimentation (204,277 → 361,048 rows).
- The final models were tuned using **class weighting** (`class_weight='balanced'` for Random Forest and Logistic Regression, `scale_pos_weight` for XGBoost).

---

## 🤖 Models

Three classification models were trained and tuned, all optimized for **ROC-AUC**.

### Random Forest Classifier

- Tuned with `RandomizedSearchCV` (10 iterations, 3-fold stratified CV)
- Best parameters:

```text
n_estimators      = 150
max_depth         = 10
min_samples_split = 2
min_samples_leaf  = 2
max_features      = sqrt
```

### XGBoost Classifier

- Tuned with `RandomizedSearchCV` (30 iterations, 3-fold stratified CV)
- Best parameters:

```text
n_estimators     = 200
max_depth        = 5
learning_rate    = 0.05
subsample        = 0.8
colsample_bytree = 0.8
gamma            = 0.5
reg_alpha        = 1
reg_lambda       = 1
```

### Logistic Regression (Final Model)

- Tuned with `GridSearchCV` (5-fold stratified CV)
- Best parameters:

```text
C        = 0.01
penalty  = l1
solver   = liblinear
```

The Logistic Regression model is the one saved and used by the Streamlit application.

---

## 📈 Model Evaluation

Models are evaluated on the held-out test set (51,070 samples) using **ROC-AUC**, **Precision**, **Recall**, and **F1-score** for the Default class.

| Model | ROC-AUC | Precision (Default) | Recall (Default) | F1 (Default) | Accuracy |
|---|:---:|:---:|:---:|:---:|:---:|
| Random Forest | 0.7511 | 0.24 | 0.62 | 0.35 | 0.73 |
| XGBoost | 0.7584 | 0.23 | 0.68 | 0.34 | 0.70 |
| Logistic Regression | 0.7508 | 0.22 | 0.69 | 0.33 | 0.68 |

### Why not just accuracy?

Only ~11.6% of loans default, so a model that predicts "Not Default" for everyone would already be ~88% accurate while being useless. For that reason, **ROC-AUC and recall on the Default class** are used as the main metrics. The models are tuned to catch as many true defaulters as possible, which lowers precision and overall accuracy.

---

## 💾 Saved Model Artifacts

Two serialized files are generated:

| File | Purpose |
|---|---|
| `model.pkl` | Trained Logistic Regression classifier |
| `preprocessor.pkl` | Fitted feature preprocessing pipeline |

The Streamlit application loads these artifacts with `joblib`.

---

## 🖥️ Streamlit Application

The project includes an interactive web application built using **Streamlit**.

The application provides inputs for:

### 👤 Personal Information

- Age (18 – 69)
- Annual Income ($10,000 – $500,000)
- Months Employed (0 – 119)
- Education
- Employment Type
- Marital Status

### 💰 Loan Details

- Loan Amount ($1,000 – $500,000)
- Interest Rate (0.10% – 30.00%)
- DTI Ratio (0.10 – 0.90)
- Loan Term (12, 24, 36, 48, 60 months)
- Loan Purpose
- Has Co-Signer

### 📊 Credit Profile

- Credit Score (300 – 850)
- Number of Credit Lines (1 – 4)
- Has Mortgage
- Has Dependents

After entering the applicant details, the user clicks:

```text
🔮 Predict Default Risk
```

The application loads the trained model and preprocessing object and returns the prediction result.

---

## ✨ Application Features

- 👤 Structured input sections for personal, loan, and credit details
- 🔮 Instant default-risk prediction
- ⚠️ Clear **DEFAULT** / ✅ **NOT DEFAULT** result banner
- 📊 Displays **Default Probability** and **Not-Default Probability**
- ✅ Input ranges restricted to the values seen in the training data
- 🛡️ Error handling for missing model files and failed predictions
- ⚡ Cached model loading for faster responses

---

## 📁 Project Structure

```text
Loan-Default-Prediction/
│
├── app.py
├── loan-default-prediction.ipynb
├── preprocessor.pkl
├── model.pkl
├── requirements.txt
├── runtime.txt
└── README.md
```

### File Description

| File | Description |
|---|---|
| `app.py` | Streamlit frontend and prediction logic |
| `loan-default-prediction.ipynb` | Data analysis, preprocessing, model experimentation, training, and evaluation |
| `preprocessor.pkl` | Serialized preprocessing pipeline |
| `model.pkl` | Serialized trained Logistic Regression model |
| `requirements.txt` | Python dependencies |
| `runtime.txt` | Python version used for deployment |
| `README.md` | Project documentation |

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Loan-Default-Prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The project uses libraries including:

- Python 3.10
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Joblib
- Streamlit
- Matplotlib
- Seaborn

The provided requirements file pins the project's package versions, including `numpy`, `pandas`, `scikit-learn`, `streamlit`, `xgboost`, and `imbalanced-learn`.

---

## ▶️ Run the Application

Make sure the following files are in the same directory as `app.py`:

```text
app.py
preprocessor.pkl
model.pkl
```

Then run:

```bash
streamlit run app.py
```

Streamlit will launch the application in your browser at `http://localhost:8501`.

---

## 🔄 Prediction Pipeline

When a user submits an applicant:

```text
User Input
    ↓
Feature Construction (DataFrame)
    ↓
Preprocessor (Encoding + Scaling)
    ↓
Logistic Regression Model
    ↓
Predicted Class + Probabilities
    ↓
Streamlit Result
```

The application loads the serialized preprocessing pipeline and model using `joblib`, transforms the input, generates the prediction and class probabilities, and displays the result.

---

## 🛠️ Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python 3.10 |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Preprocessing | Scikit-learn |
| Encoding | OrdinalEncoder |
| Scaling | StandardScaler |
| Imbalance Handling | SMOTE (imbalanced-learn), class weights |
| ML Models | Random Forest, XGBoost, Logistic Regression |
| Final Model | Logistic Regression |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Development Environment | Google Colab / Jupyter Notebook |

---

## 📌 Important Deployment Note

The serialized model and preprocessing pipeline must receive the **same feature schema used during model training**.

If the training notebook or `app.py` is modified, retrain and regenerate:

```text
preprocessor.pkl
model.pkl
```

before deployment.

The artifacts were created with `scikit-learn==1.6.1`, so keep the pinned versions from `requirements.txt` to avoid loading or version-mismatch errors.

---

## ⚠️ Limitations

- Predictions are statistical estimates based on a single dataset and should not be treated as final lending decisions.
- Precision for the Default class is low (~22%), meaning many flagged applicants will not actually default.
- Inputs outside the ranges seen in training data may give unreliable results.

---

## 🔮 Future Improvements

Potential improvements include:

- Probability threshold tuning to balance precision and recall
- Using the XGBoost model, which achieved the highest ROC-AUC
- Feature engineering (e.g. loan-to-income ratio, EMI estimates)
- One-hot encoding for nominal categorical features
- Feature importance and explainability (SHAP)
- Additional metrics such as PR-AUC and confusion-matrix analysis
- Automated model retraining
- Cloud deployment
- Risk-band output (Low / Medium / High) instead of a binary label

---

## 👨‍💻 Author

**Kesava Pavan**

Machine Learning / Data Science Project

---
