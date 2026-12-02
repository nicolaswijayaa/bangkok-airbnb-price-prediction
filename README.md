# Bangkok Airbnb Price Analytics Platform

**IS388 – Data Analysis Final Project | Group 7**

An academic data analysis and machine learning project that explores Airbnb listing patterns in Bangkok, Thailand, and estimates nightly listing asking prices from selected property characteristics.

## Live application

- **Streamlit application:** https://group7-bangkok-airbnb.streamlit.app/
- **GitHub repository:** https://github.com/nicolaswijayaa/bangkok-airbnb-price-prediction

## Project overview

The project uses a Bangkok listing snapshot from **Inside Airbnb**, dated **22 September 2026**. The analysis covers nightly listing prices, room types, neighbourhood patterns, and listing locations.

The deployed application has three main modules:

1. **Overview** — interactive market summary with listing counts, nightly price statistics, price distribution, room-type comparisons, neighbourhood summaries, and listing locations.
2. **Price Prediction** — estimates a listing's nightly asking price using the selected, optimized Random Forest pipeline.
3. **Model Insights** — presents recorded evaluation metrics, baseline-versus-optimized comparison, tuned hyperparameters, feature importance, and permutation importance.

## Dataset

- **Source:** [Inside Airbnb – Get the Data](https://insideairbnb.com/get-the-data/)
- **Location:** Bangkok, Central Thailand, Thailand
- **Snapshot date:** 22 September 2026
- **Target:** nightly listing price (THB)

The repository includes `dashboard_data.csv`, a reduced dataset used by the Overview dashboard. It contains selected analytical fields and valid positive nightly prices; it is not the complete original Inside Airbnb source download.

## Machine learning approach

Three regression algorithms were evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Random Forest performed best among the tested baseline candidates. Hyperparameter tuning was then conducted for Random Forest, and the optimized version was selected for the final application.

The final deployment bundle contains the fitted preprocessing and prediction pipeline. The model uses the original 14 input features; the experimental engineered features were not retained because they did not produce a material cross-validation improvement.

### Recorded model performance

The following metrics were recorded during the notebook's hold-out evaluation and cross-validation. They are shown here as reference results and are not recalculated by the web application.

| Metric | Baseline Random Forest | Optimized Random Forest |
|---|---:|---:|
| 3-fold CV MAE (THB) | 1,271.73 | 1,220.78 |
| Hold-out MAE (THB) | 1,404.12 | 1,343.95 |
| Hold-out RMSE (THB) | 20,581.04 | 20,551.80 |
| Hold-out R² | 0.0171 | 0.0199 |

The optimized model reduced hold-out MAE by approximately **4.29%** compared with the baseline Random Forest.

**Important limitation:** the hold-out R² is **0.0199**, indicating that the model explains only a small share of the variation in the hold-out prices. The prediction is an academic estimate, not a reliable pricing recommendation, live market quote, or guaranteed booking price.

## Repository contents

```text
bangkok-airbnb-price-prediction/
├── app.py                  # Streamlit application
├── airbnb_model.pkl        # Final trained model bundle
├── dashboard_data.csv      # Reduced data used by the Overview dashboard
├── requirements.txt        # Python dependencies
├── .gitignore              # Files excluded from version control
└── .streamlit/
    └── config.toml         # Streamlit theme configuration
```

The Streamlit theme uses:
- Navy: `#0F1B3D`
- White: `#FFFFFF`
- Hot Pink: `#FF3D8B`

## Run the application locally

Python **3.12** is recommended for the project environment.

### 1. Download the repository

Clone the repository:

```bash
git clone https://github.com/nicolaswijayaa/bangkok-airbnb-price-prediction.git
cd bangkok-airbnb-price-prediction
```

Alternatively, use **Code → Download ZIP** on GitHub and extract the downloaded archive.

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start Streamlit

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal (normally http://localhost:8501).

## Dependencies

The main libraries are pinned in `requirements.txt`:

- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib

## Deployment

The application is deployed using **Streamlit Community Cloud** and connected to the `main` branch of this GitHub repository. The deployment entry point is `app.py`.

The model bundle, dashboard data, dependency file, and Streamlit theme configuration must remain in the repository paths shown above for the deployed application to load correctly.

## Academic use

This repository and application were prepared for the IS388 Data Analysis Final Project (Group 7). The dashboard and prediction output are intended for learning, analysis, and demonstration. They should not be used as a substitute for current market research or professional pricing advice.
