# House Price Prediction
This is my First ever ML project 

A Lasso regression pipeline and minimal app that estimates house sale prices using the Ames Housing dataset (`train.csv` — 1,460 home sales in Ames, Iowa from 2006–2010).

## Project Structure

```text
House-Price-Prediction/
├── .streamlit/
│   └── config.toml          # Light black-and-white theme
├── app/
│   └── app.py               # Streamlit web app
├── models/
│   └── house_price_lasso.joblib
├── notebooks/               # Data cleaning, EDA, and model training
├── .gitignore
├── requirements.txt
└── README.md
```

## Model Results

After cleaning missing values, removing extreme living-area outliers (`GrLivArea >= 4500`), one-hot encoding into 259 features, scaling with `StandardScaler`, and running an 80/20 train/test split:

| Model | Alpha | MAE | R² | Features Kept |
| :--- | :--- | :--- | :--- | :--- |
| Linear Regression | — | $21,001.93 | 0.3475 | 259 |
| Ridge (baseline) | 100 | $17,956.37 | 0.8877 | 259 |
| RidgeCV (tuned) | 159.99 | $17,892.01 | 0.8885 | 259 |
| Lasso (baseline) | 100 | $17,355.88 | 0.8921 | 200 |
| **LassoCV (tuned)** | **409.49** | **$16,699.20** | **0.9019** | **144** |

### Consistency Check (5-Fold CV)
Checked the saved `StandardScaler + Lasso` pipeline across 5 shuffled folds:
- **R² per fold:** `0.9027, 0.9011, 0.8955, 0.9169, 0.8981` (average: **0.9029**)
- **MAE per fold:** `$16,025, $15,562, $15,871, $16,157, $16,648` (average: **$16,053**)

*(Note: `alpha` was chosen on the earlier training set before this 5-fold check, so these averages may be slightly optimistic.)*

## How to Run Locally

```bash
git clone [https://github.com/Tejaswimadguni/House-Price-Prediction.git](https://github.com/Tejaswimadguni/House-Price-Prediction.git)
cd House-Price-Prediction
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
streamlit run app/app.py
```

## Notes & Limitations
- The saved model was trained on **2006–2010 Ames, Iowa** sale prices, so predictions reflect that market and time period rather than current prices or other locations.
- The web app takes 10 core house details plus an optional neighborhood; the remaining features default to training-set averages.