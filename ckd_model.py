# train_ckd_model_min.py
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

RANDOM_STATE = 42

# -------- Load --------
df = pd.read_csv("dataset/kidney_disease.csv")
df.columns = [c.strip() for c in df.columns]

# target
df['classification'] = df['classification'].astype(str).str.strip().str.lower()
y = df['classification'].map({'ckd':1, 'notckd':0})
mask = ~y.isna()
df, y = df.loc[mask].copy(), y.loc[mask].astype(int)

# Drop obvious non-features
if 'id' in df.columns:
    df = df.drop(columns=['id'])

# -------- Select minimal, high-signal features --------
selected_cols = ['age','bp','bgr','bu','sc','hemo','pcv','rbc','htn','dm','appet','pe']

missing = [c for c in selected_cols if c not in df.columns]
if missing:
    raise RuntimeError(f"Your ckd.csv is missing expected columns: {missing}")

X = df[selected_cols].copy()

# Type fixes
num_cols = ['age','bp','bgr','bu','sc','hemo','pcv']
for c in num_cols:
    X[c] = pd.to_numeric(X[c], errors='coerce')

cat_cols = ['rbc','htn','dm','appet','pe']
for c in cat_cols:
    X[c] = X[c].astype(str).str.strip().str.lower().replace({'?': np.nan, 'nan': np.nan})

# -------- Preprocess --------
num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])
cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
preprocessor = ColumnTransformer([
    ('num', num_pipe, num_cols),
    ('cat', cat_pipe, cat_cols)
], remainder='drop')

# -------- Model --------
rf = RandomForestClassifier(
    n_estimators=500,
    random_state=RANDOM_STATE,
    class_weight='balanced',
    n_jobs=-1
)
pipe = Pipeline([('prep', preprocessor), ('clf', rf)])

param_grid = {
    'clf__max_depth': [None, 6, 10, 14],
    'clf__min_samples_leaf': [1, 2, 4]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
search = GridSearchCV(pipe, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1, verbose=1)
search.fit(X, y)

best = search.best_estimator_
print("Best params:", search.best_params_)

# -------- Quick metrics --------
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=RANDOM_STATE)
best.fit(X_train, y_train)
y_prob = best.predict_proba(X_test)[:,1]
y_pred = (y_prob >= 0.5).astype(int)
print("\nClassification report (0.5 thr):")
print(classification_report(y_test, y_pred, digits=3))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# -------- Save --------
joblib.dump(best, "dataset/ckd_model_min.pkl")
print("Saved: ckd_model_min.pkl")
