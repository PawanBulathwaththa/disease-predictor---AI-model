# train_heart_model.py
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

RANDOM_STATE = 42
df = pd.read_csv("dataset/heart.csv")  # your dataset with HeartDisease column
target = "HeartDisease"

numeric_cols   = ["Age","RestingBP","Cholesterol","MaxHR","Oldpeak"]
binary_numeric = ["FastingBS"]
nominal_cols   = ["Sex","ChestPainType","RestingECG","ExerciseAngina"]
ordinal_col    = ["ST_Slope"]  # Down < Flat < Up

# Ensure numeric types
for c in numeric_cols + binary_numeric:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=[target])

X = df.drop(columns=[target])
y = df[target].astype(int)

num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler",  RobustScaler())])
bin_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))])
nom_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                     ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
ord_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                     ("ord", OrdinalEncoder(categories=[["Down","Flat","Up"]]))])

preprocessor = ColumnTransformer([
    ("num", num_pipe, numeric_cols),
    ("bin", bin_pipe, binary_numeric),
    ("nom", nom_pipe, nominal_cols),
    ("ord", ord_pipe, ordinal_col),
])

base = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
])

# Simple hyperparam search on C
grid = {"clf__C":[0.1,0.5,1.0,2.0,5.0]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
search = GridSearchCV(base, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
search.fit(X, y)

best = search.best_estimator_
calibrated = CalibratedClassifierCV(best, method="isotonic", cv=5)  # better probabilities
calibrated.fit(X, y)

# Save the fully-ready predictor (includes preprocessing)
joblib.dump(calibrated, "dataset/heart_model.pkl")
print("Saved: heart_model.pkl")
