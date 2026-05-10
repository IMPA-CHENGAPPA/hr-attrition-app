"""
Run this script ONCE in your local environment (or Google Colab) to
train the model and save attrition_model.pkl into this folder.

Usage:
    python train_and_save_model.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ── 1. Load dataset ───────────────────────────────────────────────────────────
df = pd.read_csv("HR-Employee-Attrition.csv")

# ── 2. Outlier handling (IQR capping) ────────────────────────────────────────
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)

# ── 3. Encode target ──────────────────────────────────────────────────────────
le = LabelEncoder()
df["Attrition"] = le.fit_transform(df["Attrition"])   # Yes→1, No→0

# ── 4. One-hot encode categorical features ────────────────────────────────────
cat_cols = df.select_dtypes(include="object").columns.tolist()
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# ── 5. Separate features / target ────────────────────────────────────────────
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

print("Training columns:", list(X.columns))
print("Shape:", X.shape)

# ── 6. Train / test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 7. Train best model (Gradient Boosting) ───────────────────────────────────
model = GradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")

# ── 8. Save model ─────────────────────────────────────────────────────────────
joblib.dump(model, "attrition_model.pkl")
print("✅ Model saved as attrition_model.pkl")
