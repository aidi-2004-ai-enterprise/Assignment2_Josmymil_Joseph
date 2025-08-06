"""
train.py
Trains an XGBoost classifier on the penguins dataset and saves the model & encoders.
"""

import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import f1_score, classification_report
from xgboost import XGBClassifier
import joblib
import os

# Load penguins dataset
df = sns.load_dataset("penguins").dropna()

# Features & target
X = df.drop(columns=["species"])
y = df["species"]

# Label encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# One-hot encode categorical features
categorical_cols = ["sex", "island"]
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_encoded = encoder.fit_transform(X[categorical_cols])

# Combine encoded categorical with numerical features
numerical_cols = X.drop(columns=categorical_cols).columns
X_full = pd.concat(
    [pd.DataFrame(X_encoded, columns=encoder.get_feature_names_out(categorical_cols)),
     X[numerical_cols].reset_index(drop=True)], axis=1
)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_full, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# Train XGBoost classifier
model = XGBClassifier(max_depth=3, n_estimators=100, eval_metric="mlogloss", random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

print("Train F1:", f1_score(y_train, y_pred_train, average="weighted"))
print("Test F1:", f1_score(y_test, y_pred_test, average="weighted"))
print("\nClassification Report:\n", classification_report(y_test, y_pred_test, target_names=label_encoder.classes_))

# Save model & encoders
os.makedirs("app/data", exist_ok=True)
joblib.dump(model, "app/data/model.joblib")
joblib.dump(encoder, "app/data/encoder.joblib")
joblib.dump(label_encoder, "app/data/label_encoder.joblib")

print("✅ Model and encoders saved to app/data/")
