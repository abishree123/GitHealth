import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("data/health_dataset.csv")

print("=" * 60)
print("GITHEALTH MODEL TRAINING")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

print("\nHealth Distribution:")
print(df["Health"].value_counts())


# ==========================================
# Features
# ==========================================

features = [
    "Stars",
    "Forks",
    "Open_Issues",
    "Watchers",
    "Repository_Age",
    "Days_Since_Last_Update",
    "Has_License",
    "Archived"
]

X = df[features]

y = df["Health"]


# ==========================================
# Encode Target
# ==========================================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

print("\nClasses:")
print(encoder.classes_)


# ==========================================
# Train/Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)


print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ==========================================
# Random Forest
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(
    X_train,
    y_train
)


# ==========================================
# Prediction
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# Evaluation
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 60)
print("MODEL TRAINED SUCCESSFULLY")
print("=" * 60)

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


# ==========================================
# Confusion Matrix
# ==========================================

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ==========================================
# Classification Report
# ==========================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_,
        zero_division=0
    )
)


# ==========================================
# Feature Importance
# ==========================================

print("\nFeature Importance:")

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance.to_string(index=False))


# ==========================================
# Save Model
# ==========================================

joblib.dump(
    model,
    "models/githealth_model.pkl"
)

joblib.dump(
    encoder,
    "models/label_encoder.pkl"
)


print("\n" + "=" * 60)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print("\nModel:")
print("models/githealth_model.pkl")

print("\nEncoder:")
print("models/label_encoder.pkl")