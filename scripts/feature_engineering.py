import pandas as pd

# ==========================================
# Load Repository Dataset
# ==========================================

df = pd.read_csv("data/repositories.csv")

print("=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

# Convert dates
df["Created_At"] = pd.to_datetime(df["Created_At"], utc=True)
df["Updated_At"] = pd.to_datetime(df["Updated_At"], utc=True)

# Current UTC date
today = pd.Timestamp.now(tz="UTC")

# ==========================================
# Repository Age
# ==========================================

df["Repository_Age"] = (
    (today - df["Created_At"]).dt.days / 365
).round(1)

# ==========================================
# Days Since Last Update
# ==========================================

df["Days_Since_Last_Update"] = (
    today - df["Updated_At"]
).dt.days

# ==========================================
# License Feature
# ==========================================

df["Has_License"] = (
    df["License"] != "No License"
).astype(int)

# ==========================================
# Archived Feature
# ==========================================

df["Archived"] = df["Archived"].astype(int)

# ==========================================
# Display Features
# ==========================================

print("\nFeature Engineering Completed!")

print("\nRepositories:", len(df))

print("\nSelected Features:")

print(
    df[
        [
            "Repository",
            "Stars",
            "Forks",
            "Open_Issues",
            "Watchers",
            "Repository_Age",
            "Days_Since_Last_Update",
            "Has_License",
            "Archived"
        ]
    ].head(10)
)

# ==========================================
# Save Dataset
# ==========================================

df.to_csv(
    "data/repositories_features.csv",
    index=False
)

print("\n" + "=" * 60)
print("Feature Engineering Completed Successfully!")
print("=" * 60)

print("\nSaved:")
print("data/repositories_features.csv")

print("\nDataset Shape:")
print(df.shape)