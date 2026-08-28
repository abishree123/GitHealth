import pandas as pd

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("data/repositories_features.csv")

print("=" * 70)
print("CREATING GITHUB REPOSITORY HEALTH SCORE")
print("=" * 70)


# ==========================================
# Calculate Health Score
# ==========================================

def calculate_health_score(row):

    score = 0

    stars = row["Stars"]
    forks = row["Forks"]
    issues = row["Open_Issues"]
    days = row["Days_Since_Last_Update"]

    # --------------------------------------
    # Stars - 25 points
    # --------------------------------------

    if stars >= 100000:
        score += 25
    elif stars >= 50000:
        score += 22
    elif stars >= 10000:
        score += 18
    elif stars >= 5000:
        score += 14
    elif stars >= 1000:
        score += 10
    elif stars >= 100:
        score += 5


    # --------------------------------------
    # Forks - 20 points
    # --------------------------------------

    if forks >= 50000:
        score += 20
    elif forks >= 10000:
        score += 17
    elif forks >= 5000:
        score += 14
    elif forks >= 1000:
        score += 10
    elif forks >= 100:
        score += 5


    # --------------------------------------
    # Open Issues - 15 points
    # --------------------------------------

    if issues <= 20:
        score += 15
    elif issues <= 100:
        score += 13
    elif issues <= 500:
        score += 10
    elif issues <= 2000:
        score += 7
    elif issues <= 5000:
        score += 4


    # --------------------------------------
    # Recent Activity - 30 points
    # --------------------------------------

    if days <= 7:
        score += 30
    elif days <= 30:
        score += 27
    elif days <= 90:
        score += 23
    elif days <= 180:
        score += 18
    elif days <= 365:
        score += 10
    elif days <= 730:
        score += 4


    # --------------------------------------
    # License - 5 points
    # --------------------------------------

    if row["Has_License"] == 1:
        score += 5


    # --------------------------------------
    # Not Archived - 5 points
    # --------------------------------------

    if row["Archived"] == 0:
        score += 5


    return min(score, 100)


# ==========================================
# Create Health Score
# ==========================================

df["Health_Score"] = df.apply(
    calculate_health_score,
    axis=1
)


# ==========================================
# Health Category
# ==========================================

def assign_health(score):

    if score >= 80:
        return "Healthy"

    elif score >= 55:
        return "Moderate"

    else:
        return "At Risk"


df["Health"] = df["Health_Score"].apply(
    assign_health
)


# ==========================================
# Display Results
# ==========================================

print("\nRepository Health Results:\n")

print(
    df[
        [
            "Repository",
            "Stars",
            "Forks",
            "Open_Issues",
            "Days_Since_Last_Update",
            "Health_Score",
            "Health"
        ]
    ].to_string(index=False)
)


# ==========================================
# Distribution
# ==========================================

print("\n" + "=" * 70)
print("HEALTH DISTRIBUTION")
print("=" * 70)

print(df["Health"].value_counts())


# ==========================================
# Save Dataset
# ==========================================

df.to_csv(
    "data/health_dataset.csv",
    index=False
)


print("\n" + "=" * 70)
print("Health Dataset Created Successfully!")
print("=" * 70)

print("\nSaved:")
print("data/health_dataset.csv")

print("\nDataset Shape:")
print(df.shape)