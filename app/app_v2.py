
import streamlit as st
import pandas as pd
import joblib
import os
import sys

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="GitHealth",
    page_icon="💻",
    layout="wide"
)

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

MODEL_PATH = os.path.join(BASE_DIR, "models", "githealth_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
DATASET_PATH = os.path.join(BASE_DIR, "data", "health_dataset.csv")

# ============================================================
# IMPORT HISTORY MODULE
# ============================================================

try:
    from app.history import create_table, save_analysis, get_history
    create_table()
    HISTORY_AVAILABLE = True
except Exception as e:
    HISTORY_AVAILABLE = False
    HISTORY_ERROR = str(e)

# ============================================================
# IMPORT GITHUB API
# ============================================================

try:
    from utils.github_api import fetch_repository
    GITHUB_API_AVAILABLE = True
except Exception as e:
    GITHUB_API_AVAILABLE = False
    GITHUB_ERROR = str(e)

# ============================================================
# LOAD MACHINE LEARNING MODEL
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, encoder


# ============================================================
# GITHEALTH SCORE CALCULATION
# ============================================================

def calculate_githealth_score(repo):

    score = 0
    breakdown = {}

    # 1. REPOSITORY ACTIVITY - 30 POINTS

    days = int(repo.get("days", 0))

    if days <= 7:
        activity_score = 30
    elif days <= 30:
        activity_score = 25
    elif days <= 90:
        activity_score = 18
    elif days <= 180:
        activity_score = 10
    else:
        activity_score = 3

    breakdown["Repository Activity"] = activity_score
    score += activity_score

    # 2. COMMUNITY ENGAGEMENT - 25 POINTS

    stars = int(repo.get("stars", 0))
    forks = int(repo.get("forks", 0))
    watchers = int(repo.get("watchers", 0))

    engagement_score = 0

    if stars >= 10000:
        engagement_score += 12
    elif stars >= 1000:
        engagement_score += 10
    elif stars >= 100:
        engagement_score += 7
    elif stars >= 10:
        engagement_score += 4
    else:
        engagement_score += 1

    if forks >= 1000:
        engagement_score += 8
    elif forks >= 100:
        engagement_score += 6
    elif forks >= 10:
        engagement_score += 4
    else:
        engagement_score += 1

    if watchers >= 500:
        engagement_score += 5
    elif watchers >= 50:
        engagement_score += 4
    elif watchers >= 10:
        engagement_score += 2
    else:
        engagement_score += 1

    breakdown["Community Engagement"] = engagement_score
    score += engagement_score

    # 3. MAINTENANCE STATUS - 25 POINTS

    maintenance_score = 0

    if days <= 30:
        maintenance_score += 15
    elif days <= 90:
        maintenance_score += 12
    elif days <= 180:
        maintenance_score += 8
    else:
        maintenance_score += 2

    issues = int(repo.get("issues", 0))

    if issues <= 50:
        maintenance_score += 10
    elif issues <= 200:
        maintenance_score += 7
    elif issues <= 1000:
        maintenance_score += 4
    else:
        maintenance_score += 1

    breakdown["Maintenance Status"] = maintenance_score
    score += maintenance_score

    # 4. LICENSE AVAILABILITY - 10 POINTS

    has_license = repo.get("has_license", False)

    license_score = 10 if has_license else 0

    breakdown["License Availability"] = license_score
    score += license_score

    # 5. REPOSITORY STATUS - 10 POINTS

    archived = repo.get("archived", False)

    status_score = 0 if archived else 10

    breakdown["Repository Status"] = status_score
    score += status_score

    score = max(0, min(100, score))

    return score, breakdown


# ============================================================
# SCORE CATEGORY
# ============================================================

def get_score_category(score):

    if score >= 75:
        return "Strong Health"
    elif score >= 50:
        return "Moderate Health"
    else:
        return "Needs Attention"


# ============================================================
# RISK ALERTS
# ============================================================

def generate_risk_alerts(repo):

    alerts = []

    if repo.get("archived", False):
        alerts.append("Repository is archived.")

    if int(repo.get("days", 0)) > 180:
        alerts.append("Repository has not been updated recently.")

    if not repo.get("has_license", False):
        alerts.append("Repository does not have a detected license.")

    if int(repo.get("issues", 0)) > 1000:
        alerts.append("Repository has a high number of open issues.")

    if int(repo.get("stars", 0)) < 100:
        alerts.append("Repository has relatively low star activity.")

    if int(repo.get("forks", 0)) < 10:
        alerts.append("Repository has relatively low fork activity.")

    return alerts


# ============================================================
# MACHINE LEARNING PREDICTION
# ============================================================

def predict_repository_health(repo, model, encoder):

    input_data = pd.DataFrame([{
        "Stars": repo.get("stars", 0),
        "Forks": repo.get("forks", 0),
        "Open_Issues": repo.get("issues", 0),
        "Watchers": repo.get("watchers", 0),
        "Repository_Age": repo.get("age", 0),
        "Days_Since_Last_Update": repo.get("days", 0),
        "Has_License": int(bool(repo.get("has_license", False))),
        "Archived": int(bool(repo.get("archived", False)))
    }])

    input_data = input_data[[
        "Stars",
        "Forks",
        "Open_Issues",
        "Watchers",
        "Repository_Age",
        "Days_Since_Last_Update",
        "Has_License",
        "Archived"
    ]]

    prediction = model.predict(input_data)[0]

    try:
        health = encoder.inverse_transform([int(prediction)])[0]
    except (ValueError, TypeError, IndexError):
        health = str(prediction)

    confidence = None
    probabilities = {}

    if hasattr(model, "predict_proba"):

        probability_values = model.predict_proba(input_data)[0]

        confidence = float(max(probability_values) * 100)

        for index, probability in enumerate(probability_values):

            try:
                label = encoder.inverse_transform([index])[0]
            except Exception:
                label = str(model.classes_[index])

            probabilities[str(label)] = round(
                float(probability) * 100, 2
            )

    return health, confidence, probabilities


# ============================================================
# COMMIT ACTIVITY DATA PREPARATION
# ============================================================

def prepare_commit_dataframe(commit_activity):

    monthly_commits = commit_activity.get("monthly_commits", {})

    if isinstance(monthly_commits, dict):

        commit_df = pd.DataFrame(
            list(monthly_commits.items()),
            columns=["Month", "Commits"]
        )

    elif isinstance(monthly_commits, list):

        commit_df = pd.DataFrame(monthly_commits)

        if not commit_df.empty:
            if "month" in commit_df.columns:
                commit_df = commit_df.rename(
                    columns={"month": "Month"}
                )

            if "commits" in commit_df.columns:
                commit_df = commit_df.rename(
                    columns={"commits": "Commits"}
                )

    else:
        commit_df = pd.DataFrame(
            columns=["Month", "Commits"]
        )

    if not commit_df.empty:

        commit_df["Month"] = commit_df["Month"].astype(str)
        commit_df["Commits"] = pd.to_numeric(
            commit_df["Commits"],
            errors="coerce"
        ).fillna(0)

        commit_df = commit_df.sort_values("Month")

    return commit_df


# ============================================================
# MAIN APPLICATION
# ============================================================

st.title("💻 GitHealth")

st.subheader(
    "Intelligent Open-Source Repository Health Analysis"
)

st.write(
    "GitHealth analyzes GitHub repository metrics and classifies "
    "repository health using a Machine Learning model."
)

st.info(
    "GitHealth provides an indicative assessment based on available "
    "GitHub metrics. It does not guarantee a repository's future success."
)

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("GitHealth Menu")

st.sidebar.write("Repository Health Analysis")

st.sidebar.markdown("---")

st.sidebar.write("**Technology Stack**")
st.sidebar.write("- Python")
st.sidebar.write("- Streamlit")
st.sidebar.write("- GitHub REST API")
st.sidebar.write("- Pandas")
st.sidebar.write("- Scikit-learn")
st.sidebar.write("- SQLite")

# ============================================================
# CHECK REQUIRED FILES
# ============================================================

if not GITHUB_API_AVAILABLE:
    st.error("GitHub API module could not be imported.")
    st.code(GITHUB_ERROR)
    st.stop()

if not os.path.exists(MODEL_PATH):
    st.error("Machine Learning model file not found.")
    st.stop()

if not os.path.exists(ENCODER_PATH):
    st.error("Label encoder file not found.")
    st.stop()

try:
    model, encoder = load_model()
except Exception as e:
    st.error("Unable to load the Machine Learning model.")
    st.exception(e)
    st.stop()

# ============================================================
# REPOSITORY INPUT
# ============================================================

st.markdown("---")
st.header("🔍 Analyze GitHub Repository")

repo_url = st.text_input(
    "Enter GitHub Repository URL",
    placeholder="https://github.com/owner/repository"
)

analyze_button = st.button(
    "Analyze Repository",
    type="primary"
)

# ============================================================
# REPOSITORY ANALYSIS
# ============================================================

if analyze_button:

    if not repo_url.strip():

        st.warning("Please enter a GitHub repository URL.")

    else:

        try:

            with st.spinner("Fetching repository information..."):

                repo_data = fetch_repository(repo_url.strip())

            if not repo_data:

                st.error("Unable to retrieve repository information.")

            else:

                # MACHINE LEARNING PREDICTION

                health, confidence, probabilities = (
                    predict_repository_health(
                        repo_data,
                        model,
                        encoder
                    )
                )

                # GITHEALTH SCORE

                githealth_score, score_breakdown = (
                    calculate_githealth_score(repo_data)
                )

                score_category = get_score_category(
                    githealth_score
                )

                # SAVE HISTORY

                if HISTORY_AVAILABLE:

                    try:
                        save_analysis(
                            repo_data,
                            repo_url.strip(),
                            health
                        )
                    except Exception as e:
                        st.warning(
                            f"Could not save analysis history: {e}"
                        )

                # REPOSITORY OVERVIEW

                st.markdown("---")
                st.header("📊 Repository Overview")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "⭐ Stars",
                    f"{repo_data.get('stars', 0):,}"
                )

                col2.metric(
                    "🍴 Forks",
                    f"{repo_data.get('forks', 0):,}"
                )

                col3.metric(
                    "📌 Open Issues",
                    f"{repo_data.get('issues', 0):,}"
                )

                col4.metric(
                    "👀 Watchers",
                    f"{repo_data.get('watchers', 0):,}"
                )

                col5, col6, col7 = st.columns(3)

                col5.metric(
                    "Repository Age",
                    f"{repo_data.get('age', 0)} days"
                )

                col6.metric(
                    "Days Since Last Update",
                    f"{repo_data.get('days', 0)} days"
                )

                col7.metric(
                    "Programming Language",
                    repo_data.get("language") or "Unknown"
                )

                st.write(
                    "**Repository:**",
                    repo_data.get("name", "Unknown")
                )

                st.write(
                    "**License Available:**",
                    "Yes" if repo_data.get("has_license", False)
                    else "No"
                )

                st.write(
                    "**Archived:**",
                    "Yes" if repo_data.get("archived", False)
                    else "No"
                )

                # MACHINE LEARNING RESULT

                st.markdown("---")
                st.header("🤖 Machine Learning Prediction")

                if health.lower() == "healthy":
                    st.success(f"Repository Health: {health}")

                elif health.lower() == "moderate":
                    st.warning(f"Repository Health: {health}")

                else:
                    st.error(f"Repository Health: {health}")

                if confidence is not None:

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )

                st.caption(
                    "Confidence represents the model's predicted "
                    "class probability, not a guarantee of correctness."
                )

                # CLASS PROBABILITIES

                if probabilities:

                    st.subheader("Prediction Probability")

                    probability_df = pd.DataFrame(
                        list(probabilities.items()),
                        columns=["Health Category", "Probability (%)"]
                    )

                    st.dataframe(
                        probability_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.bar_chart(
                        probability_df.set_index("Health Category")
                    )

                # GITHEALTH SCORE

                st.markdown("---")
                st.header("🏆 GitHealth Score")

                st.metric(
                    "Overall GitHealth Score",
                    f"{githealth_score}/100",
                    score_category
                )

                st.progress(githealth_score / 100)

                st.write(
                    "**Score Interpretation:**",
                    score_category
                )

                st.caption(
                    "This score is calculated using transparent "
                    "rule-based criteria. It is separate from the "
                    "Machine Learning prediction."
                )

                st.subheader("Score Breakdown")

                breakdown_df = pd.DataFrame([
                    {
                        "Category": category,
                        "Score": value,
                        "Maximum Score": maximum
                    }
                    for category, value, maximum in [
                        (
                            "Repository Activity",
                            score_breakdown["Repository Activity"],
                            30
                        ),
                        (
                            "Community Engagement",
                            score_breakdown["Community Engagement"],
                            25
                        ),
                        (
                            "Maintenance Status",
                            score_breakdown["Maintenance Status"],
                            25
                        ),
                        (
                            "License Availability",
                            score_breakdown["License Availability"],
                            10
                        ),
                        (
                            "Repository Status",
                            score_breakdown["Repository Status"],
                            10
                        )
                    ]
                ])

                st.dataframe(
                    breakdown_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    breakdown_df.set_index("Category")["Score"]
                )

                # WHY THIS PREDICTION?

                st.markdown("---")
                st.header("💡 Why This Prediction?")

                if int(repo_data.get("days", 0)) > 180:

                    st.warning(
                        "The repository has not been updated "
                        "for more than 180 days."
                    )

                else:

                    st.success(
                        "The repository has recent update activity."
                    )

                if int(repo_data.get("stars", 0)) >= 1000:

                    st.success(
                        "The repository has strong star engagement."
                    )

                else:

                    st.info(
                        "The repository has relatively limited "
                        "star engagement."
                    )

                if int(repo_data.get("forks", 0)) >= 100:

                    st.success(
                        "The repository has good fork activity."
                    )

                else:

                    st.info(
                        "The repository has relatively limited "
                        "fork activity."
                    )

                if repo_data.get("has_license", False):

                    st.success(
                        "A repository license was detected."
                    )

                else:

                    st.warning(
                        "No repository license was detected."
                    )

                if repo_data.get("archived", False):

                    st.error("This repository is archived.")

                # RISK ALERTS

                st.markdown("---")
                st.header("🚨 Repository Risk Alerts")

                alerts = generate_risk_alerts(repo_data)

                if alerts:

                    for alert in alerts:
                        st.warning(alert)

                else:

                    st.success(
                        "No alerts were triggered by the current "
                        "rule-based checks."
                    )

                st.caption(
                    "Alerts are indicators for further review, "
                    "not proof that a repository will fail."
                )

                # =================================================
                # COMMIT ACTIVITY ANALYSIS
                # =================================================

                st.markdown("---")
                st.header("📝 Commit Activity Analysis")

                commit_activity = repo_data.get(
                    "commit_activity",
                    {}
                )

                if not isinstance(commit_activity, dict):
                    commit_activity = {}

                if commit_activity.get("available", False):

                    commit_count = commit_activity.get(
                        "recent_commits_fetched", 0
                    )

                    latest_commit = commit_activity.get(
                        "last_commit_date"
                    )

                    commit_col1, commit_col2 = st.columns(2)

                    commit_col1.metric(
                        "Recent Commits Fetched",
                        commit_count
                    )

                    commit_col2.metric(
                        "Latest Commit Date",
                        str(latest_commit or "Unavailable")
                    )

                    commit_df = prepare_commit_dataframe(
                        commit_activity
                    )

                    if not commit_df.empty:

                        st.subheader(
                            "Monthly Commit Activity"
                        )

                        st.line_chart(
                            commit_df.set_index("Month")["Commits"]
                        )

                        st.subheader(
                            "Monthly Commit Details"
                        )

                        st.dataframe(
                            commit_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        st.metric(
                            "Commits in Displayed Months",
                            int(commit_df["Commits"].sum())
                        )

                    else:

                        st.info(
                            "Monthly commit information is unavailable."
                        )

                    st.caption(
                        "Commit analysis uses the latest 100 commits "
                        "retrieved from GitHub. Monthly counts are based "
                        "on the fetched commits, not the repository's "
                        "complete lifetime commit history."
                    )

                else:

                    st.warning(
                        commit_activity.get(
                            "message",
                            "Commit activity information is unavailable."
                        )
                    )

                # =================================================
                # DOWNLOADABLE HEALTH REPORT
                # =================================================

                st.markdown("---")
                st.header("📥 Download Repository Health Report")

                commit_df = prepare_commit_dataframe(
                    commit_activity
                )

                monthly_commit_summary = ""

                if not commit_df.empty:

                    monthly_commit_summary = " | ".join(
                        f"{row['Month']}: {int(row['Commits'])}"
                        for _, row in commit_df.iterrows()
                    )

                report_data = {
                    "Repository": repo_data.get("name", "Unknown"),
                    "GitHub URL": repo_url.strip(),
                    "ML Health Classification": health,
                    "Prediction Confidence (%)": confidence,
                    "GitHealth Score": githealth_score,
                    "Score Category": score_category,
                    "Stars": repo_data.get("stars", 0),
                    "Forks": repo_data.get("forks", 0),
                    "Open Issues": repo_data.get("issues", 0),
                    "Watchers": repo_data.get("watchers", 0),
                    "Repository Age (Days)": repo_data.get("age", 0),
                    "Days Since Last Update": repo_data.get("days", 0),
                    "Language": repo_data.get("language"),
                    "Has License": repo_data.get("has_license", False),
                    "Archived": repo_data.get("archived", False),
                    "Activity Score": score_breakdown["Repository Activity"],
                    "Engagement Score": score_breakdown["Community Engagement"],
                    "Maintenance Score": score_breakdown["Maintenance Status"],
                    "License Score": score_breakdown["License Availability"],
                    "Repository Status Score": score_breakdown["Repository Status"],
                    "Recent Commits Fetched": commit_activity.get(
                        "recent_commits_fetched", 0
                    ),
                    "Latest Commit Date": commit_activity.get(
                        "last_commit_date"
                    ),
                    "Monthly Commit Activity": monthly_commit_summary,
                    "Risk Alerts": " | ".join(alerts) if alerts else "No alerts"
                }

                report_df = pd.DataFrame([report_data])

                csv_report = report_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Health Report (CSV)",
                    data=csv_report,
                    file_name="githealth_repository_report.csv",
                    mime="text/csv"
                )

        except Exception as e:

            st.error(
                "An error occurred during repository analysis."
            )

            st.exception(e)


# ============================================================
# REPOSITORY HISTORY
# ============================================================

st.markdown("---")
st.header("📚 Repository Analysis History")

if HISTORY_AVAILABLE:

    try:

        history_df = get_history()

        if not history_df.empty:

            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True
            )

            history_csv = history_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Analysis History (CSV)",
                data=history_csv,
                file_name="githealth_history.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "No analysis history available. "
                "Analyze a repository to create history."
            )

    except Exception as e:

        st.warning(
            f"Unable to load analysis history: {e}"
        )

else:

    st.warning(
        "History module is unavailable. "
        "Check app/history.py."
    )


# ============================================================
# REPOSITORY TREND ANALYSIS
# ============================================================

st.markdown("---")
st.header("📈 Repository Trend Analysis")

if HISTORY_AVAILABLE:

    try:

        trend_history = get_history()

        if not trend_history.empty:

            repositories = sorted(
                trend_history["repository"]
                .dropna()
                .unique()
                .tolist()
            )

            selected_repo = st.selectbox(
                "Select Repository for Trend Analysis",
                repositories
            )

            repo_trend = trend_history[
                trend_history["repository"] == selected_repo
            ].copy()

            repo_trend = repo_trend.sort_values("id")

            st.write(
                f"Showing analysis history for **{selected_repo}**"
            )

            if len(repo_trend) >= 2:

                chart_data = repo_trend[
                    ["stars", "forks", "open_issues"]
                ].copy()

                chart_data.columns = [
                    "Stars",
                    "Forks",
                    "Open Issues"
                ]

                st.subheader("Repository Metric Trends")

                st.line_chart(chart_data)

                st.subheader(
                    "Health Classification History"
                )

                st.dataframe(
                    repo_trend[
                        [
                            "date_time",
                            "health",
                            "stars",
                            "forks",
                            "open_issues"
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "At least two analyses of the same repository "
                    "are required to display trends."
                )

        else:

            st.info(
                "No repository trend data is available yet."
            )

    except Exception as e:

        st.warning(
            f"Unable to display repository trends: {e}"
        )

else:

    st.info("History module is unavailable.")


# ============================================================
# DATASET INFORMATION
# ============================================================

st.markdown("---")
st.header("📂 Dataset Information")

if os.path.exists(DATASET_PATH):

    try:

        dataset = pd.read_csv(DATASET_PATH)

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Dataset Records",
            len(dataset)
        )

        col2.metric(
            "Total Dataset Features",
            len(dataset.columns)
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            dataset.head(10),
            use_container_width=True
        )

        st.subheader("Health Class Distribution")

        possible_labels = [
            column for column in dataset.columns
            if column.lower() in [
                "health",
                "health_status",
                "health_label",
                "label"
            ]
        ]

        if possible_labels:

            label_column = possible_labels[0]

            st.bar_chart(
                dataset[label_column].value_counts()
            )

        else:

            st.info(
                "Health label column was not detected automatically."
            )

    except Exception as e:

        st.warning(
            f"Unable to read dataset: {e}"
        )

else:

    st.warning("Dataset file was not found.")


# ============================================================
# MACHINE LEARNING MODEL INFORMATION
# ============================================================

st.markdown("---")
st.header("🧠 Machine Learning Model Information")

st.write("**Algorithm:** Random Forest Classifier")

st.write("**Input Features:**")

st.write(
    """
    1. Stars
    2. Forks
    3. Open Issues
    4. Watchers
    5. Repository Age
    6. Days Since Last Update
    7. Has License
    8. Archived
    """
)

st.write("**Output:** Repository Health Classification")

st.write(
    """
    - Healthy
    - Moderate
    - At Risk
    """
)

st.caption(
    "Model performance depends on the quality, size, and "
    "representativeness of the training dataset."
)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "GitHealth | Open-Source Repository Health Classification System"
)

st.caption(
    "Developed using Python, Streamlit, GitHub REST API and Machine Learning."
)
