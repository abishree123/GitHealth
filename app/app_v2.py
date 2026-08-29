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
# IMPORT GITHUB API
# ============================================================

sys.path.append(os.path.abspath("."))

try:
    from utils.github_api import fetch_repository
except Exception as e:
    st.error("❌ Could not load GitHub API module.")
    st.code(str(e))
    st.stop()

# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = "models/githealth_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"

try:
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

except Exception as e:
    st.error("❌ Model loading failed.")
    st.code(str(e))
    st.stop()

# ============================================================
# HEADER
# ============================================================

st.title("💻 GitHealth")

st.subheader(
    "Open-Source Project Health & Failure Prediction"
)

st.write(
    "Enter a GitHub repository URL. GitHealth automatically "
    "collects repository metrics and predicts its health."
)

st.divider()

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("💻 GitHealth")

st.sidebar.write(
    "### Prediction Classes"
)

st.sidebar.success("🟢 Healthy")
st.sidebar.warning("🟡 Moderate")
st.sidebar.error("🔴 At Risk")

st.sidebar.info(
    """
    GitHealth uses GitHub repository activity,
    popularity and maintenance metrics to
    predict project health.
    """
)

# ============================================================
# GITHUB URL INPUT
# ============================================================

st.header("🔗 GitHub Repository")

repo_url = st.text_input(
    "Enter GitHub Repository URL",
    placeholder="https://github.com/owner/repository"
)

st.caption(
    "Example: https://github.com/tensorflow/tensorflow"
)

# ============================================================
# ANALYZE BUTTON
# ============================================================

analyze = st.button(
    "🚀 Analyze Repository",
    use_container_width=True
)

# ============================================================
# ANALYSIS
# ============================================================

if analyze:

    # --------------------------------------------------------
    # Validate URL
    # --------------------------------------------------------

    if not repo_url.strip():

        st.warning(
            "⚠️ Please enter a GitHub repository URL."
        )

        st.stop()

    if "github.com/" not in repo_url:

        st.error(
            "❌ Invalid GitHub URL."
        )

        st.info(
            "Use a URL like: https://github.com/owner/repository"
        )

        st.stop()

    # --------------------------------------------------------
    # Fetch repository
    # --------------------------------------------------------

    with st.spinner(
        "🔄 Fetching repository information from GitHub..."
    ):

        try:

            repo_data = fetch_repository(repo_url)

        except Exception as e:

            st.error(
                "❌ Failed to fetch repository information."
            )

            st.code(str(e))

            st.stop()

    # --------------------------------------------------------
    # Check response
    # --------------------------------------------------------

    if not repo_data:

        st.error(
            "❌ No repository data received."
        )

        st.stop()

    # ========================================================
    # DISPLAY REPOSITORY
    # ========================================================

    st.success(
        "✅ Repository data fetched successfully!"
    )

    st.divider()

    st.header(
        f"📦 {repo_data.get('name', 'Repository')}"
    )

    # ========================================================
    # REPOSITORY METRICS
    # ========================================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "⭐ Stars",
            f"{repo_data.get('stars', 0):,}"
        )

    with col2:

        st.metric(
            "🍴 Forks",
            f"{repo_data.get('forks', 0):,}"
        )

    with col3:

        st.metric(
            "🐛 Open Issues",
            f"{repo_data.get('issues', 0):,}"
        )

    with col4:

        st.metric(
            "👀 Watchers",
            f"{repo_data.get('watchers', 0):,}"
        )

    # ========================================================
    # SECOND ROW
    # ========================================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "📅 Repository Age",
            f"{repo_data.get('age', 0):.1f} years"
        )

    with col2:

        st.metric(
            "⏱️ Days Since Update",
            f"{repo_data.get('days', 0):,}"
        )

    with col3:

        st.metric(
            "💻 Language",
            repo_data.get('language') or "Unknown"
        )

    with col4:

        license_status = (
            "Yes"
            if repo_data.get("has_license")
            else "No"
        )

        st.metric(
            "📜 License",
            license_status
        )

    # ========================================================
    # MODEL INPUT
    # ========================================================

    input_data = pd.DataFrame([{

        "Stars":
            repo_data.get("stars", 0),

        "Forks":
            repo_data.get("forks", 0),

        "Open_Issues":
            repo_data.get("issues", 0),

        "Watchers":
            repo_data.get("watchers", 0),

        "Repository_Age":
            repo_data.get("age", 0),

        "Days_Since_Last_Update":
            repo_data.get("days", 0),

        "Has_License":
            1 if repo_data.get("has_license") else 0,

        "Archived":
            1 if repo_data.get("archived") else 0
    }])

    # ========================================================
    # PREDICTION
    # ========================================================

    try:

        prediction = model.predict(
            input_data
        )[0]

        health = encoder.inverse_transform(
            [prediction]
        )[0]

        probabilities = model.predict_proba(
            input_data
        )[0]

    except Exception as e:

        st.error(
            "❌ Prediction failed."
        )

        st.code(str(e))

        st.stop()

    # ========================================================
    # RESULT
    # ========================================================

    st.divider()

    st.header(
        "🎯 GitHealth Prediction"
    )

    if health == "Healthy":

        st.success(
            "🟢 HEALTHY"
        )

        st.write(
            "This repository appears to be active "
            "and well maintained."
        )

    elif health == "Moderate":

        st.warning(
            "🟡 MODERATE"
        )

        st.write(
            "This repository shows some warning signs. "
            "It should be monitored."
        )

    elif health == "At Risk":

        st.error(
            "🔴 AT RISK"
        )

        st.write(
            "This repository shows signs of low activity "
            "or possible project health problems."
        )

    # ========================================================
    # CONFIDENCE
    # ========================================================

    st.subheader(
        "📊 Prediction Confidence"
    )

    probability_df = pd.DataFrame({

        "Health": encoder.classes_,

        "Probability": probabilities * 100
    })

    probability_df["Probability"] = (
        probability_df["Probability"].round(2)
    )

    st.bar_chart(
        probability_df.set_index("Health")
    )

    st.dataframe(
        probability_df,
        use_container_width=True,
        hide_index=True
    )

    # ========================================================
    # INPUT DATA
    # ========================================================

    with st.expander(
        "🔎 View Metrics Used for Prediction"
    ):

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

# ============================================================
# DATASET INFORMATION
# ============================================================

st.divider()

st.header(
    "📁 GitHealth Dataset"
)

DATASET_PATH = "data/health_dataset.csv"

if os.path.exists(DATASET_PATH):

    try:

        df = pd.read_csv(
            DATASET_PATH
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Repositories",
                len(df)
            )

        with col2:

            st.metric(
                "Dataset Features",
                len(df.columns)
            )

        with col3:

            if "Health" in df.columns:

                st.metric(
                    "Health Classes",
                    df["Health"].nunique()
                )

        # ----------------------------------------------------
        # Distribution
        # ----------------------------------------------------

        if "Health" in df.columns:

            st.subheader(
                "📊 Dataset Health Distribution"
            )

            health_counts = (
                df["Health"]
                .value_counts()
            )

            st.bar_chart(
                health_counts
            )

        # ----------------------------------------------------
        # Dataset preview
        # ----------------------------------------------------

        with st.expander(
            "📄 View Dataset"
        ):

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:

        st.error(
            "Could not read dataset."
        )

        st.code(str(e))

else:

    st.warning(
        "⚠️ health_dataset.csv not found."
    )

# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.header(
    "🤖 Machine Learning Model"
)

col1, col2, col3 = st.columns(3)

with col1:

    st.info(
        "**Algorithm**\n\n"
        "Random Forest Classifier"
    )

with col2:

    st.info(
        "**Classes**\n\n"
        "Healthy • Moderate • At Risk"
    )

with col3:

    st.info(
        "**Features**\n\n"
        "8 Repository Metrics"
    )

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "GitHealth | Open-Source Project Health & Failure Prediction System"
)