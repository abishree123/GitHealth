
import streamlit as st
import pandas as pd
import joblib
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
os.chdir(BASE_DIR)

from utils.github_api import fetch_repository

MODEL_PATH = "models/githealth_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)

st.set_page_config(
    page_title="GitHealth Comparison",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Repository Comparison")
st.write("Compare the health of two GitHub repositories.")

repo1_url = st.text_input(
    "First Repository URL",
    placeholder="https://github.com/facebook/react"
)

repo2_url = st.text_input(
    "Second Repository URL",
    placeholder="https://github.com/microsoft/vscode"
)


def get_prediction(repo):

    input_data = pd.DataFrame([{
        "Stars": repo.get("stars", 0),
        "Forks": repo.get("forks", 0),
        "Open_Issues": repo.get("issues", 0),
        "Watchers": repo.get("watchers", 0),
        "Repository_Age": repo.get("age", 0),
        "Days_Since_Last_Update": repo.get("days", 0),
        "Has_License": 1 if repo.get("has_license") else 0,
        "Archived": 1 if repo.get("archived") else 0
    }])

    prediction = model.predict(input_data)[0]
    return encoder.inverse_transform([prediction])[0]


if st.button("Compare Repositories"):

    if not repo1_url.strip() or not repo2_url.strip():
        st.warning("Please enter both repository URLs.")

    elif repo1_url.strip() == repo2_url.strip():
        st.warning("Please enter two different repositories.")

    else:
        try:
            with st.spinner("Fetching repository details..."):

                repo1 = fetch_repository(repo1_url.strip())
                repo2 = fetch_repository(repo2_url.strip())

            if not repo1 or not repo2:
                st.error("Could not fetch one or both repositories.")

            else:
                health1 = get_prediction(repo1)
                health2 = get_prediction(repo2)

                st.success("Comparison completed!")

                st.subheader("Health Classification")

                col1, col2 = st.columns(2)

                with col1:
                    st.write("### Repository 1")
                    st.write(repo1.get("name", "Repository 1"))
                    st.metric("Health", health1)

                with col2:
                    st.write("### Repository 2")
                    st.write(repo2.get("name", "Repository 2"))
                    st.metric("Health", health2)

                st.divider()

                st.subheader("Metric Comparison")

                comparison = pd.DataFrame({
                    "Metric": [
                        "Stars",
                        "Forks",
                        "Open Issues",
                        "Watchers",
                        "Repository Age (Years)",
                        "Days Since Update"
                    ],
                    "Repository 1": [
                        repo1.get("stars", 0),
                        repo1.get("forks", 0),
                        repo1.get("issues", 0),
                        repo1.get("watchers", 0),
                        repo1.get("age", 0),
                        repo1.get("days", 0)
                    ],
                    "Repository 2": [
                        repo2.get("stars", 0),
                        repo2.get("forks", 0),
                        repo2.get("issues", 0),
                        repo2.get("watchers", 0),
                        repo2.get("age", 0),
                        repo2.get("days", 0)
                    ]
                })

                st.dataframe(
                    comparison,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Visual Comparison")

                chart_data = comparison.set_index("Metric")
                st.bar_chart(chart_data)

                st.info(
                    "Health classification is based on the existing "
                    "GitHealth Random Forest model."
                )

        except Exception as e:
            st.error("Comparison failed.")
            st.code(str(e))
