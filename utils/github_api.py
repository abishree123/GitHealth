
import requests
import os
from datetime import datetime, timezone
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

# GitHub API headers
HEADERS = {
    "Accept": "application/vnd.github+json"
}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"


def fetch_repository(repo_url):

    try:

        # --------------------------------------
        # Extract owner/repository
        # --------------------------------------

        repo_url = repo_url.strip().rstrip("/")

        if "github.com/" not in repo_url:
            return None

        repo_path = repo_url.split("github.com/")[1]

        parts = repo_path.split("/")

        if len(parts) < 2:
            return None

        owner = parts[0]
        repo_name = parts[1]

        # Remove .git if present
        repo_name = repo_name.replace(".git", "")

        # --------------------------------------
        # GitHub API
        # --------------------------------------

        url = f"https://api.github.com/repos/{owner}/{repo_name}"

        response = requests.get(
            url,
            headers=HEADERS,
            timeout=15
        )

        if response.status_code != 200:
            print(
                f"GitHub API Error: {response.status_code}"
            )
            return None

        data = response.json()

        # --------------------------------------
        # Repository age
        # --------------------------------------

        created_at = datetime.fromisoformat(
            data["created_at"].replace("Z", "+00:00")
        )

        now = datetime.now(timezone.utc)

        age_days = (
            now - created_at
        ).days

        age_years = round(
            age_days / 365.25,
            1
        )

        # --------------------------------------
        # Days since last update
        # --------------------------------------

        updated_at = datetime.fromisoformat(
            data["updated_at"].replace("Z", "+00:00")
        )

        days_since_update = (
            now - updated_at
        ).days

        # --------------------------------------
        # License
        # --------------------------------------

        has_license = (
            data["license"] is not None
        )

        # --------------------------------------
        # Return repository information
        # --------------------------------------

        return {

            "name": data["full_name"],

            "stars": data["stargazers_count"],

            "forks": data["forks_count"],

            "issues": data["open_issues_count"],

            "watchers": data["subscribers_count"],

            "age": age_years,

            "days": days_since_update,

            "language": data["language"]
            if data["language"]
            else "Unknown",

            "has_license": has_license,

            "archived": data["archived"]

        }

    except Exception as e:

        print(
            f"Error fetching repository: {e}"
        )

        return None

