
import requests
import os
from datetime import datetime, timezone
from dotenv import load_dotenv

# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

HEADERS = {
    "Accept": "application/vnd.github+json"
}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"


# ============================================================
# DATE CONVERSION
# ============================================================

def parse_github_date(date_string):

    if not date_string:
        return None

    try:
        return datetime.fromisoformat(
            date_string.replace("Z", "+00:00")
        )

    except (ValueError, TypeError):
        return None


# ============================================================
# COMMIT ACTIVITY ANALYSIS
# ============================================================

def fetch_commit_activity(owner, repo_name):

    now = datetime.now(timezone.utc)

    monthly_counts = {}

    # Prepare last 12 calendar months

    for offset in range(11, -1, -1):

        year = now.year
        month = now.month - offset

        while month <= 0:
            month += 12
            year -= 1

        month_key = f"{year}-{month:02d}"

        monthly_counts[month_key] = 0

    url = (
        f"https://api.github.com/repos/"
        f"{owner}/{repo_name}/commits"
    )

    try:

        response = requests.get(
            url,
            headers=HEADERS,
            params={"per_page": 100},
            timeout=20
        )

        if response.status_code != 200:

            return {
                "available": False,
                "message": (
                    f"GitHub API Error: {response.status_code}"
                ),
                "recent_commits_fetched": 0,
                "last_commit_date": None,
                "monthly_commits": monthly_counts
            }

        commits = response.json()

        last_commit_date = None

        for item in commits:

            commit_info = item.get("commit", {})
            author_info = commit_info.get("author") or {}

            commit_date = parse_github_date(
                author_info.get("date")
            )

            if not commit_date:
                continue

            if (
                last_commit_date is None
                or commit_date > last_commit_date
            ):
                last_commit_date = commit_date

            month_key = commit_date.strftime("%Y-%m")

            if month_key in monthly_counts:

                monthly_counts[month_key] += 1

        return {

            "available": True,

            "message": "Commit activity fetched successfully",

            "recent_commits_fetched": len(commits),

            "last_commit_date": (
                last_commit_date.strftime("%Y-%m-%d %H:%M UTC")
                if last_commit_date
                else None
            ),

            "monthly_commits": monthly_counts

        }

    except requests.exceptions.RequestException as e:

        return {

            "available": False,

            "message": str(e),

            "recent_commits_fetched": 0,

            "last_commit_date": None,

            "monthly_commits": monthly_counts

        }


# ============================================================
# FETCH REPOSITORY DETAILS
# ============================================================

def fetch_repository(repo_url):

    try:

        # ----------------------------------------------------
        # EXTRACT OWNER AND REPOSITORY
        # ----------------------------------------------------

        repo_url = repo_url.strip().rstrip("/")

        if "github.com/" not in repo_url:

            return None

        repo_path = repo_url.split("github.com/")[1]

        parts = repo_path.split("/")

        if len(parts) < 2:

            return None

        owner = parts[0]

        repo_name = parts[1]

        repo_name = repo_name.replace(".git", "")

        # ----------------------------------------------------
        # GITHUB REPOSITORY API
        # ----------------------------------------------------

        url = (
            f"https://api.github.com/repos/"
            f"{owner}/{repo_name}"
        )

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

        # ----------------------------------------------------
        # REPOSITORY AGE
        # ----------------------------------------------------

        created_at = parse_github_date(
            data["created_at"]
        )

        now = datetime.now(timezone.utc)

        age_days = (
            now - created_at
        ).days

        age_years = round(
            age_days / 365.25,
            1
        )

        # ----------------------------------------------------
        # DAYS SINCE LAST UPDATE
        # ----------------------------------------------------

        updated_at = parse_github_date(
            data["updated_at"]
        )

        days_since_update = (
            now - updated_at
        ).days

        # ----------------------------------------------------
        # LICENSE
        # ----------------------------------------------------

        has_license = (
            data.get("license") is not None
        )

        # ----------------------------------------------------
        # COMMIT ACTIVITY
        # ----------------------------------------------------

        commit_activity = fetch_commit_activity(
            owner,
            repo_name
        )

        # ----------------------------------------------------
        # RETURN ALL REPOSITORY INFORMATION
        # ----------------------------------------------------

        return {

            "name": data["full_name"],

            "stars": data["stargazers_count"],

            "forks": data["forks_count"],

            "issues": data["open_issues_count"],

            "watchers": data["subscribers_count"],

            "age": age_years,

            "days": days_since_update,

            "language": (
                data["language"]
                if data["language"]
                else "Unknown"
            ),

            "has_license": has_license,

            "archived": data["archived"],

            "commit_activity": commit_activity

        }

    except Exception as e:

        print(
            f"Error fetching repository: {e}"
        )

        return None
