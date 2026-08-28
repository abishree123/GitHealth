import requests
import pandas as pd
import time
import os
from dotenv import load_dotenv

# Load .env
load_dotenv()

TOKEN = os.getenv("GITHUB_TOKEN")

headers = {
    "Accept": "application/vnd.github+json"
}

if TOKEN:
    headers["Authorization"] = f"Bearer {TOKEN}"


# ==========================================
# Repository Search Groups
# ==========================================

groups = [

    (
        "Healthy",
        "stars:>50000 pushed:>2025-01-01 archived:false",
        35
    ),

    (
        "Moderate",
        "stars:1000..50000 pushed:>2025-01-01 archived:false",
        35
    ),

    (
        "At Risk",
        "stars:<100 pushed:<2024-01-01 archived:false",
        30
    )

]


# ==========================================
# Collect Data
# ==========================================

repositories = []
visited = set()

for category, query, target in groups:

    print("\n" + "=" * 60)
    print(f"Collecting {category} repositories")
    print("=" * 60)

    page = 1
    count = 0

    while count < target:

        url = (
            "https://api.github.com/search/repositories"
            f"?q={query}"
            "&sort=updated"
            "&order=desc"
            f"&page={page}"
            "&per_page=30"
        )

        response = requests.get(
            url,
            headers=headers
        )

        if response.status_code != 200:

            print("\nGitHub API Error")
            print("Status Code:", response.status_code)
            print(response.text)

            break

        items = response.json().get("items", [])

        if not items:

            print("No more repositories found.")
            break


        for repo in items:

            name = repo["full_name"]

            # Avoid duplicates
            if name in visited:
                continue

            visited.add(name)


            # Get detailed repository information
            detail_url = (
                f"https://api.github.com/repos/{name}"
            )

            detail_response = requests.get(
                detail_url,
                headers=headers
            )

            if detail_response.status_code != 200:

                print("Failed:", name)
                continue

            data = detail_response.json()


            # Store data
            repositories.append({

                "Repository":
                    data["full_name"],

                "Stars":
                    data["stargazers_count"],

                "Forks":
                    data["forks_count"],

                "Open_Issues":
                    data["open_issues_count"],

                "Watchers":
                    data["subscribers_count"],

                "Size_KB":
                    data["size"],

                "Language":
                    data["language"],

                "Default_Branch":
                    data["default_branch"],

                "License":
                    data["license"]["name"]
                    if data["license"]
                    else "No License",

                "Archived":
                    data["archived"],

                "Visibility":
                    data["visibility"],

                "Created_At":
                    data["created_at"],

                "Updated_At":
                    data["updated_at"]

            })


            count += 1

            print(
                f"{category}: "
                f"{count}/{target} - "
                f"{name}"
            )

            time.sleep(0.3)


            if count >= target:
                break


        page += 1


# ==========================================
# Save Dataset
# ==========================================

df = pd.DataFrame(repositories)

print("\n" + "=" * 60)
print("TOTAL REPOSITORIES:", len(df))
print("=" * 60)

os.makedirs("data", exist_ok=True)

df.to_csv(
    "data/repositories.csv",
    index=False
)

print("\nDataset saved successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 repositories:")
print(
    df[
        [
            "Repository",
            "Stars",
            "Forks",
            "Open_Issues"
        ]
    ].head()
)