
import sqlite3
import os
import pandas as pd

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DB_PATH = os.path.join(
    BASE_DIR, "data", "githealth_history.db"
)


def create_table():

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date_time TEXT,
            repository TEXT,
            github_url TEXT,
            health TEXT,
            stars INTEGER,
            forks INTEGER,
            open_issues INTEGER
        )
    """)

    conn.commit()
    conn.close()


def save_analysis(repo_data, repo_url, health):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO history (
            date_time,
            repository,
            github_url,
            health,
            stars,
            forks,
            open_issues
        )
        VALUES (
            datetime('now', 'localtime'),
            ?, ?, ?, ?, ?, ?
        )
    """, (
        repo_data.get("name", "Unknown"),
        repo_url,
        health,
        repo_data.get("stars", 0),
        repo_data.get("forks", 0),
        repo_data.get("issues", 0)
    ))

    conn.commit()
    conn.close()


def get_history():

    conn = sqlite3.connect(DB_PATH)

    df = pd.read_sql_query(
        "SELECT * FROM history ORDER BY id DESC",
        conn
    )

    conn.close()

    return df
