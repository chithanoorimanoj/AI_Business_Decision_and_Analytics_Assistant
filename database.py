import sqlite3
import json
from datetime import datetime


DB_NAME = "business_history.db"


def initialize_database():

    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            created_at TEXT,
            summary TEXT,
            insights TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_analysis(filename, summary, insights):

    conn = sqlite3.connect(DB_NAME)

    conn.execute(
        """
        INSERT INTO analysis_history
        (filename, created_at, summary, insights)
        VALUES (?, ?, ?, ?)
        """,
        (
            filename,
            datetime.now().isoformat(timespec="seconds"),
            json.dumps(summary, default=str),
            insights
        )
    )

    conn.commit()
    conn.close()


def get_analysis_history():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.execute("""
        SELECT id, filename, created_at, insights
        FROM analysis_history
        ORDER BY id DESC
        LIMIT 20
    """)

    records = cursor.fetchall()

    conn.close()

    return records
