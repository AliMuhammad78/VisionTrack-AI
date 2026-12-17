import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "database/visiontrack.db"


def connect_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def init_db():

    conn = connect_db()

    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS processing_runs (
                id TEXT PRIMARY KEY,
                video_name TEXT NOT NULL,
                video_path TEXT NOT NULL,
                camera_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                status TEXT DEFAULT 'pending',
                output_path TEXT,
                error TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS crossing_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                event_type TEXT NOT NULL
                    CHECK(event_type IN ('ENTRY', 'EXIT')),
                frame_number INTEGER NOT NULL,
                video_time_s REAL NOT NULL,
                snapshot_path TEXT,
                FOREIGN KEY (run_id)
                    REFERENCES processing_runs(id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_events_run
            ON crossing_events(run_id);
        """)

        conn.commit()

        print("Database initialized successfully.")

        tables = conn.execute("""
            SELECT name FROM sqlite_master
            WHERE type = 'table'
        """).fetchall()

        print("\nDatabase tables:")

        for table in tables:
            print(table["name"])

    finally:
        conn.close()


if __name__ == "__main__":
    init_db()