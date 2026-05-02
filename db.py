"""
db.py - SQLite persistence layer
"""
import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "learning_optimizer.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS activity_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            app_name TEXT,
            window_title TEXT,
            topic TEXT,
            activity_type TEXT,
            duration_seconds REAL DEFAULT 0
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS topic_state (
            topic TEXT PRIMARY KEY,
            belief_low REAL DEFAULT 0.6,
            belief_medium REAL DEFAULT 0.3,
            belief_high REAL DEFAULT 0.1,
            last_seen TEXT,
            total_time_seconds REAL DEFAULT 0,
            session_count INTEGER DEFAULT 0,
            forgetting_factor REAL DEFAULT 1.0
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS bandit_state (
            action TEXT PRIMARY KEY,
            total_reward REAL DEFAULT 0.0,
            pull_count INTEGER DEFAULT 0,
            last_updated TEXT
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            topic TEXT,
            action TEXT,
            reason TEXT,
            context_json TEXT,
            reward REAL DEFAULT 0.0,
            outcome TEXT DEFAULT 'pending'
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS tracking_state (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)

    # Default bandit arms
    actions = ["practice_topic", "watch_concept", "revise_topic", "take_break"]
    for action in actions:
        c.execute("""
            INSERT OR IGNORE INTO bandit_state (action, total_reward, pull_count, last_updated)
            VALUES (?, 0.0, 0, ?)
        """, (action, datetime.utcnow().isoformat()))

    # Default tracking state
    c.execute("INSERT OR IGNORE INTO tracking_state (key, value) VALUES ('is_tracking', 'false')")

    conn.commit()
    conn.close()


def log_activity(app_name, window_title, topic, activity_type, duration_seconds):
    conn = get_conn()
    conn.execute("""
        INSERT INTO activity_log (timestamp, app_name, window_title, topic, activity_type, duration_seconds)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (datetime.utcnow().isoformat(), app_name, window_title, topic, activity_type, duration_seconds))
    conn.commit()
    conn.close()


def get_recent_activities(limit=50):
    conn = get_conn()
    rows = conn.execute("""
        SELECT * FROM activity_log ORDER BY timestamp DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_topic_state(topic):
    conn = get_conn()
    row = conn.execute("SELECT * FROM topic_state WHERE topic = ?", (topic,)).fetchone()
    conn.close()
    return dict(row) if row else None


def upsert_topic_state(topic, belief_low, belief_medium, belief_high,
                        total_time_seconds, session_count, forgetting_factor):
    conn = get_conn()
    conn.execute("""
        INSERT INTO topic_state (topic, belief_low, belief_medium, belief_high,
            last_seen, total_time_seconds, session_count, forgetting_factor)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(topic) DO UPDATE SET
            belief_low=excluded.belief_low,
            belief_medium=excluded.belief_medium,
            belief_high=excluded.belief_high,
            last_seen=excluded.last_seen,
            total_time_seconds=excluded.total_time_seconds,
            session_count=excluded.session_count,
            forgetting_factor=excluded.forgetting_factor
    """, (topic, belief_low, belief_medium, belief_high,
          datetime.utcnow().isoformat(), total_time_seconds, session_count, forgetting_factor))
    conn.commit()
    conn.close()


def get_all_topic_states():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM topic_state").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_bandit_state():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM bandit_state").fetchall()
    conn.close()
    return {r["action"]: dict(r) for r in rows}


def update_bandit_arm(action, reward_delta):
    conn = get_conn()
    conn.execute("""
        UPDATE bandit_state
        SET total_reward = total_reward + ?,
            pull_count = pull_count + 1,
            last_updated = ?
        WHERE action = ?
    """, (reward_delta, datetime.utcnow().isoformat(), action))
    conn.commit()
    conn.close()


def save_recommendation(topic, action, reason, context_dict):
    conn = get_conn()
    cur = conn.execute("""
        INSERT INTO recommendations (timestamp, topic, action, reason, context_json)
        VALUES (?, ?, ?, ?, ?)
    """, (datetime.utcnow().isoformat(), topic, action, reason, json.dumps(context_dict)))
    rec_id = cur.lastrowid
    conn.commit()
    conn.close()
    return rec_id


def update_recommendation_outcome(rec_id, reward, outcome):
    conn = get_conn()
    conn.execute("""
        UPDATE recommendations SET reward=?, outcome=? WHERE id=?
    """, (reward, outcome, rec_id))
    conn.commit()
    conn.close()


def get_recent_recommendations(limit=10):
    conn = get_conn()
    rows = conn.execute("""
        SELECT * FROM recommendations ORDER BY timestamp DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def set_tracking_state(is_tracking: bool):
    conn = get_conn()
    conn.execute("UPDATE tracking_state SET value=? WHERE key='is_tracking'",
                 ('true' if is_tracking else 'false',))
    conn.commit()
    conn.close()


def get_tracking_state() -> bool:
    conn = get_conn()
    row = conn.execute("SELECT value FROM tracking_state WHERE key='is_tracking'").fetchone()
    conn.close()
    return row["value"] == "true" if row else False


def get_activity_summary():
    conn = get_conn()
    rows = conn.execute("""
        SELECT topic, activity_type,
               SUM(duration_seconds) as total_secs,
               COUNT(*) as count
        FROM activity_log
        GROUP BY topic, activity_type
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]
