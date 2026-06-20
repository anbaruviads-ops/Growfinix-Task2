import sqlite3

DB_NAME = "fake_news.db"

def init_db():

    conn = sqlite3.connect(DB_NAME)

    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text TEXT,
        prediction TEXT,
        confidence REAL
    )
    """)

    conn.commit()
    conn.close()


def save_prediction(text, prediction, confidence):

    conn = sqlite3.connect(DB_NAME)

    cur = conn.cursor()

    cur.execute("""
    INSERT INTO predictions(text,prediction,confidence)
    VALUES(?,?,?)
    """,
    (text,prediction,confidence))

    conn.commit()
    conn.close()


def get_stats():

    conn = sqlite3.connect(DB_NAME)

    cur = conn.cursor()

    cur.execute("""
    SELECT prediction, COUNT(*)
    FROM predictions
    GROUP BY prediction
    """)

    data = cur.fetchall()

    conn.close()

    return data