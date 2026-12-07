import sqlite3
from contextlib import closing
from datetime import datetime


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS detections
        (id INTEGER PRIMARY KEY, timestamp TEXT, number TEXT, raw TEXT, detection REAL,
         ocr REAL, source TEXT, frame_ms REAL, vehicle TEXT)""")
    return db


def save(path, records, source):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with closing(connect(path)) as db, db:
        db.executemany("""INSERT INTO detections(timestamp,number,raw,detection,ocr,source,frame_ms,vehicle)
            VALUES (:timestamp,:number,:raw,:detection,:ocr,:source,:frame_ms,:vehicle)""",
            (dict(row, timestamp=stamp, source=source) for row in records))


def history(path):
    if not path.exists():
        return []
    with closing(connect(path)) as db:
        return [dict(row) for row in db.execute("SELECT * FROM detections ORDER BY id DESC")]


def delete(path, record_id=None):
    with closing(connect(path)) as db, db:
        if record_id is None:
            db.execute("DELETE FROM detections")
        else:
            db.execute("DELETE FROM detections WHERE id=?", (record_id,))

