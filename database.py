import sqlite3


DB_PATH = "users.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            role TEXT DEFAULT 'doctor'
        )
        """
    )

    columns = [row["name"] for row in cur.execute("PRAGMA table_info(users)").fetchall()]
    if "role" not in columns:
        cur.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'doctor'")

    cur.execute("SELECT * FROM users WHERE username = ?", ("admin",))
    admin_user = cur.fetchone()

    if admin_user is None:
        cur.execute(
            "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
            ("admin", "admin", "admin"),
        )
    else:
        cur.execute("UPDATE users SET role = ? WHERE username = ?", ("admin", "admin"))

    conn.commit()
    conn.close()
