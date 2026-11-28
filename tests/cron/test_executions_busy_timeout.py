"""The cron execution ledger waits out a busy drive instead of failing a fire's hand-over."""
import sqlite3
import threading

from cron import executions


def test_ledger_connection_waits_30_seconds_for_the_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    conn = executions._connect()
    try:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30_000
    finally:
        conn.close()


def test_a_writer_blocked_briefly_by_another_commit_succeeds(monkeypatch, tmp_path):
    db = tmp_path / "cron" / "executions.db"
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", db)
    executions._connect().close()  # create the schema

    holder = sqlite3.connect(db, timeout=1, check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")  # hold the write lock, as a slow fsync'ing commit would
    release = threading.Timer(6.0, holder.commit)  # longer than the old 5 s default
    release.start()
    try:
        conn = executions._connect()
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS probe (x INTEGER)")
            conn.execute("INSERT INTO probe VALUES (1)")
        conn.close()
    finally:
        release.join()
        holder.close()
