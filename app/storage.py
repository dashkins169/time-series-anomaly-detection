from datetime import datetime, timezone


class AnalysisRepository:
    def __init__(self, db):
        self.db = db
        self.create_table()

    def create_table(self):
        self.db.execute('''
            CREATE TABLE IF NOT EXISTS analysis_runs (
                id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
        ''')
        self.db.execute('''
            CREATE TABLE IF NOT EXISTS processed_files (
                file_hash TEXT PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES analysis_runs(id)
            )
        ''')
        self.db.commit()

    def _save_run(self, filename: str, result_json: str):
        cursor = self.db.execute(
            'INSERT INTO analysis_runs (created_at, filename, result_json) VALUES (?, ?, ?)',
            (datetime.now(timezone.utc).isoformat(), filename, result_json)
        )
        return cursor.lastrowid

    def save_run(self, filename: str, result_json: str) -> int:
        run_id = self._save_run(filename, result_json)
        self.db.commit()
        return run_id

    def find_incoming_run(self, file_hash):
        row = self.db.execute(
            'SELECT run_id FROM processed_files WHERE file_hash = ?', (file_hash,)
        ).fetchone()
        return row[0] if row else None

    def save_incoming_run(self, filename, result_json, file_hash):
        try:
            self.db.execute('BEGIN IMMEDIATE')
            existing = self.db.execute(
                'SELECT run_id FROM processed_files WHERE file_hash = ?', (file_hash,)
            ).fetchone()
            if existing:
                self.db.commit()
                return existing[0], False
            run_id = self._save_run(filename, result_json)
            self.db.execute(
                'INSERT INTO processed_files (file_hash, run_id) VALUES (?, ?)',
                (file_hash, run_id)
            )
            self.db.commit()
            return run_id, True
        except Exception:
            self.db.rollback()
            raise

    def get_runs(self):
        cursor = self.db.execute('''
            SELECT id, created_at, filename
            FROM analysis_runs
            ORDER BY id DESC''')
        return cursor.fetchall()

    def get_run(self, run_id: int):
        cursor = self.db.execute('SELECT * FROM analysis_runs WHERE id = ?', (run_id,))
        return cursor.fetchone()
