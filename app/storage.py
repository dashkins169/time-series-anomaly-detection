from datetime import datetime, timezone


class AnalysisRepository:

    # три задачи:
    # - создать таблицу, если её ещё нет;
    # - сохранить запуск и вернуть его id;
    # - получить список запусков или один запуск по id.

    # | Поле | Тип | Что хранит |
    # |---|---|---|
    # | `id` | `INTEGER PRIMARY KEY` | Идентификатор запуска |
    # | `created_at` | `TEXT` | Дата и время запуска в ISO-формате |
    # | `filename` | `TEXT` | Имя загруженного файла |
    # | `result_json` | `TEXT` | Полный результат `AnalysisService` в формате JSON |

    def __init__(self, db):
        self.db = db

    # создаем таблицу для истории анализов
    def create_table(self):
        self.db.execute('''
            CREATE TABLE IF NOT EXISTS analysis_runs (
                id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
        ''')
        self.db.commit()
        
    # сохраняем результат и возвращаем id записи
    def save_run(self, filename: str, result_json: str) -> int:
        # сохраняем время в utc со смещением
        timestamp = datetime.now(timezone.utc).isoformat()
        cursor = self.db.execute(
            'INSERT INTO analysis_runs (created_at, filename, result_json) VALUES (?, ?, ?)',
            (timestamp, filename, result_json)
        )
        # подтверждаем запись в базе
        self.db.commit()
        return cursor.lastrowid

    # ищем уже обработанный файл по отпечатку
    def find_incoming_run(self, file_hash):
        self.db.execute('''
            CREATE TABLE IF NOT EXISTS processed_files (
                file_hash TEXT PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES analysis_runs(id)
            )
        ''')
        self.db.commit()
        row = self.db.execute(
            'SELECT run_id FROM processed_files WHERE file_hash = ?', (file_hash,)
        ).fetchone()
        return row[0] if row else None
    # сохраняем результат и отпечаток файла в одной транзакции
    def save_incoming_run(self, filename, result_json, file_hash):
        self.db.execute('''
            CREATE TABLE IF NOT EXISTS processed_files (
                file_hash TEXT PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES analysis_runs(id)
            )
        ''')
        self.db.commit()
        try:
            self.db.execute('BEGIN IMMEDIATE')
            existing = self.db.execute(
                'SELECT run_id FROM processed_files WHERE file_hash = ?', (file_hash,)
            ).fetchone()
            if existing:
                self.db.commit()
                return existing[0], False
            cursor = self.db.execute(
                'INSERT INTO analysis_runs (created_at, filename, result_json) VALUES (?, ?, ?)',
                (datetime.now(timezone.utc).isoformat(), filename, result_json)
            )
            run_id = cursor.lastrowid
            self.db.execute(
                'INSERT INTO processed_files (file_hash, run_id) VALUES (?, ?)',
                (file_hash, run_id)
            )
            self.db.commit()
            return run_id, True
        except Exception:
            self.db.rollback()
            raise
    # получаем список запусков от новых к старым
    def get_runs(self):
        cursor = self.db.execute('''
            SELECT id, created_at, filename
            FROM analysis_runs
            ORDER BY id DESC''')
        return cursor.fetchall()

    # получаем один запуск по id
    def get_run(self, run_id: int):
        cursor = self.db.execute('SELECT * FROM analysis_runs WHERE id = ?', (run_id,))
        return cursor.fetchone()
