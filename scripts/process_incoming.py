# обработка новых csv и перенос успешно сохраненных файлов

import hashlib
import io
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from app.analysis.errors import AnalysisInputError
from app.analysis.service import AnalysisService
from app.storage import AnalysisRepository


# обрабатываем содержимое файла и сохраняем независимую копию

def process_incoming_file(csv_path, db_path, processed_dir):
    try:
        content = csv_path.read_bytes()
        file_hash = hashlib.sha256(content).hexdigest()
        db = sqlite3.connect(db_path, timeout=30)
        try:
            repository = AnalysisRepository(db)
            repository.create_table()
            run_id = repository.find_incoming_run(file_hash)
            created = False
            if run_id is None:
                data = pd.read_csv(io.BytesIO(content))
                result = AnalysisService().analyze(data, include_data=True)
                run_id, created = repository.save_incoming_run(
                    csv_path.name, json.dumps(result, ensure_ascii=False), file_hash
                )
        finally:
            db.close()

        # записываем именно те байты, которые были проанализированы
        destination = processed_dir / f"{run_id}_{file_hash}.csv"
        try:
            with destination.open("xb") as archive:
                archive.write(content)
        except FileExistsError:
            if hashlib.sha256(destination.read_bytes()).hexdigest() != file_hash:
                raise FileExistsError(f"проверьте файл в processed: {destination.name}")

        # не удаляем входящий файл, если его содержимое изменилось
        if csv_path.read_bytes() != content:
            raise ValueError("исходный файл изменился во время обработки")
        csv_path.unlink()
        print(f"{'обработан' if created else 'уже обработан'}: {csv_path.name}, id: {run_id}")
        return True
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError,
            pd.errors.ParserError, AnalysisInputError, sqlite3.Error, ValueError) as error:
        print(f"не удалось обработать {csv_path.name}: {error}", file=sys.stderr)
        return False


# блокировка освобождается системой при завершении процесса

def main():
    project_root = Path(__file__).resolve().parent.parent
    incoming_dir = project_root / "data" / "incoming"
    processed_dir = project_root / "data" / "processed"
    incoming_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    db_path = project_root / "app" / "analysis.db"
    lock_db = sqlite3.connect(incoming_dir / ".processing-lock.db", timeout=0)
    try:
        try:
            lock_db.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            print(f"обработка уже запущена или база блокировки недоступна: {error}", file=sys.stderr)
            return 1
        failed = False
        for csv_path in sorted(incoming_dir.glob("*.csv")):
            if csv_path.is_file() and not process_incoming_file(csv_path, db_path, processed_dir):
                failed = True
        return 1 if failed else 0
    finally:
        lock_db.close()


if __name__ == "__main__":
    sys.exit(main())
