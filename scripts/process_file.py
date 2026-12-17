import sys
import pandas as pd
import json
import sqlite3
from pathlib import Path

from app.storage import AnalysisRepository
from app.analysis.service import AnalysisService
from app.analysis.errors import AnalysisInputError


def process_file(csv_path):

    try:
        data = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Файл не найден: {csv_path}")
        return
    except pd.errors.EmptyDataError:
        print(f"Файл пуст: {csv_path}")
        return
    except (pd.errors.ParserError, UnicodeDecodeError):
        print(f"Ошибка при разборе CSV-файла: {csv_path}")
        return
          
    service = AnalysisService()
    try:
        result = service.analyze(data, include_data=True)
    except AnalysisInputError as error:
        print(error)
        return

    project_root = Path(__file__).resolve().parent.parent
    db_path = project_root / "app" / "analysis.db"
    db = sqlite3.connect(db_path)

    try:
        repository = AnalysisRepository(db)
        result_json = json.dumps(result, ensure_ascii=False)
        run_id = repository.save_run(Path(csv_path).name, result_json)
    finally:
        db.close()

    print(f"анализ сохранён, id: {run_id}")
    return run_id


def main():

    if len(sys.argv) < 2:
        print("укажите путь к CSV-файлу")
        return 1

    csv_path = sys.argv[1]

    return 0 if process_file(csv_path) is not None else 1

if __name__ == "__main__":
    sys.exit(main())