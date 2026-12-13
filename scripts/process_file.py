# запуск обработки csv из командной строки, в дальнейшем по расписанию через cron

import sys
import pandas as pd
import json
import sqlite3
from pathlib import Path

from app.storage import AnalysisRepository
from app.analysis.service import AnalysisService
from app.analysis.errors import AnalysisInputError

# обрабатываем один файл и сохраняем результат
def process_file(csv_path):
    
    # читаем csv и показываем первые строки
    try:
        data = pd.read_csv(csv_path)
        print(data.head())
    except FileNotFoundError:
        print(f"Файл не найден: {csv_path}")
        return
    except pd.errors.EmptyDataError:
        print(f"Файл пуст: {csv_path}")
        return
    except (pd.errors.ParserError, UnicodeDecodeError):
        print(f"Ошибка при разборе CSV-файла: {csv_path}")
        return
          
    # сервис подготавливает ряд и запускает анализ
    service = AnalysisService()
    try:
        result = service.analyze(data, include_data=True)
    except AnalysisInputError as error:
        print(error)
        return

    # открываем базу и сохраняем результат
    project_root = Path(__file__).resolve().parent.parent
    db_path = project_root / "app" / "analysis.db"
    db = sqlite3.connect(db_path)

    try:
        repository = AnalysisRepository(db)
        repository.create_table()
        result_json = json.dumps(result, ensure_ascii=False)
        run_id = repository.save_run(Path(csv_path).name, result_json)
    finally:
        db.close()

    print(f"анализ сохранён, id: {run_id}")
    return run_id


# получаем путь из командной строки
def main():

    # проверяем, что путь передан
    if len(sys.argv) < 2:
        print("укажите путь к CSV-файлу")
        return 1
    
    # получаем путь к файлу из аргумента команды
    csv_path = sys.argv[1]

    # запускаем обработку файла
    return 0 if process_file(csv_path) is not None else 1

# запускаем функцию при вызове скрипта
if __name__ == "__main__":
    sys.exit(main())