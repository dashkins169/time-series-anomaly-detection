from contextlib import contextmanager

from flask import Flask, jsonify, render_template, request
from datetime import datetime, timedelta
import pandas as pd
import json
import sqlite3
from pathlib import Path

from app.storage import AnalysisRepository
from app.analysis.errors import AnalysisInputError
from app.analysis.service import AnalysisService

# создаем приложение
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

@contextmanager
def open_repository():
    # открываем базу для одного запроса
    db = sqlite3.connect(Path(app.root_path) / "analysis.db")
    try:
        repository = AnalysisRepository(db)
        repository.create_table()
        yield repository
    finally:
        db.close()


# сообщаем о слишком большом файле
@app.errorhandler(413)
def file_too_large(error):
    return "размер файла превышает 10 мб", 413

# главная страница по адресу /.
@app.route("/")
def index():
    return render_template("upload.html")

# при открытии /analysis запускается анализ демонстрационного ряда
@app.route("/analysis")
def analysis():

    # пример из кода
    start = datetime(2024, 1, 1)
    values: list[float] = [
        10.0,
        10.2,
        9.9,
        10.1,
        35.0,
        10.0,
        10.1,
        10.0,
        9.8,
        10.2,
        10.0,
        10.1,
        24.5,
        25.0,
        24.8,
        25.2,
        24.9,
        25.1,
        25.0,
        24.7,
    ]
    # для каждого значения создаём запись с датой, шаг между точками - час
    records = [
        {
            "timestamp": (start + timedelta(hours=index)).isoformat(),
            "value": value,
        }
        for index, value in enumerate(values)
    ]

    # сервис подготавливает ряд и запускает анализ
    service = AnalysisService()
    try:
        result = service.analyze(records, include_data=True)
    except AnalysisInputError as error:
        return jsonify(error.to_dict()), 400

    return jsonify(result)

@app.route("/upload", methods=["POST"])
def upload():
    # получаем файл из формы
    file = request.files.get("file")

    if file is None or file.filename == "":
        return "файл не выбран", 400

    try:
        data = pd.read_csv(file)
    except pd.errors.EmptyDataError:
        return "файл пустой", 400
    except (pd.errors.ParserError, UnicodeDecodeError):
        return "не удалось прочитать CSV, проверьте формат и кодировку UTF-8", 400

    # проверяем, что в файле есть строки с данными
    if data.empty:
        return "в файле нет наблюдений", 400

    # проверяем наличие необходимых столбцов
    missing_columns = {"timestamp", "value"} - set(data.columns)
    if missing_columns:
        return f"в файле отсутствуют столбцы: {', '.join(sorted(missing_columns))}", 400

    # сервис подготавливает ряд и запускает анализ
    service = AnalysisService()
    try:
        result = service.analyze(data, include_data=True)
    except AnalysisInputError as error:
        return jsonify(error.to_dict()), 400

    # сохраняем результат анализа
    with open_repository() as repository:
        result_json = json.dumps(result, ensure_ascii=False)
        repository.save_run(file.filename, result_json)

    return jsonify(result)

# возвращаем список сохраненных запусков
@app.route("/history")
def history():
    with open_repository() as repository:
        runs = repository.get_runs()
    return jsonify(runs)

@app.route("/history/<int:run_id>")
def history_detail(run_id):
    with open_repository() as repository:
        run = repository.get_run(run_id)
    if run is None:
        return jsonify({"error": "запуск не найден"}), 404
    result = json.loads(run[3])
    return jsonify(result)