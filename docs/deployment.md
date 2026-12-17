# Развёртывание

## Проверенное окружение

Проверено на Debian 12 ARM64, Python 3.11 и Gunicorn 27.0.1. Служба `time-series-anomaly-detection.service` запускает приложение на `127.0.0.1:8000`. Её unit-файл: `deploy/time-series-anomaly-detection.service`.

Проверены `systemctl stop`, `start`, `is-active` и ручной `restart`: после перезапуска служба была `active`. Главная страница и сохранённый результат `mixed.csv` открылись.

## Управление службой

Из корня проекта установите зависимости и скопируйте unit-файл:

```bash
.venv/bin/python -m pip install -r requirements.txt
sudo cp deploy/time-series-anomaly-detection.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now time-series-anomaly-detection.service
```

Для управления и проверки:

```bash
sudo systemctl stop time-series-anomaly-detection.service
sudo systemctl start time-series-anomaly-detection.service
sudo systemctl is-active time-series-anomaly-detection.service
```

Приложение доступно на `http://127.0.0.1:8000`. В unit-файле указаны пользователь `dasha` и каталог `/home/dasha/time-series-anomaly-detection`. На другой машине измените `User`, `WorkingDirectory` и пути в `ExecStart` под своё окружение.
