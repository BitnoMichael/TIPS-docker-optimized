#!/bin/bash
# Пакетный запуск TIPS в формате CbctBatch: CASES, INPUT_DIR, OUTPUT_DIR.
# При ошибке возвращает ненулевой код, только если не посчитался ни один снимок.
set -euo pipefail
exec python3 /home/user/batch.py
