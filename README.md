# TIPS-docker-optimized

Образ `mihaelbitno/full-pipeline:tips`: TIPS (зубы и номера зубов) и DentalSegmentator (челюсти и канал).
Это последняя версия пайплайна, которая считала зубы сетью TIPS.

## Запуск из CbctBatch

Приложение запускает образ с пакетным форматом:

```bash
-v hf://buckets/ВЛАДЕЛЕЦ/бакет:/data \
-v hf://buckets/ВЛАДЕЛЕЦ/tips-models:/models-tips:ro \
-v hf://buckets/ВЛАДЕЛЕЦ/dental-segmentator-models:/models-dental:ro \
-e CASES=случай1,случай2 -e INPUT_DIR=/data/input -e OUTPUT_DIR=/data/output \
mihaelbitno/full-pipeline:tips /home/user/entrypoint.sh
```

Снимок `случай1` берётся из `/data/input/случай1/scan.nii.gz`, маски пишутся в `/data/output/случай1/`:
`combined_labels.nii.gz`, `teeth_only.nii.gz`, `jaws_only.nii.gz`, последним — `status.json`.
Ошибка одного снимка пишется в его `status.json` и не мешает остальным.
Без `CASES` считается один снимок: `INPUT_DIR` → `OUTPUT_DIR` (по умолчанию `/input` → `/output`).
