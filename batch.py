"""
Пакетный запуск TIPS в формате CbctBatch.

Задача получает CASES (номера через запятую), INPUT_DIR и OUTPUT_DIR. Рабочий бакет
смонтирован в /data: снимок лежит в INPUT_DIR/<номер>/scan.nii.gz, результат пишется
в OUTPUT_DIR/<номер>/ (combined_labels.nii.gz, teeth_only.nii.gz, jaws_only.nii.gz и
последним status.json). Веса TIPS и DentalSegmentator берутся из /models-tips и
/models-dental. Без CASES считается один снимок: INPUT_DIR -> OUTPUT_DIR.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

HOME = '/home/user'
TIPS = os.path.join(HOME, 'TIPs')
DENTAL_VENV = os.path.join(HOME, 'dental-venv')
DENTAL_ROOT = os.path.join(HOME, 'dental-nnUNet-results')
DENTAL_DATASET = os.path.join(DENTAL_ROOT, 'Dataset112_DentalSegmentator')
WORK = os.path.join(HOME, 'work')
MODELS_TIPS = os.environ.get('MODELS_TIPS', '/models-tips')
MODELS_DENTAL = os.environ.get('MODELS_DENTAL', '/models-dental')

INPUT_DIR = os.environ.get('INPUT_DIR', '/input')
OUTPUT_DIR = os.environ.get('OUTPUT_DIR', '/output')

CHECKPOINT = None


def call(command, cwd=None, env=None, title=''):
    print(f'=== {title}' if title else f'$ {" ".join(command)}', flush=True)
    print('$ ' + ' '.join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def find_nii(folder):
    files = sorted(glob.glob(os.path.join(folder, '*.nii.gz')))
    if not files:
        raise FileNotFoundError(f'нет файла .nii.gz в {folder}')
    return files[0]


def has_files(path):
    return any(os.scandir(path))


def prepare_models():
    """Один раз на задачу: раскладывает веса туда, куда их ждут TIPs.py и nnUNet."""
    global CHECKPOINT
    if not os.path.isdir(MODELS_TIPS):
        raise FileNotFoundError(f'нет весов TIPS в {MODELS_TIPS}')
    if not os.path.isdir(MODELS_DENTAL):
        raise FileNotFoundError(f'нет весов DentalSegmentator в {MODELS_DENTAL}')

    tips_results = os.path.join(TIPS, 'nnResults')
    os.makedirs(tips_results, exist_ok=True)
    if not has_files(tips_results):
        print(f'Копирую веса TIPS: {MODELS_TIPS} -> {tips_results}', flush=True)
        shutil.copytree(MODELS_TIPS, tips_results, dirs_exist_ok=True, copy_function=shutil.copyfile)

    os.makedirs(DENTAL_DATASET, exist_ok=True)
    if not has_files(DENTAL_DATASET):
        print(f'Копирую веса DentalSegmentator: {MODELS_DENTAL} -> {DENTAL_DATASET}', flush=True)
        shutil.copytree(MODELS_DENTAL, DENTAL_DATASET, dirs_exist_ok=True, copy_function=shutil.copyfile)

    folder = os.path.join(DENTAL_DATASET, 'nnUNetTrainer__nnUNetPlans__3d_fullres', 'fold_0')
    for name in ('checkpoint_best.pth', 'checkpoint_final.pth'):
        if os.path.isfile(os.path.join(folder, name)):
            CHECKPOINT = name
            break
    if CHECKPOINT is None:
        raise FileNotFoundError(f'нет чекпоинта DentalSegmentator в {folder}')


def write_status(folder, status):
    """status.json появляется последним: если он есть, все файлы снимка уже на месте."""
    handle, temporary = tempfile.mkstemp(suffix='.json', dir=folder)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as file:
            json.dump(status, file, ensure_ascii=False)
        os.replace(temporary, os.path.join(folder, 'status.json'))
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def process_case(case):
    """Один снимок. Возвращает True, если маски записаны."""
    started = time.perf_counter()
    input_dir = INPUT_DIR if case is None else os.path.join(INPUT_DIR, case)
    output_dir = OUTPUT_DIR if case is None else os.path.join(OUTPUT_DIR, case)
    os.makedirs(output_dir, exist_ok=True)
    status_path = os.path.join(output_dir, 'status.json')
    if os.path.exists(status_path):
        os.remove(status_path)

    work = os.path.join(WORK, case or 'single')
    try:
        if CHECKPOINT is None:
            raise RuntimeError('веса не подготовлены')
        scans = sorted(glob.glob(os.path.join(input_dir, '*.nii.gz'))) or \
            sorted(glob.glob(os.path.join(input_dir, '*.nii')))
        if not scans:
            raise FileNotFoundError(f'нет файла .nii.gz в {input_dir}')
        scan = scans[0]
        name = os.path.basename(scan)
        stem = name[:-7] if name.endswith('.nii.gz') else name[:-4]
        print(f'--- снимок {case or stem}: {scan}', flush=True)

        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)

        # 1. Обрезка под TIPs: не больше 450 вокселей по оси, имя ..._cropped_0000
        tips_input = os.path.join(work, 'data_tips')
        os.makedirs(tips_input)
        cropped = os.path.join(tips_input, f'{stem}_cropped_0000.nii.gz')
        call(['python3', os.path.join(HOME, 'crop_smart.py'), scan, cropped], title='обрезка снимка')
        if not os.path.isfile(cropped):
            raise RuntimeError('crop_smart.py не сделал обрезанный снимок')

        # 2. TIPs: зубы (803) и номера зубов (812), вывод в <work>/data_tips_resample_teeth_instance
        call(['python3', 'TIPs.py', tips_input], cwd=TIPS, title='TIPs: зубы и номера')
        tips_mask = find_nii(os.path.join(work, 'data_tips_resample_teeth_instance'))

        # 3. DentalSegmentator: челюсти и канал (сеть 112)
        # nnUNetv2_predict ждёт имя файла с суффиксом _0000: даём ссылку на снимок с таким именем
        dental_input = os.path.join(work, 'dental-input')
        os.makedirs(dental_input)
        os.symlink(scan, os.path.join(dental_input, f'{stem}_0000.nii.gz'))
        dental_output = os.path.join(work, 'dental-output')
        env = dict(os.environ)
        env['nnUNet_results'] = DENTAL_ROOT
        call([
            os.path.join(DENTAL_VENV, 'bin', 'nnUNetv2_predict'),
            '-i', dental_input,
            '-o', dental_output,
            '-d', '112', '-c', '3d_fullres', '-tr', 'nnUNetTrainer',
            '-chk', CHECKPOINT, '-f', '0', '-step_size', '0.5', '-npp', '1', '-nps', '1',
        ], cwd=work, env=env, title='DentalSegmentator: челюсти')
        dental_mask = find_nii(dental_output)

        # 4. Склейка масок в сетке снимка и запись в OUTPUT_DIR
        labels_file = os.path.join(work, 'labels.json')
        call([
            'python3', os.path.join(HOME, 'merge_labels.py'),
            '--input', scan, '--tips', tips_mask, '--dental', dental_mask,
            '--output', output_dir, '--labels-json', labels_file,
        ], title='объединение масок')
        with open(labels_file, encoding='utf-8') as file:
            labels = json.load(file)

        files = {file: os.path.getsize(os.path.join(output_dir, file))
                 for file in sorted(os.listdir(output_dir)) if file.endswith('.nii.gz')}
        status = {'ok': True, 'warnings': [], 'labels': labels, 'files': files,
                  'seconds': round(time.perf_counter() - started, 1)}
        result = True
    except Exception as error:                              # noqa: BLE001 - остальные снимки должны досчитаться
        traceback.print_exc()
        print(f'!!! снимок {case or "single"} не посчитан: {error}', flush=True)
        status = {'ok': False, 'error': f'{type(error).__name__}: {error}',
                  'seconds': round(time.perf_counter() - started, 1)}
        result = False

    write_status(output_dir, status)
    print(f'--- снимок {case or "single"}: {"готово" if result else "ошибка"}, '
          f'{status["seconds"]} с', flush=True)
    return result


def main():
    raw = os.environ.get('CASES', '').strip()
    cases = [case.strip() for case in raw.split(',') if case.strip()] if raw else [None]
    print(f'Снимков: {len(cases)}, вход: {INPUT_DIR}, выход: {OUTPUT_DIR}', flush=True)

    try:
        prepare_models()
    except Exception as error:                              # noqa: BLE001 - ни один снимок не начат
        traceback.print_exc()
        for case in cases:
            output_dir = OUTPUT_DIR if case is None else os.path.join(OUTPUT_DIR, case)
            os.makedirs(output_dir, exist_ok=True)
            write_status(output_dir, {'ok': False, 'error': f'{type(error).__name__}: {error}', 'seconds': 0})
        return 1

    failed = 0
    for case in cases:
        if not process_case(case):
            failed += 1
    return 0 if failed < len(cases) else 1


if __name__ == '__main__':
    sys.exit(main())
