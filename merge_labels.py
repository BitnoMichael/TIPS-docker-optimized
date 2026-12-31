"""
Склейка масок TIPS (зубы) и DentalSegmentator (челюсти) в сетке исходного снимка.
Пишет combined_labels.nii.gz, teeth_only.nii.gz, jaws_only.nii.gz и labels.json для status.json.
"""
import argparse
import glob
import json
import os

import numpy as np
import SimpleITK as sitk

JAW_LABELS = {1: 51, 2: 52, 5: 55}


def find_mask(path):
    """Файл маски: путь к файлу или первый .nii.gz в папке."""
    if os.path.isfile(path):
        return path
    files = sorted(glob.glob(os.path.join(path, '*.nii.gz')))
    if not files:
        raise FileNotFoundError(f'нет файла .nii.gz в {path}')
    return files[0]


def resample_to(mask_path, full):
    """Маска в сетке снимка, ближайший сосед, uint8."""
    image = sitk.Cast(sitk.ReadImage(mask_path), sitk.sitkUInt8)
    if (image.GetSize() == full.GetSize() and image.GetSpacing() == full.GetSpacing()
            and image.GetOrigin() == full.GetOrigin() and image.GetDirection() == full.GetDirection()):
        return sitk.GetArrayFromImage(image)
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(full)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    return sitk.GetArrayFromImage(resampler.Execute(image))


def save(array, reference, path):
    image = sitk.GetImageFromArray(array.astype(np.uint8))
    image.CopyInformation(reference)
    sitk.WriteImage(image, path, True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='исходный снимок .nii.gz')
    parser.add_argument('--tips', required=True, help='маска TIPS: файл или папка')
    parser.add_argument('--dental', required=True, help='маска DentalSegmentator: файл или папка')
    parser.add_argument('--output', required=True, help='папка результата')
    parser.add_argument('--labels-json', default=None, help='куда записать число вокселей по меткам')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    tips_path, dental_path = find_mask(args.tips), find_mask(args.dental)
    print(f'Снимок: {args.input}', flush=True)
    print(f'TIPS:   {tips_path}', flush=True)
    print(f'Dental: {dental_path}', flush=True)

    full = sitk.ReadImage(args.input)
    print(f'Размер снимка: {full.GetSize()}, шаг: {full.GetSpacing()}', flush=True)

    teeth = resample_to(tips_path, full)
    dental = resample_to(dental_path, full)

    combined = np.zeros(teeth.shape, dtype=np.uint8)
    for source, label in JAW_LABELS.items():
        combined[dental == source] = label
    combined[teeth > 0] = teeth[teeth > 0]

    paths = {
        'combined_labels.nii.gz': os.path.join(args.output, 'combined_labels.nii.gz'),
        'teeth_only.nii.gz': os.path.join(args.output, 'teeth_only.nii.gz'),
        'jaws_only.nii.gz': os.path.join(args.output, 'jaws_only.nii.gz'),
    }
    save(combined, full, paths['combined_labels.nii.gz'])
    save(teeth, full, paths['teeth_only.nii.gz'])
    save(dental, full, paths['jaws_only.nii.gz'])

    counts = np.bincount(combined.ravel())
    labels = {str(label): int(count) for label, count in enumerate(counts) if label and count}
    names = {51: 'верхняя челюсть', 52: 'нижняя челюсть', 55: 'канал'}
    for label, count in sorted(labels.items(), key=lambda item: int(item[0])):
        number = int(label)
        print(f'  {number:>3} {names.get(number, f"зуб {number}" if number <= 48 else f"молочный зуб {number - 100}")}: {count}',
              flush=True)
    print('Готово', flush=True)

    if args.labels_json:
        with open(args.labels_json, 'w', encoding='utf-8') as file:
            json.dump(labels, file, ensure_ascii=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
