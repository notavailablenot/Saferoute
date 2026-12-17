"""Step 7 (group deliverable 3): a small sample of the dataset for the submission folder.

    python sprint1/70_sample_dataset.py

The full PauloLab v2 set stays local (its licence is set by its Roboflow page; check it before
sharing the whole set). This copies 20 train, 10 val and 10 test photos with their YOLO labels,
plus 5 classifier crops per class, writes a data.yaml and DATASET.md, and zips it to
handoff/Group01_Sprint1_sample_dataset.zip.
"""
import random
import shutil
import zipfile
from collections import Counter

from common import DATA, IMG_EXT, ROOT, images

OUT = ROOT / "handoff/sample_dataset"
N = {"train": 20, "val": 10, "test": 10}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    rng = random.Random(42)
    counts, boxes = {}, Counter()
    for split, n in N.items():
        imgs = images(split)
        rng.shuffle(imgs)
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        for p in imgs[:n]:
            shutil.copy2(p, OUT / "images" / split / p.name)
            lab = DATA / "labels" / split / (p.stem + ".txt")
            if lab.exists():
                shutil.copy2(lab, OUT / "labels" / split / lab.name)
                boxes[split] += sum(1 for line in lab.read_text().splitlines() if line.strip())
        counts[split] = min(n, len(imgs))
        counts[split + "_full"] = len(imgs)
    crops = ROOT / "data/processed/crops/train"
    ncrop = Counter()
    if crops.exists():
        for d in sorted(x for x in crops.iterdir() if x.is_dir()):
            files = sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
            rng.shuffle(files)
            (OUT / "crops" / d.name).mkdir(parents=True)
            for f in files[:5]:
                shutil.copy2(f, OUT / "crops" / d.name / f.name)
                ncrop[d.name] += 1
    (OUT / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n  0: traffic_sign\n")
    (OUT / "DATASET.md").write_text(f"""# SafeRoute Edge sample dataset (CPE179P Group 01, Sprint 1)

This is a small sample of the data used to train and test the SafeRoute models. The full set stays on the team's PC.

## Detector data
- Source: PauloLab Road Signs v2 (Roboflow), Philippine road photos, one class: traffic_sign.
- Format: YOLO (one .txt per image: class cx cy w h, values from 0 to 1).
- Full split (CPE178P, fixed): train {counts['train_full']}, val {counts['val_full']}, test {counts['test_full']} images.
- This sample: train {counts['train']}, val {counts['val']}, test {counts['test']} images, with {sum(boxes.values())} labelled signs.
- Used for: retraining YOLO11n at 320 and 416 in Sprint 1, and 200 train images go into the INT8 calibration set in Sprint 2.

## Classifier data
- 64 x 64 sign crops in 12 classes (configs/classes.yaml): 10 sign types from GTSRB, NOT_SIGN and OTHER_SIGN from PauloLab photos.
- This sample: {sum(ncrop.values())} crops ({', '.join(f'{k} {v}' for k, v in ncrop.items()) or 'none found'}).

## Pi footage
- About 10 minutes of Camera Module 3 video (1280 x 720, 30 fps) recorded in Sprint 1 (task 1.8).
- 100 frames from it are used only for calibration, never for training or testing.

## Notes
- Splits are fixed with seed 42 so results can be compared across sprints.
- The test split is used once per model, at the end, to report final numbers.
""")
    z = ROOT / "handoff/Group01_Sprint1_sample_dataset.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, f"sample_dataset/{p.relative_to(OUT).as_posix()}")
    print(f"written: {z.relative_to(ROOT)} ({z.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
