import csv
import gc
import shutil
import time

from pathlib import Path
from datetime import datetime

import torch
from lightning.pytorch import seed_everything
from lightning.pytorch import Trainer

from anomalib.data import MVTecAD
from anomalib.models.image.patchcore import Patchcore

# project paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / 'data' / 'MVTecAD'
RESULTS_ROOT = PROJECT_ROOT / 'results' / 'pathcore_clean'
EXPERIMENTS_ROOT = PROJECT_ROOT / 'experiments'

RESULTS_ROOT.mkdir(parents = True, exist_ok=True)
EXPERIMENTS_ROOT.mkdir(parents = True, exist_ok=True)

CSV_PATH = EXPERIMENTS_ROOT / 'patchcore_clean_results.csv'

# Experiment configuration

CATEGORIES = [
    'bottle',
    'cable',
    'capsule',
    'carpet',
    'grid',
    'hazelnut',
    'leather',
    'metal_nut',
    'pill',
    'screw',
    'tile',
    'toothbrush',
    'transistor',
    'wood',
    'zipper'
]

SEED = 42
VAL_SPLIT_RATIO = 0.3

CORESET_RATIO = 0.1
BACKBONE = 'wide_resnet50_2'

MIN_FREE_DISK_GB = 3

# disk space check

def disk_space_check():
    free_bytes = shutil.disk_usage(PROJECT_ROOT).free
    free_gb = free_bytes / (1024 ** 3)

    print(f'Available disk space: {free_gb:.2f} GB')

    if free_gb < MIN_FREE_DISK_GB:
        raise RuntimeError('Insufficient disk space'
                           'Free some space before continuing')
    return free_gb

# automatic resume
def get_completed_experiments():
    completed = set()

    if CSV_PATH.exists():
        with open(
            CSV_PATH, 
            newline = '',
            encoding = 'utf-8'
        ) as file:
            for row in csv.DictReader(file):
                completed.add(row['category'])
    return completed

# save results
def save_results(result):
    write_header = (not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0)

    with open(CSV_PATH, 'a', newline = '', encoding = 'utf-8') as file:
        writer = csv.DictWriter(file, fieldnames = list(result.keys()))

        if write_header:
            writer.writeheader()

        writer.writerow(result)

# run patchcore experiments
def run_experiment(category):
    seed_everything(SEED, workers = True)

    print('\n' + '=' * 60)
    print('Model: PatchCore')
    print('Category: ', category)
    print('=' * 60)

    disk_space_check()

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    # data configuration
    datamodule = MVTecAD(
        root=DATASET_ROOT,
        category=category,
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=0,
        test_split_mode="from_dir",
        val_split_mode="from_test",
        val_split_ratio=VAL_SPLIT_RATIO,
        seed=SEED
    )

    datamodule.setup()

    val_paths = set(
        datamodule.val_data.samples["image_path"]
    )

    test_paths = set(
        datamodule.test_data.samples["image_path"]
    )

    assert not val_paths.intersection(test_paths), (
        "Validation and test sets overlap!"
    )

    for dataset in [
        datamodule.val_data,
        datamodule.test_data
    ]:

        assert dataset.samples["label_index"].nunique() == 2, (
            "Evaluation split must contain both classes"
        )

    train_images = len(datamodule.train_data)

    print("Training images:", train_images)
    print("Validation images:", len(val_paths))
    print("Testing images:", len(test_paths))
    print("Validation/test overlap: 0")

    # Initialize PatchCore
    model = Patchcore(
        backbone=BACKBONE,
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=CORESET_RATIO,
        visualizer=False
    )

    output_dir = RESULTS_ROOT / category

    # Disable unnecessary disk outputs
    trainer = Trainer(
    accelerator="gpu",
    devices=1,
    max_epochs=1,
    logger=False,
    enable_checkpointing=False,
    enable_model_summary=False,
    num_sanity_val_steps=0,
    default_root_dir=str(output_dir)
)

    # --------------------------------------
    # FIT PATCHCORE
    # --------------------------------------

    print("\nFitting PatchCore memory bank...")

    fit_start = time.perf_counter()

    trainer.fit(
        model=model,
        datamodule=datamodule
    )

    torch.cuda.synchronize()

    fit_time = time.perf_counter() - fit_start

    # --------------------------------------
    # TEST PATCHCORE
    # --------------------------------------

    print("\nEvaluating PatchCore...")

    test_start = time.perf_counter()

    results = trainer.test(
        model=model,
        datamodule=datamodule,
        ckpt_path=None
    )

    torch.cuda.synchronize()

    test_time = time.perf_counter() - test_start

    runtime = time.perf_counter() - start_time

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    metrics = results[0]

    result = {
        "timestamp": datetime.now().isoformat(),
        "model": "PatchCore",
        "category": category,
        "backbone": BACKBONE,
        "coreset_ratio": CORESET_RATIO,
        "seed": SEED,
        "val_split_ratio": VAL_SPLIT_RATIO,
        "training_images": train_images,
        "validation_images": len(val_paths),
        "test_images": len(test_paths),
        "image_AUROC": metrics["image_AUROC"],
        "image_F1Score": metrics["image_F1Score"],
        "pixel_AUROC": metrics["pixel_AUROC"],
        "pixel_F1Score": metrics["pixel_F1Score"],
        "fit_seconds": round(fit_time, 2),
        "test_seconds": round(test_time, 2),
        "runtime_seconds": round(runtime, 2),
        "peak_gpu_memory_mb": round(peak_memory, 2)
    }

    save_results(result)

    print("\nExperiment completed successfully!")
    print(result)

    # Release model and memory bank
    del model, trainer, datamodule

    gc.collect()
    torch.cuda.empty_cache()

    # Check for unexpected experiment files
    if output_dir.exists():

        files = [
            path for path in output_dir.rglob("*")
            if path.is_file()
        ]

        total_bytes = sum(
            path.stat().st_size for path in files
        )

        print("Generated output files:", len(files))
        print(
            "Output size:",
            round(total_bytes / (1024 ** 2), 2),
            "MB"
        )

        if files:
            print("Unexpected output files detected.")
            print("Check:", output_dir)

            raise RuntimeError(
                "Experiment saved successfully. "
                "Stopping to inspect generated files."
            )

    disk_space_check()

# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA is not available")

    print("GPU:", torch.cuda.get_device_name(0))

    completed = get_completed_experiments()

    print("Total experiments:", len(CATEGORIES))
    print("Previously completed:", len(completed))

    for category in CATEGORIES:

        if category in completed:

            print(
                f"Skipping completed experiment: "
                f"{category}"
            )

            continue

        run_experiment(category)

    print("\nAll PatchCore experiments completed!")
    print("Results saved to:", CSV_PATH)

if __name__ == "__main__":

    main()