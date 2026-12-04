import csv
import gc
import time
from pathlib import Path
from datetime import datetime

import torch
from lightning.pytorch import seed_everything
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models.image.winclip import WinClip

# project path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / "data" / 'MVTecAD'
RESULTS_ROOT = PROJECT_ROOT / 'results' / 'winclip'
EXPERIMENTS_ROOT = PROJECT_ROOT / 'experiments'

RESULTS_ROOT.mkdir(parents = True, exist_ok = True)
EXPERIMENTS_ROOT.mkdir(parents = True, exist_ok = True)

CSV_PATH = EXPERIMENTS_ROOT / 'winclip_results.csv'

# experiment configuration
CATEGORIES = [
    "bottle"
]
SHOT_COUNTS = [0, 1, 2, 3, 4, 8]
SEED = 42

def save_result(result):
    file_exists = CSV_PATH.exists()

    with open(CSV_PATH, 'a', newline = '', encoding = 'utf-8') as file:
        writer = csv.DictWriter(
            file, 
            fieldnames = [
                'timestamp',
                'model',
                'category',
                'k_shot',
                'seed',
                'image_AUROC',
                'image_F1Score',
                'pixel_AUROC',
                'pixel_F1Score',
                'runtime_seconds',
                'peak_gpu_memory_mb'
            ]
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(result)

def run_experiment(category, k_shot):
    seed_everything(SEED, workers = True)

    print('\n' + "=" * 60)
    print(f'Category: {category}')
    print(f'Reference Images: {k_shot}')
    print('=' * 60)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    # Dataset
    datamodule = MVTecAD(
        root = DATASET_ROOT,
        category = category,
        train_batch_size = 1,
        eval_batch_size = 1,
        num_workers = 0,
        seed = SEED
    )

    # Model
    model = WinClip(
        class_name = category,
        k_shot = k_shot
    )

    # seperate output directory for every experiment
    output_dir = (
        RESULTS_ROOT / category / f'{k_shot}_shot'
    )

    engine = Engine(
        accelerator = 'gpu',
        devices = 1,
        default_root_dir = output_dir
    )

    # evaluate
    results = engine.test(
        model = model,
        datamodule = datamodule
    )

    torch.cuda.synchronize()

    runtime = time.perf_counter() - start_time

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
    )

    metrics = results[0]

    result = {
        'timestamp': datetime.now().isoformat(),
        'model': 'WinClip',
        'category': category,
        'k_shot': k_shot,
        'seed': SEED,
        'image_AUROC': metrics.get('image_AUROC'),
        'image_F1Score': metrics.get('image_F1Score'),
        'pixel_AUROC': metrics.get('pixel_AUROC'),
        'pixel_F1Score': metrics.get('pixel_F1Score'),
        'runtime_seconds': round(runtime, 2),
        'peak_gpu_memory_mb': round(peak_memory, 2)
    }

    save_result(result)

    print('\nExperiment Completed: ')
    print(result)

    # release memory before the next experiment
    del model, engine, datamodule

    gc.collect()
    torch.cuda.empty_cache()

def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')
    print('GPU:', torch.cuda.get_device_name(0))

    for category in CATEGORIES:
        for k_shot in SHOT_COUNTS:
            run_experiment(category, k_shot)

    print('\nAll experiments completed: ')
    print('Results saved to: ', CSV_PATH)

if __name__ == '__main__':
    main()
