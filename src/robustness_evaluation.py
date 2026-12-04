import csv
import gc
import hashlib
import math
import shutil
import time

from pathlib import Path
from datetime import datetime

import torch

from lightning.pytorch import Trainer, seed_everything
from torchmetrics import Metric

from anomalib.data import MVTecAD
from anomalib.models.image.winclip import WinClip
from anomalib.models.image.patchcore import Patchcore

from corruptions import CORRUPTIONS, ImageCorruption

# project paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / 'data' / 'MVTecAD'

RESULTS_ROOT = PROJECT_ROOT / 'results' / 'robustness'

EXPERIMENTS_ROOT = PROJECT_ROOT / 'experiments'

RESULTS_ROOT.mkdir(parents = True, exist_ok = True)
EXPERIMENTS_ROOT.mkdir(parents = True, exist_ok= True)

CSV_PATH = EXPERIMENTS_ROOT / 'robustness_results.csv'

# experiment configuration

# initialize pilot configuration
# CATEGORIES = ['bottle']

# MODELS = ['WinCLIP']

# SHOT_COUNTS = [0]

# Full experiment configurations
CATEGORIES = [
    'bottle',
    'capsule',
    'metal_nut',
    'carpet',
    'leather',
    'tile'
    ]

MODELS = ['WinCLIP', 'PatchCore']

SHOT_COUNTS = [0, 1, 8]


SEED = 42
CORRUPTION_SEED = 123

VAL_SPLIT_RATIO = 0.3

BACKBONE = 'wide_resnet50_2'
CORESET_RATIO = 0.1

MIN_FREE_DISK_GB = 3

# evaluation conditions

CONDITIONS = [('clean', 0)]

for corruption in CORRUPTIONS:
    for severity in [1, 2, 3]:
        CONDITIONS.append((corruption, severity))

METRIC_NAMES = [
    'image_AUROC',
    'pixel_AUROC',
    'image_F1Score',
    'pixel_F1Score'
]

# csv schema

FIELDNAMES = [
    'timestamp',
    'model',
    'category',
    'k_shot',
    'coreset_ratio',
    'corruption',
    'severity',
    'corruption_value',
    'seed',
    'corruption_seed',
    'val_split_ratio',
    'training_images',
    'reference_images',
    'validation_images',
    'test_images',
    'validation_split_hash',
    'test_split_hash',
    'image_threshold',
    'pixel_threshold',
    'image_AUROC',
    'image_F1Score',
    'pixel_AUROC',
    'pixel_F1Score',
    'setup_seconds',
    'test_seconds',
    'setup_peak_gpu_memory_mb',
    'test_peak_gpu_memory_mb'
]


# disk space moitoring 

def check_disk_space():

    max_retries = 6
    wait_seconds = 10

    for attempt in range(max_retries + 1):

        free_gb = (
            shutil.disk_usage(PROJECT_ROOT).free
            / 1024**3
        )

        print(f"Available disk space: {free_gb:.2f} GB")

        if free_gb >= MIN_FREE_DISK_GB:
            return

        if attempt < max_retries:

            print("Disk space temporarily low.")

            print(
                f"Waiting {wait_seconds} seconds... "
                f"Retry {attempt + 1}/{max_retries}"
            )

            gc.collect()

            torch.cuda.empty_cache()

            time.sleep(wait_seconds)

    raise RuntimeError(
        "Insufficient disk space after multiple checks. "
        "Stopping evaluation safely."
    )



# gpu memory management 

def print_gpu_memory(stage):
    torch.cuda.synchronize()

    allocated = (torch.cuda.memory_allocated() / 1024 ** 2)

    reserved = (torch.cuda.memory_reserved() / 1024 ** 2)

    free, total = torch.cuda.mem_get_info()

    print(f'\nGPU memory - {stage}')
    print(f'Allocated: {allocated:.2f} MB')
    print(f'Reserved: {reserved:.2f} MB')
    print(f'Free : {free / 1024 ** 2:.2f} MB')
    print(f'Total: {total / 1024 ** 2:.2f} MB')

def clear_gpu_memory():
    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.synchronize()

# unique experiment identification

def experiment_key(
    model_name,
    category,
    k_shot,
    coreset_ratio,
    corruption,
    severity
):
    return(model_name, category, None if k_shot is None else int(k_shot),
           None if coreset_ratio is None
           else float(coreset_ratio),
           corruption, int(severity))

# automatic resume

def get_completed_experiments():
    completed = set()

    if not CSV_PATH.exists():
        return completed

    if CSV_PATH.stat().st_size == 0:
        return completed

    with open(CSV_PATH, newline = '', encoding = 'utf-8') as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != FIELDNAMES:
            raise RuntimeError('CSV schema does not match.' 
                               'Check the existing results file.')

        for row in reader:
            # ignore incomplete or invalid metric rows
            try:
                if not all(math.isfinite(float(row[m]))
                           for m in METRIC_NAMES):
                    continue
            except(ValueError, TypeError):
                continue

            k_shot = (int(row['k_shot'])
            if row['k_shot']
            else None)

            coreset_ratio = (float(row['coreset_ratio'])
                             if row['coreset_ratio']
                             else None)
            
            key = experiment_key(
                row['model'],
                row['category'],
                k_shot,
                coreset_ratio,
                row['corruption'],
                row['severity']
            )

            completed.add(key)

    return completed

# save results

def save_results(result):
    write_header = (not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0)

    with open(CSV_PATH, 'a', newline = '', encoding = 'utf-8') as file:
        writer = csv.DictWriter(file, fieldnames = FIELDNAMES)

        if write_header:
            writer.writeheader()

        writer.writerow(result)

        file.flush()

# create data modulle

def create_datamodule(category, corruption = 'clean', severity = 0):
    augmentation = None

    if corruption != 'clean':
        augmentation = ImageCorruption(corruption, severity)

    datamodule = MVTecAD(root = DATASET_ROOT,
                         category = category,
                         train_batch_size = 1,
                         eval_batch_size = 1,
                         num_workers = 0,
                         test_split_mode = 'from_dir',
                         val_split_mode = 'from_test',
                         val_split_ratio = VAL_SPLIT_RATIO,
                         seed = SEED,
                         test_augmentations = augmentation
                         )
    datamodule.setup(stage = 'fit')

    print("\nAvailable datamodule attributes:")

    for name, value in vars(datamodule).items():

        print(name, ":", type(value).__name__)

    print("\nValidation dataloader check:")

    try:

        val_loader = datamodule.val_dataloader()

        print("Validation dataset:", type(val_loader.dataset))
        print("Validation images:", len(val_loader.dataset))

    except Exception as error:

        print(type(error).__name__, str(error))

    print("\nDataset initialization check:")

    for attr in ["train_data", "val_data", "test_data"]:

        print(
            attr,
            ":",
            hasattr(datamodule, attr)
        )

    return datamodule

# verify dataset splits

def get_image_paths(dataset):
    return tuple(str(path) for path in dataset.samples['image_path'])


def calculate_split_hash(paths):
    relative_paths = [Path(path).resolve().relative_to(DATASET_ROOT.resolve()).as_posix() for path in paths]

    content = '\n'.join(sorted(relative_paths))

    return hashlib.sha256(content.encode('utf-8')).hexdigest()

def verify_split(datamodule):
    val_paths = get_image_paths(datamodule.val_data)

    test_paths = get_image_paths(datamodule.test_data)

    assert not set(val_paths).intersection(test_paths), 'Validation annd test sets overlap!'

    for dataset in [
        datamodule.val_data, datamodule.test_data
    ]:
        assert(dataset.samples['label_index'].nunique() == 2), 'Evaluation split must contain both classes'

    return val_paths, test_paths


# initialize model

def create_model(model_name, category, k_shot):
    if model_name == 'WinCLIP':

        model = WinClip(class_name = category, k_shot = k_shot, visualizer = False)

    elif model_name == 'PatchCore':
        model = Patchcore(backbone = BACKBONE, layers = ['layer2', 'layer3'], coreset_sampling_ratio = CORESET_RATIO, visualizer = False)

    else:
        raise ValueError(f'Unknown model: {model_name}')

    return model

# initialize lightning trainer 

def create_trainer(model, output_dir):
    trainer_args = dict(model.trainer_arguments)

    trainer_args.update({
        'accelerator' : 'gpu',
        'devices' : 1,
        'max_epochs' : 1,
        'logger' : False,
        'enable_checkpointing' : False,
        'enable_model_summary' : False,
        'num_sanity_val_steps': 0,
        'default_root_dir': str(output_dir)
    })

    return Trainer(**trainer_args)

# verify clean calibration

def  get_calibration_state(model):
    processor = model.post_processor

    if processor is None:
        raise RuntimeError('Post-processor is unavailable')

    names = [
        'image_threshold',
        'pixel_threshold',
        'image_min',
        'image_max',
        'pixel_min',
        'pixel_max'
    ]

    state = {}

    for name in names:
        value = getattr(processor, name, None)

        if value is not None:
            state[name] = (
                torch.as_tensor(value).detach().cpu().clone()
            )

    for name in ['image_threshold', 'pixel_threshold']:
        if name not in state:
            raise RuntimeError(f'Missing calibration parameter: {name}')

        if not torch.isfinite(state[name]).all():
            raise RuntimeError(f'Invalid calibration parameter: {name}')

    return state

def verify_calibration(model, original_state):
    current_state = get_calibration_state(model)

    assert(current_state.keys() == original_state.keys()), 'Calibration fields changed!'

    for name in original_state:
        torch.testing.assert_close(current_state[name], original_state[name], rtol = 0, atol = 0, equal_nan = True)


# reset evaluation metrics 

def reset_evaluator(model):
    if model.evaluator is None:
        return 

    for module in model.evaluator.modules():
        if isinstance(module, Metric):
            module.reset()


# verify no disk outputs

def verify_output_directory(output_dir):
    if not output_dir.exists():
        return

    files = [path
            for path in output_dir.rglob('*')
             if path.is_file()]

    if files:
        total_mb = sum(path.stat().st_size
                       for path in files) / 1024 ** 2

        print('Unexpected files: ', len(files))
        print(f'Output Size: {total_mb:.2f} MB')

        raise RuntimeError('Unexpected experiment files generated.' f'Inspect: {output_dir}')

    print('Generated output files: 0')



# run model configuration

def run_configuration(model_name, category, k_shot, completed):
    coreset_ratio = (CORESET_RATIO if model_name == 'PatchCore' else None)

    # check whether all conditions are complete

    pending_conditions = []

    for corruption, severity in CONDITIONS:
        key = experiment_key(model_name, category, k_shot, coreset_ratio, corruption, severity)

        if key not in completed:
            pending_conditions.append((corruption, severity))

    if not pending_conditions:
            print(f'Skipping completed configuration: ' f'{model_name}, {category}, {k_shot}')

            return

    seed_everything(SEED, workers = True)

    check_disk_space()

    clear_gpu_memory()

    print_gpu_memory('Before model initialization')

    torch.cuda.reset_peak_memory_stats()

    print('\n' + '=' * 60)
    print('Model: ', model_name)
    print('Category: ', category)
    print('K-Shot: ', k_shot)
    print('Coreset ratio: ', coreset_ratio)
    print('=' * 60)

    # separate directory for each configuration
    configuration = (f'{k_shot}_shot' if model_name == 'WinCLIP' else '10pct_coreset')

    output_dir = (RESULTS_ROOT / model_name / category / configuration)

    model = None
    trainer = None
    clean_datamodule = None
    test_datamodule = None

    try:
        setup_start = time.perf_counter()

        # load clean data

        clean_datamodule = create_datamodule(category)

        val_paths, test_paths = verify_split(clean_datamodule)

        val_hash = calculate_split_hash(val_paths)

        test_hash = calculate_split_hash(test_paths)

        train_images = len(clean_datamodule.train_data)

        print('Training images: ', train_images)
        print('Validation images: ', len(val_paths))
        print('Test images: ', len(test_paths))


        # initiate model and trainer
        
        model = create_model(model_name, category, k_shot)

        trainer = create_trainer(model, output_dir)

        # model fitting / calibration
        
        if model_name == 'PatchCore':
            print('\nFitting PatchCore memory bank...')

            trainer.fit(model = model, datamodule = clean_datamodule)

        else:
            print('\nInitializing WinCLIP references...')

        # Explicit cleann validation for both models
        print('\nCalibrating on clean validation data...')

        trainer.validate(model = model, datamodule = clean_datamodule, ckpt_path = None)

        torch.cuda.synchronize()

        setup_seconds = (time.perf_counter() - setup_start)

        setup_peak_memory = (torch.cuda.max_memory_allocated() / 1024 ** 2)

        calibration_state = get_calibration_state(model)

        print('Clean calibration')

        for name, value in calibration_state.items():
            print(name, ":", value.tolist())

        reference_images = (k_shot if model_name == 'WinCLIP' else train_images)

        verify_output_directory(output_dir)

        # evaluate all corruption conditions

        for corruption, severity in pending_conditions:
            check_disk_space()

            print('\n' + '-' * 60)
            print('Model: ', model_name)
            print('Category: ', category)
            print('Corruption: ', corruption)
            print('Severity: ', severity)
            print('-' * 60)

            # fresh data module, same dataset split
            test_datamodule = create_datamodule(category, corruption, severity)

            current_val, current_test = verify_split(test_datamodule)

            assert current_val == val_paths, ('Validation image order changed!')

            assert current_test == test_paths, ('Test image order changed!')

            # same corruption random seed for both models
            seed_everything(CORRUPTION_SEED, workers = True)

            # reset only evaluation metrics
            reset_evaluator(model)

            # confirm original thresholds are unchanged
            verify_calibration(model, calibration_state)

            torch.cuda.reset_peak_memory_stats()

            test_start = time.perf_counter()

            results = trainer.test(model = model, datamodule = test_datamodule, ckpt_path = None)

            torch.cuda.synchronize()

            test_seconds = (time.perf_counter() - test_start)

            test_peak_memory = (torch.cuda.max_memory_allocated() / 1024 ** 2)

            # confirm testing did not change calibration
            verify_calibration(model, calibration_state)

            metrics = results[0]

            for metric_name in METRIC_NAMES:
                if not math.isfinite(float(metrics[metric_name])):
                    raise RuntimeError(f'Invalid metric: {metric_name}')

            corruption_value = (None if corruption == 'clean' else CORRUPTIONS[corruption][severity])

            # build result record

            result = {
                'timestamp': datetime.now().isoformat(),
                'model': model_name,
                'category': category,
                'k_shot': k_shot,
                'coreset_ratio': coreset_ratio,
                'corruption': corruption,
                'severity': severity,
                'corruption_value': corruption_value,
                'seed': SEED,
                'corruption_seed': CORRUPTION_SEED,
                'val_split_ratio': VAL_SPLIT_RATIO,
                'training_images': train_images,
                'reference_images': reference_images,
                'validation_images': len(val_paths),
                'test_images': len(test_paths),
                'validation_split_hash': val_hash,
                'test_split_hash': test_hash,
                'image_threshold': float(calibration_state['image_threshold']),
                'pixel_threshold': float(calibration_state['pixel_threshold']),
                'image_AUROC': metrics['image_AUROC'],
                'image_F1Score': metrics['image_F1Score'],
                'pixel_AUROC': metrics['pixel_AUROC'],
                'pixel_F1Score': metrics['pixel_F1Score'],
                'setup_seconds': round(setup_seconds, 2),
                'test_seconds': round(test_seconds, 2),
                'setup_peak_gpu_memory_mb': round(setup_peak_memory, 2),
                'test_peak_gpu_memory_mb': round(test_peak_memory, 2)
            }

            verify_output_directory(output_dir)

            save_results(result)

            key = experiment_key(model_name, category, k_shot, coreset_ratio, corruption, severity)

            completed.add(key)

            print('\nResult saved successfully!')

            print(result)

            print('Clean calibration unchanged.')

            del results, metrics

            test_datamodule = None

            clear_gpu_memory()

    finally:

        # release memory

        del model
        del trainer
        del clean_datamodule
        del test_datamodule

        clear_gpu_memory()

    print_gpu_memory('After configuration cleanup')

    check_disk_space()

    print('\nModel configuration completed!')


# Main execution

def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')

    print('GPU: ', torch.cuda.get_device_name(0))

    completed = get_completed_experiments()

    configurations_per_category = (len(SHOT_COUNTS) if 'WinCLIP' in MODELS else 0) + (1 if 'PatchCore' in MODELS else 0)

    total = (len(CATEGORIES) * configurations_per_category * len(CONDITIONS))

    print('Total planned evaluations: ', total)

    print('Previously saved experiments: ', len(completed))

    for category in CATEGORIES:
        for model_name in MODELS:
            if model_name == 'WinCLIP':
                for k_shot in SHOT_COUNTS:
                    run_configuration(model_name, category, k_shot, completed)

            elif model_name == 'PatchCore':
                run_configuration(model_name, category, None, completed)

    print('\nAll robustness evaluations completed!')

    print('Results saved to: ', CSV_PATH)


if __name__ == '__main__':
    main()