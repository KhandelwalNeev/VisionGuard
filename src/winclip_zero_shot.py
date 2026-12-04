from pathlib import Path

import torch
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models.image.winclip import WinClip


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "MVTecAD"
RESULTS_ROOT = PROJECT_ROOT / 'results' / 'zero_shot'

CATEGORY = "bottle"

def main():
    # verify dataset location
    if not (DATASET_ROOT / CATEGORY / 'test').is_dir():
        raise FileNotFoundError("Dataset directory not found")

    # verify GPU availablility
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    print("GPU: ", torch.cuda.get_device_name(0))
    print('Dataset: ', DATASET_ROOT)
    print('Category: ', CATEGORY)

    # initialize dataset
    datamodule = MVTecAD(
        root = DATASET_ROOT,
        category = CATEGORY,
        train_batch_size = 1,
        eval_batch_size = 1,
        num_workers = 0,
        seed = 42
    )

    # initialize zero-shot winclip
    model = WinClip(
        class_name = CATEGORY,
        k_shot = 0 # it defines that how many reference images the model is able to use
        # k_shot = 0 --> zero_shot mode
        # k_shot > 0 --> WinClip+ or few_shot mode
    )

    # Configure evaluation engine
    engine = Engine(
        accelerator = 'gpu',
        devices = 1,
        default_root_dir = RESULTS_ROOT
    )

    # evaluate the model
    results = engine.test(
        model = model,
        datamodule = datamodule
    )

    print('\n evaluation results: ')
    print(results)

if __name__ == "__main__":
    main()