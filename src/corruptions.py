import torch

from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F
from torchvision.io import encode_jpeg, decode_jpeg
from torchvision import tv_tensors

# corruption configuration

CORRUPTIONS = {
    'gaussian_blur': {
        1: 0.5, 
        2: 1.5,
        3:3.0
    },
    'gaussian_noise': {
        1: 0.02,
        2: 0.05,
        3: 0.10
    },
    'brightness': {
        1: 0.8,
        2: 0.6,
        3: 0.4
    },
    'jpeg': {
        1: 70,
        2: 40,
        3: 15
    }
}

# Apply image corruptions

def apply_image_corruptions(image, corruption, severity):
    if corruption == 'clean':
        return image

    if corruption not in CORRUPTIONS:
        raise ValueError(f'Unkown corruption: {corruption}')

    if severity not in [1, 2, 3]:
        raise ValueError('Severity must be 1, 2, or 3')

    value = CORRUPTIONS[corruption][severity]

    original_dtype = image.dtype

    # convert image to float in [0, 1]
    image = F.to_dtype(image, torch.float32, scale = True)

    # gaussian blur
    if corruption == 'gaussian_blur':
        kernel_size = 2* int(3 * value + 0.999) + 1

        image = F.gaussian_blur(
            image, kernel_size = [kernel_size, kernel_size],
            sigma = [value, value]
        )

    # gaussian noise
    elif corruption == 'gaussian_noise':
        noise = torch.randn_like(image) * value

        image = torch.clamp(image + noise, min = 0.0, max = 1.0)

    # brightness reduction
    elif corruption == 'brightness':
        image = F.adjust_brightness(image, brightness_factor = value)

    # jpeg compression
    elif corruption == 'jpeg':
        uint8_image = F.to_dtype(image, torch.uint8, scale = True)

        # encode and decode entirely in memory
        encoded = encode_jpeg(uint8_image.cpu(), quality = value)

        decoded = decode_jpeg(encoded)

        image = F.to_dtype(decoded, torch.float32, scale = True)

    image = torch.clamp(image, 0.0, 1.0)

    return F.to_dtype(image, original_dtype, scale = True)

# torchvision augmentation
class ImageCorruption(v2.Transform):
    _transformed_types = (tv_tensors.Image,)

    def __init__(self, corruption, severity):
        super().__init__()

        self.corruption = corruption
        self.severity = severity

    def transform(self, input, params):
        output = apply_image_corruptions(input, self.corruption, self.severity)

        return tv_tensors.wrap(output, like = input)


if __name__ == '__main__':
    from pathlib import Path
    from torchvision.io import read_image

    torch.manual_seed(42)

    dataset_root = (Path(__file__).resolve().parents[1] / 'data' / 'MVTecAD')

    image_path = next((dataset_root / 'bottle' / 'test'/ 'good').glob('*.png'))

    original = tv_tensors.Image(read_image(str(image_path)))

    mask = tv_tensors.Mask(torch.zeros(original.shape[-2:], dtype = torch.uint8))

    print('Original Image: ', image_path.name)
    print('Image shape: ', original.shape)
    print('Image dtype: ', original.dtype)

    for corruption in CORRUPTIONS:
        for severity in [1, 2, 3]:
            transform  = ImageCorruption(corruption, severity)

            output, output_mask = transform(original, mask)

            assert output.shape == original.shape

            assert output.dtype == original.dtype

            assert torch.equal(mask, output_mask)

            difference = (output.float() - original.float()).abs().mean().item()

            print(
                f'{corruption:20s} | '
                f'Severity: {severity} | '
                f'Mean pixel change: {difference:.4f}'
            )

    print('\nAll corruption tests passed!')
    print('Ground truth masks unchanged')
    print('No images saved to disk')