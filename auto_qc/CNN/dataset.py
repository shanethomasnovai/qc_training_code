"""Shared image preprocessing and cached patch datasets for training/evaluation."""
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from data.labels import VOTES, ORDINAL


def target_tensor(frame, kind):
    """Encode the selected target as class indices, soft votes or grade values."""
    if kind in ('hard_ganaav', 'hard_shane', 'ceiling_mean'):
        return torch.tensor(frame.target_class_index.to_numpy(dtype=np.int64), dtype=torch.long)
    columns = ORDINAL if kind == 'ordinal' else VOTES if kind == 'soft_categorical' else ['target_mean_grade']
    values = torch.tensor(frame[columns].to_numpy(dtype=np.float32))
    return values.squeeze(1) if kind == 'exact_mean' else values


def image_transform(input_mode='patches'):
    """Build the shared resize, grayscale and [0, 1] tensor preprocessing."""
    if input_mode not in ('patches', 'whole_image'):
        raise ValueError('input_mode must be patches or whole_image')
    size = 256 if input_mode == 'whole_image' else 768
    return transforms.Compose([transforms.Resize((size, size)),
                               transforms.Grayscale(num_output_channels=1), transforms.ToTensor()])


def extract_inputs(path, input_mode='patches'):
    """Return float inputs shaped [9, 1, 256, 256], or one resized whole image.

    Patches cover a 768px square in row order. Preserve the uint8 PIL round
    trip because saved checkpoints were trained with that preprocessing.
    """
    with Image.open(path) as image:
        tensor = image_transform(input_mode)(image)
    if input_mode == 'whole_image':
        return tensor.unsqueeze(0)
    # Preserve the original uint8 PIL round trip used by saved checkpoints.
    image = transforms.ToPILImage()(tensor)
    to_tensor = transforms.ToTensor()
    return torch.stack([to_tensor(image.crop((column * 256, row * 256,
                                              (column + 1) * 256, (row + 1) * 256)))
                        for row in range(3) for column in range(3)])


def extract_patches(path):
    """Return the nine-crop input used by patch-based models."""
    return extract_inputs(path, 'patches')


class ImagePatchDataset(Dataset):
    """Cache each input once and expose original/flipped copies during training."""
    def __init__(self, frame, kind, augment=False, input_mode='patches'):
        """Cache one eligible split as uint8 inputs with image-level targets.

        augment adds one deterministic horizontally flipped copy of each input;
        it doubles dataset length without changing targets or storing extra crops.
        """
        self.frame = frame.reset_index(drop=True)
        self.targets = target_tensor(self.frame, kind)
        self.augment = augment
        self.inputs_per_image = 1 if input_mode == 'whole_image' else 9
        self.base_length = len(frame) * self.inputs_per_image
        if frame.empty or frame.split.nunique() != 1 or not frame.eligible.all():
            raise ValueError('Supply one nonempty eligible split before extracting patches')
        self._patches = [extract_inputs(path, input_mode).mul(255).round_().to(torch.uint8)
                         for path in self.frame.image_path]
        self.cache_nbytes = sum(p.numel() * p.element_size() for p in self._patches)

    def __len__(self):
        return self.base_length * (2 if self.augment else 1)

    def patches(self, image_index):
        """Return one image's cached crops as floating-point tensors in [0, 1]."""
        return self._patches[image_index].to(torch.float32).div_(255)

    def __getitem__(self, index):
        """Map a flat input index to its crop, optional flip and image target."""
        flipped = index >= self.base_length
        image_index, patch = divmod(index % self.base_length, self.inputs_per_image)
        value = self._patches[image_index][patch].to(torch.float32).div_(255)
        return (value.flip(-1) if flipped else value), self.targets[image_index]
