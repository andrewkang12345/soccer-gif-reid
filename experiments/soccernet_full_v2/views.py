"""Validation-selected global/local views for soccer player retrieval."""

from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from soccer_gif_reid.augment import preprocess
from soccer_gif_reid.common import read_rgb


UPPER_BODY_FRACTION = 0.72


def upper_body(image, fraction=UPPER_BODY_FRACTION):
    """Keep the head, shirt and upper shorts from an already tight player crop."""
    if not 0 < fraction <= 1:
        raise ValueError("Upper-body fraction must be in (0, 1]")
    width, height = image.size
    return image.crop((0, 0, width, max(2, round(fraction * height))))


def fuse_global_local(global_features, local_features, local_weight):
    """Blend matching global and upper-body embeddings, then restore unit norm."""
    if not 0 <= local_weight <= 1:
        raise ValueError("Local-feature weight must be in [0, 1]")
    if global_features.shape != local_features.shape:
        raise ValueError("Global and local feature matrices must have the same shape")
    return F.normalize(
        (1 - local_weight) * global_features + local_weight * local_features, dim=-1)


class BodyFractionImages(Dataset):
    """Path-backed crops that retain a fixed fraction from the player's top."""

    def __init__(self, paths, fraction=UPPER_BODY_FRACTION):
        self.paths = [Path(path) for path in paths]
        if not 0 < fraction <= 1:
            raise ValueError("Body fraction must be in (0, 1]")
        self.fraction = fraction

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return preprocess(upper_body(read_rgb(self.paths[index]), self.fraction))


class UpperBodyImages(BodyFractionImages):
    """Upper-body counterpart of the ordinary path-backed inference dataset."""

    def __init__(self, paths):
        super().__init__(paths, UPPER_BODY_FRACTION)
