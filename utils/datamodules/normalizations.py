from typing import Tuple, List
import torchvision
import numpy as np
import torch


class ClassicHmapNorm(object):

    """
    heatmap normalization
    """

    def __init__(self, image_size: Tuple[int, int]):

        self.image_size = image_size
    
    def __call__(self, sample: List[torch.Tensor]) -> torch.Tensor:
        
        background = torch.ones((1, *self.image_size))

        normalized_samples = []

        for heatmap in sample:

            if torch.max(heatmap) != 0:

                heatmap = (heatmap - torch.min(heatmap)) / (torch.max(heatmap) - torch.min(heatmap))

            normalized_samples.append(heatmap)
            background = background - heatmap

        multiclass_heatmap = torch.cat([*normalized_samples, background], axis=0)
        multiclass_heatmap = torch.transpose(multiclass_heatmap, -2, -1)

        return multiclass_heatmap

class NoBackgroundNorm(object):

    """
    heatmap normalization (without background)
    """
    
    def __call__(self, sample: List[torch.Tensor]) -> torch.Tensor:
        
        normalized_samples = []

        for heatmap in sample:

            if torch.max(heatmap) != 0:

                heatmap = (heatmap - torch.min(heatmap)) / (torch.max(heatmap) - torch.min(heatmap))

            normalized_samples.append(heatmap)

        multiclass_heatmap = torch.cat([*normalized_samples], axis=0)
        multiclass_heatmap = torch.transpose(multiclass_heatmap, -2, -1)

        return multiclass_heatmap

class SumNormalization(object):

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:

        return sample / torch.sum(sample)