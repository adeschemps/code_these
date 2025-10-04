from torchvision.transforms import ToTensor, Pad
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from einops import rearrange
import torch

from kornia.filters import gaussian_blur2d
import pytorch_lightning as pl

from PIL import Image
import numpy as np

from typing import Tuple
import pickle
import ipdb

from typing import Tuple, List
import random 
import einops 

class LowResDataset(Dataset):

    def __init__(self, annotations: List,
                 image_size: Tuple[int, int],
                 downsampling_factor: int,
                 in_padding: Tuple[int],
                 out_padding: Tuple[int],
                 heatmap_sigma: float,
                 colors,
                 hmap_norm,
                 image_norm,
                 flips = None,
                 augmentations = None) -> None:

        if not isinstance(colors, list):

            colors = [colors]

        self.annotations = annotations

        self.image_size = image_size
        self.colors = colors
        self.transforms = transforms
        self.heatmap_sigma = heatmap_sigma

        self.to_tensor = ToTensor()
        self.hmap_norm = hmap_norm
        self.image_norm = image_norm 

        self.downsampling_factor = downsampling_factor
        self.downsampled_size = (int(image_size[0]*downsampling_factor),
                                 int(image_size[1]*downsampling_factor))

        self.pad_image = Pad(padding=in_padding)
        self.pad_heatmap = Pad(padding=out_padding)

        self.flips = flips
        self.augmentations = augmentations

    def __len__(self):

        return len(self.annotations)

    def __getitem__(self, idx: int) -> Tuple:

        image = Image.open(self.annotations[idx]['filename'])

        if image.size is not self.image_size:

            image = image.resize(size=self.image_size)

        # making annotation heatmap, row major ordering for PIL images vs column major coordinates !

        coords = self.annotations[idx]["center_coordinates"]
        heatmaps = []

        with torch.no_grad():

            for color in self.colors:
                heatmap = torch.zeros(1, *self.downsampled_size)

                if coords[color] is not None:

                    color_coords = coords[color].copy()
                    color_coords[:, 0] = np.rint(color_coords[:, 0]*self.downsampled_size[0])
                    color_coords[:, 1] = np.rint(color_coords[:, 1]*self.downsampled_size[1])

                    # shifting oob points to the borders of the image 

                    color_coords[color_coords[:, 0] > self.downsampled_size[0], 0] = self.downsampled_size[0]
                    color_coords[color_coords[:, 1] > self.downsampled_size[1], 1] = self.downsampled_size[1]

                    color_coords = torch.from_numpy(color_coords).long()
                    heatmap[:, color_coords[:, 0], color_coords[:, 1]] = 1
                    heatmap = rearrange(heatmap, "c h w -> () c h w")
                    sigma = (self.heatmap_sigma*self.downsampling_factor, self.heatmap_sigma*self.downsampling_factor)
                    heatmap = gaussian_blur2d(input=heatmap,
                                              kernel_size=(11, 11),
                                              sigma=sigma)
                    heatmap = rearrange(heatmap, "1 c h w -> c h w")

                heatmaps.append(heatmap)
            
        # heatmap norm and padding  

        heatmaps = self.hmap_norm(heatmaps)
        unnorm_img = self.to_tensor(image)

        heatmaps = self.pad_heatmap(heatmaps)
        norm_img, unnorm_img = self.pad_image(unnorm_img), self.pad_image(unnorm_img)

        # flips and augmentations

        if self.flips is not None or self.augmentations is not None:

            norm_img, heatmaps = norm_img.squeeze().numpy(), einops.rearrange(heatmaps.numpy(), "c h w -> h w c")

            if self.flips is not None:

                flipped = self.flips(image=norm_img, mask=heatmaps)
                norm_img, heatmaps = flipped["image"], flipped["mask"]

            if self.augmentations is not None:
                
                norm_img = (norm_img*255).astype(np.uint8)
                norm_img = self.augmentations(image=norm_img)["image"]
                norm_img = norm_img / 255

            norm_img, heatmaps = torch.from_numpy(norm_img), torch.from_numpy(heatmaps)
            norm_img, heatmaps = einops.rearrange(norm_img, "h w -> () h w"), einops.rearrange(heatmaps, "h w c -> c h w")
        
        return norm_img, heatmaps, unnorm_img, torch.Tensor([idx])

class HeatmapDatamodule(pl.LightningDataModule):

    def __init__(self, batch_size: int,
                 pickle_root: str,
                 num_workers: int,
                 test_rate: float,
                 seed: int,
                 image_size: Tuple[int, int],
                 downsampling_factor: int,
                 in_padding: Tuple[int],
                 out_padding: Tuple[int],
                 colors: List[str],
                 heatmap_sigma: float,
                 train_shuffle: bool,
                 hmap_norm,
                 image_norm,
                 flips,
                 augmentations):

        super().__init__()

        self.train_shuffle = train_shuffle
        self.batch_size = batch_size
        self.pickle_root = pickle_root
        self.num_workers = num_workers
        self.test_rate = test_rate
        self.seed = seed

        self.image_size = image_size
        self.colors = colors
        self.heatmap_sigma = heatmap_sigma

        self.hmap_norm = hmap_norm
        self.image_norm = image_norm
        self.downsampling_factor = downsampling_factor
        self.in_padding = in_padding
        self.out_padding = out_padding

        self.flips = flips
        self.augmentations = augmentations

    def setup(self, stage=None):

        with open(self.pickle_root, "rb") as pf:
            annotations = pickle.load(pf)

        nb_images = len(annotations)
        nb_test_val = int(nb_images*self.test_rate)
        random.seed(self.seed)
        validation_indices = random.sample(range(nb_images), nb_test_val)
        test_indices = random.sample(range(nb_images), nb_test_val)

        train_indices = [i for i in range(nb_images) if i not in validation_indices and i not in test_indices]
        
        validation, train, test = [annotations[i] for i in validation_indices], [annotations[i] for i in train_indices], [annotations[i] for i in test_indices]

        self.train_dset = LowResDataset(annotations=train,
                                        image_size=self.image_size,
                                        downsampling_factor=self.downsampling_factor,
                                        in_padding=self.in_padding, 
                                        out_padding=self.out_padding,
                                        heatmap_sigma=self.heatmap_sigma,
                                        colors=self.colors,
                                        hmap_norm=self.hmap_norm,
                                        image_norm=self.image_norm,
                                        flips=self.flips,
                                        augmentations=self.augmentations)
        self.validation_dset = LowResDataset(annotations=validation,
                                             image_size=self.image_size,
                                             downsampling_factor=self.downsampling_factor,
                                             in_padding=self.in_padding, 
                                             out_padding=self.out_padding,
                                             heatmap_sigma=self.heatmap_sigma,
                                             colors=self.colors,
                                             hmap_norm=self.hmap_norm,
                                             image_norm=self.image_norm,
                                             flips=None,
                                             augmentations=None)
        self.test_dset = LowResDataset(annotations=test,
                                       image_size=self.image_size,
                                       downsampling_factor=self.downsampling_factor,
                                       in_padding=self.in_padding, 
                                       out_padding=self.out_padding,
                                       heatmap_sigma=self.heatmap_sigma,
                                       colors=self.colors,
                                       hmap_norm=self.hmap_norm,
                                       image_norm=self.image_norm,
                                       flips=None,
                                       augmentations=None)
        
    def train_dataloader(self):

        return DataLoader(self.train_dset,
                          drop_last=True,
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          shuffle=self.train_shuffle)

    def val_dataloader(self):

        return DataLoader(self.validation_dset,
                          drop_last=True,
                          batch_size=1,
                          num_workers=self.num_workers,
                          shuffle=False)

    def test_dataloader(self):

        return DataLoader(self.test_dset,
                          drop_last=True,
                          batch_size=1,
                          num_workers=self.num_workers,
                          shuffle=False)
