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

# No 'default_generator' in torch/__init__.pyi
from torch import default_generator, randperm
from torch.utils.data import Subset 

def _accumulate(iterable, fn=lambda x, y: x + y):
    "Return running totals"
    # _accumulate([1,2,3,4,5]) --> 1 3 6 10 15
    # _accumulate([1,2,3,4,5], operator.mul) --> 1 2 6 24 120
    it = iter(iterable)
    try:
        total = next(it)
    except StopIteration:
        return
    yield total
    for element in it:
        total = fn(total, element)
        yield total

def random_split(dataset, lengths, generator):

    # custom random split implementation that returns indices and split dataset for logs that require the sample 
    # index

    r"""
    Randomly split a dataset into non-overlapping new datasets of given lengths.
    Optionally fix the generator for reproducible results, e.g.:

    >>> random_split(range(10), [3, 7], generator=torch.Generator().manual_seed(42))

    Args:
        dataset (Dataset): Dataset to be split
        lengths (sequence): lengths of splits to be produced
        generator (Generator): Generator used for the random permutation.
    """
    # Cannot verify that dataset is Sized
    if sum(lengths) != len(dataset):    # type: ignore[arg-type]
        raise ValueError("Sum of input lengths does not equal the length of the input dataset!")

    indices = randperm(sum(lengths), generator=generator).tolist()
    subsets = [indices[offset - length : offset] for offset, length in zip(_accumulate(lengths), lengths)]

    return [Subset(dataset, indices[offset - length : offset]) for offset, length in zip(_accumulate(lengths), lengths)], subsets

class LowResDataset(Dataset):

    def __init__(self, pickle_root: str,
                 image_size: Tuple[int, int],
                 downsampling_factor: int,
                 in_padding: Tuple[int],
                 out_padding: Tuple[int],
                 heatmap_sigma: float,
                 colors,
                 hmap_norm,
                 image_norm) -> None:

        with open(pickle_root, "rb") as pf:
            self.annotations = pickle.load(pf)

        if not isinstance(colors, list):

            colors = [colors]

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
        norm_img = self.image_norm(unnorm_img)

        heatmaps = self.pad_heatmap(heatmaps)
        norm_img, unnorm_img = self.pad_image(norm_img), self.pad_image(unnorm_img)
        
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
                 image_norm):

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

    def setup(self, stage=None):
        
        self.full = LowResDataset(pickle_root=self.pickle_root,
                                  image_size=self.image_size,
                                  downsampling_factor=self.downsampling_factor,
                                  in_padding=self.in_padding,
                                  out_padding=self.out_padding,
                                  heatmap_sigma=self.heatmap_sigma,
                                  colors=self.colors,
                                  hmap_norm=self.hmap_norm,
                                  image_norm=self.image_norm)

        nb_images = len(self.full)
        nb_test_val = int(nb_images*self.test_rate)
        nb_train = nb_images - 2*nb_test_val

        datasets, subsets = random_split(self.full,
                                        [nb_train, nb_test_val, nb_test_val],
                                        generator=torch.Generator().manual_seed(self.seed))
        self.train, self.validation, self.test = datasets
        self.subsets = subsets
        
    def train_dataloader(self):

        return DataLoader(self.train,
                          drop_last=True,
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          shuffle=self.train_shuffle)

    def val_dataloader(self):

        return DataLoader(self.validation,
                          drop_last=True,
                          batch_size=1,
                          num_workers=self.num_workers,
                          shuffle=True)

    def test_dataloader(self):

        return DataLoader(self.test,
                          drop_last=True,
                          batch_size=1,
                          num_workers=self.num_workers,
                          shuffle=False)
