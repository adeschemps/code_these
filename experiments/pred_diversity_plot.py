import sys

sys.path.append('/net/serpico-fs2/adeschem/code/detection_boosting')

from utils.evaluation.simple_spatial_scoring import make_surface
from tqdm import tqdm
import os

import torch 
import numpy as np 
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt

from matplotlib import cm
from matplotlib.ticker import LinearLocator
from skimage.measure import label 

from torchvision import transforms 
import ipdb 
import argparse  
from random import sample 

from utils.datamodules.normalizations import NoBackgroundNorm
from utils.datamodules.datamodule import HeatmapDatamodule
from utils.models.ensemble import Ensemble

from matplotlib import cm
from matplotlib.ticker import LinearLocator
from utils.models.ensemble import Ensemble
import pickle 
import einops 

from torchvision.utils import make_grid, save_image 

parser = argparse.ArgumentParser()

# datamodule arguments

parser.add_argument("--batch_size", type=int, default=12, help="batch size for gradient descent")
parser.add_argument("--pickle_root", type=str, default="/net/serpico-fs2/adeschem/data/metaphase_data/strong_annotations/training_datasets/image_regression/full_dataset/full_dataset.pickle")
parser.add_argument("--num_workers", type=int, default=4, help="number of dataloader workers")
parser.add_argument("--test_rate", type=float, default=0.1, help="percentage of images to keep for testing")
parser.add_argument("--seed", type=int, default=1, help="seed for dataset splitting")
parser.add_argument("--classes", type=Tuple[str], default=("dic","frag"))
parser.add_argument("--image_size", type=Tuple[int], default=(1008,888), help="default image size")
parser.add_argument("--in_padding", type=Tuple[int], default=(0,4), help="padding added to the image before going in the model")
parser.add_argument("--out_padding", type=Tuple[int], default=(0,1), help="padding added to the output heatmap")
parser.add_argument("--downsampling_factor", type=float, default=0.25, help="scale factor for each side of the heatmap wrt the default image size")
parser.add_argument("--heatmap_sigma", type=float, default=7, help="sigma for the gaussian kernel to compute the heatmap")
parser.add_argument("--train_shuffle", type=bool, default=True, help="should training data be shuffled ?")
parser.add_argument("--save_ckpt_path", type=str, default="/net/serpico-fs2/adeschem/code/detection_boosting/trained_models")
parser.add_argument("--plot_folder", type=str, default="/net/serpico-fs2/adeschem/code/detection_boosting/plot_folder")
parser.add_argument("--exp_name", type=str, default="run_final_papier_noaug_reg_lambda_02_rho_01")

args = parser.parse_args()

hmap_norm = NoBackgroundNorm()
image_norm = transforms.Normalize(mean=(0.83,), std=(0.12,))

color_and_classes = {"dic": "red", "frag": "blue", "ring":"yellow"}

with open(args.pickle_root, "rb") as pf:
    annotation_list = pickle.load(pf)

datamodule = HeatmapDatamodule(batch_size=args.batch_size,
                               pickle_root=args.pickle_root,
                               num_workers=args.num_workers,
                               test_rate=args.test_rate,
                               seed=args.seed,
                               image_size=args.image_size,
                               in_padding=args.in_padding,
                               out_padding=args.out_padding,
                               downsampling_factor=args.downsampling_factor,
                               colors=[color_and_classes[cla] for cla in args.classes],
                               heatmap_sigma=args.heatmap_sigma,
                               train_shuffle=args.train_shuffle,
                               hmap_norm=hmap_norm,
                               image_norm=image_norm)
datamodule.prepare_data()
datamodule.setup()
val_dataloader = datamodule.test_dataloader()

n_members = 10 

upsample = torch.nn.Upsample(scale_factor=4)
model_names = ["epoch_{}.pth".format(index) for index in range(50,100)]
model_names = [(os.path.join(args.save_ckpt_path, args.exp_name, model_name), "resnet18") for model_name in model_names]
sampled = sample(model_names, n_members)
print("sampled: {}".format(sampled))
ensemble = Ensemble(models=sampled, n_classes=2)

for index, (image, label, unnorm_image, idx) in tqdm(enumerate(val_dataloader), total=len(val_dataloader)):

    ensemble_stack = ensemble.inference(image)
    ensemble_stack = upsample(ensemble_stack)
    rgb = torch.zeros((10,3,896, 1008))
    rgb[:,0:2] = ensemble_stack 
    to_plot = 0.4*einops.repeat(unnorm_image, "b c h w -> (repeat b) c h w", repeat=10) + 0.6*rgb
    grid = make_grid(to_plot[0:9], nrow=3, normalize=False)
    save_image(grid, "ensemble_predictions/{}.png".format(str(index).zfill(4)))
