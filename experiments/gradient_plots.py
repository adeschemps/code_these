import sys

sys.path.append("/net/serpico-fs2/adeschem/code/detection_boosting")

from utils.datamodules.normalizations import NoBackgroundNorm
from utils.datamodules.datamodule import HeatmapDatamodule
from utils.models.ensemble import Ensemble
import argparse 
from typing import Tuple 
import pickle 
from torchvision import transforms 
import os 
from random import sample 
import ipdb 
from torchvision.utils import make_grid, save_image, draw_segmentation_masks
from torchvision.transforms import Resize 
import torch 
from tqdm import tqdm 
import einops 
from torch.nn.functional import one_hot
from utils.models.unet_model import DownsamplingUnet
from utils.models.regularizations import image_gradient
from torchvision.transforms import Resize, InterpolationMode
import matplotlib.pyplot as plt 
import numpy as np 

parser = argparse.ArgumentParser()

# datamodule arguments

parser.add_argument("--batch_size", type=int, default=12, help="batch size for gradient descent")
parser.add_argument("--pickle_root", type=str, default="/net/serpico-fs2/adeschem/data/metaphase_data/strong_annotations/training_datasets/image_regression/full_dataset/full_dataset.pickle")
parser.add_argument("--num_workers", type=int, default=4, help="number of dataloader workers")
parser.add_argument("--test_rate", type=float, default=0.1, help="percentage of images to keep for testing")
parser.add_argument("--seed", type=int, default=1, help="seed for dataset splitting")
parser.add_argument("--classes", type=Tuple[str], default=("dic", "frag"))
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

resize = Resize(size=(896, 1008))
color_and_classes = {"dic": "red", "frag": "blue", "ring":"yellow"}

with open(args.pickle_root, "rb") as pf:
    annotation_list = pickle.load(pf)

hmap_norm = NoBackgroundNorm()
image_norm = transforms.Normalize(mean=(0.83,), std=(0.12,))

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
train_dataloader = datamodule.train_dataloader()
test_dataloader = datamodule.test_dataloader()

torch.cuda.manual_seed(1)
regularized_unet = DownsamplingUnet(
    encoder_name="resnet18",
    encoder_depth=4,
    decoder_channels=[256, 128],
    encoder_weights=None,
    in_channels=1,
    classes=len(args.classes),
)
regularized_unet = regularized_unet.cuda()
regularized_unet.load_state_dict(torch.load(os.path.join(args.save_ckpt_path, args.exp_name, "epoch_99.pth")))

unreg_path = "/net/serpico-fs2/adeschem/code/detection_boosting/trained_models/run_final_papier_noreg_noaug"
unreg_unet = DownsamplingUnet(
    encoder_name="resnet18",
    encoder_depth=4,
    decoder_channels=[256, 128],
    encoder_weights=None,
    in_channels=1,
    classes=len(args.classes),
)
unreg_unet = unreg_unet.cuda()
unreg_unet.load_state_dict(torch.load(os.path.join(unreg_path, "epoch_99.pth")))

max_reg = 13.1462
max_unreg = 13.5425

resize = Resize(size=(896, 1008), interpolation=InterpolationMode.NEAREST)
cm = plt.get_cmap("plasma")

for index, (image, label, unnorm_image, idx) in tqdm(enumerate(test_dataloader), total=len(test_dataloader)):

    reg_prediction = regularized_unet.forward(image.cuda())
    reg_grad_norm = image_gradient(reg_prediction)

    unreg_prediction = unreg_unet.forward(image.cuda())
    unreg_grad_norm = image_gradient(unreg_prediction)

    reg_grad_norm, unreg_grad_norm = resize(reg_grad_norm / max_reg), resize(unreg_grad_norm / max_unreg)
    unreg_grad_norm = einops.rearrange(unreg_grad_norm.detach().cpu().squeeze(), "h w -> h w ()").numpy()
    reg_grad_norm = einops.rearrange(reg_grad_norm.detach().cpu().squeeze(), "h w -> h w ()").numpy()
    reg_grad_norm, unreg_grad_norm = np.squeeze(cm(reg_grad_norm)), np.squeeze(cm(unreg_grad_norm))
    reg_grad_norm = torch.from_numpy(einops.rearrange(reg_grad_norm[:,:,0:3], "h w c -> () c h w"))
    unreg_grad_norm = torch.from_numpy(einops.rearrange(unreg_grad_norm[:,:,0:3], "h w c -> () c h w"))

    save_image(unnorm_image, "plots/norms/input_images/{}.png".format(str(index).zfill(4)))
    save_image(reg_grad_norm, "plots/norms/regularized/{}.png".format(str(index).zfill(4)))
    save_image(unreg_grad_norm, "plots/norms/unregularized/{}.png".format(str(index).zfill(4)))

    
    

