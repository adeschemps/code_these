import sys

sys.path.append('/net/serpico-fs2/adeschem/code/detection_boosting')

from tqdm import tqdm
import os

import torch 
from typing import Tuple

import ipdb 
import argparse  
from random import sample 

from utils.datamodules.normalizations import NoBackgroundNorm
from utils.datamodules.datamodule import HeatmapDatamodule
from utils.models.unet_model import DownsamplingUnet
import pickle 
import umap 

from torchvision import transforms 
import einops 

from math import sqrt 
from torchvision.utils import save_image, make_grid 
import torch.nn.functional as F 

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
val_dataloader = datamodule.val_dataloader()

torch.cuda.manual_seed(1)
unet_model = DownsamplingUnet(
    encoder_name="resnet18",
    encoder_depth=4,
    decoder_channels=[256, 128],
    encoder_weights=None,
    in_channels=1,
    classes=len(args.classes),
)
state_dict = torch.load(os.path.join(args.save_ckpt_path, args.exp_name, "epoch_99.pth"))
unet_model.load_state_dict(state_dict)
unet_model = unet_model.cuda()

feature_list, image_list = [[], [], [], []], []

upsample_hmap = torch.nn.Upsample(scale_factor=4)

feat_upsamples = [torch.nn.Upsample(scale_factor=2),
                  torch.nn.Upsample(scale_factor=4),
                  torch.nn.Upsample(scale_factor=8),
                  torch.nn.Upsample(scale_factor=16)]

unet_model.eval()

for index, (image, label, unnorm_image, idx) in tqdm(enumerate(val_dataloader), total=len(val_dataloader)):

    if index < 8:

        with torch.no_grad():

            features = unet_model.encoder(image.cuda())
        
        for index, feat in enumerate(features[1:]):

            feature_list[index].append(feat.detach().cpu())

        plot_label = torch.zeros((1,3,896,1008))
        res_label = upsample_hmap(label)
        plot_label[:,0:2,:,:] = res_label
        to_plot = 0.4*unnorm_image + 0.6*plot_label
        
        image_list.append(to_plot)
    
    else:

        break

# computing per-resolution grids 

for index, res_features in enumerate(feature_list[1:]): 

    print("resolution {}".format(index))

    res_list = torch.cat(res_features).numpy()
    b, c, h, w = res_list.shape

    res_list = einops.rearrange(res_list, "b c h w -> (b h w) c")
    print("number of vectors: {}".format(res_list.shape[0]))
    proj_feat = umap.UMAP(n_neighbors=int(sqrt(res_list.shape[0])), n_components=3, verbose=True).fit_transform(res_list)
    proj_feat = torch.from_numpy(proj_feat)
    proj_feat = proj_feat / torch.linalg.vector_norm(proj_feat, dim=1, keepdim=True)
    proj_feat = einops.rearrange(proj_feat, "(b h w) c -> b c h w", b=b, h=h, w=w)
    proj_feat = feat_upsamples[index+2](proj_feat)

    grid_images = torch.cat(image_list)
    images_and_features = torch.cat([grid_images, proj_feat], dim=0)

    grid = make_grid(images_and_features, nrow=4, normalize=False)
    save_image(grid, "grid_res_{}.png".format(index))



