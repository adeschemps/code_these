import sys

sys.path.append("/net/serpico-fs2/adeschem/code/detection_boosting")

import argparse
import os
import pickle
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm
from utils.datamodules.datamodule import HeatmapDatamodule
from utils.datamodules.normalizations import NoBackgroundNorm
from utils.evaluation.heatmap_scoring import (gradient_grid,
                                              prediction_grid,
                                              predictions)
from utils.evaluation.simple_spatial_scoring import make_eval, make_plots
from utils.models.regularizations import tv_l1_reg
from utils.models.unet_model import DownsamplingUnet
import numpy as np 
#import umap 
import matplotlib.pyplot as plt 
import einops
from skimage.measure import label 
from torchvision.utils import save_image, make_grid
from torchvision.transforms import Resize, InterpolationMode, Normalize
import ipdb 
from sklearn.decomposition import PCA

parser = argparse.ArgumentParser()



# datamodule arguments

parser.add_argument("--batch_size", type=int, default=12, help="batch size for gradient descent")
parser.add_argument("--pickle_root", type=str, default="/net/serpico-fs2/adeschem/data/metaphase_data/strong_annotations/training_datasets/image_regression/full_dataset/full_dataset.pickle")
parser.add_argument("--num_workers", type=int, default=4, help="number of dataloader workers")
parser.add_argument("--test_rate", type=float, default=0.1, help="percentage of images to keep for testing")
parser.add_argument("--seed", type=int, default=1, help="seed for dataset splitting")
parser.add_argument("--classes", type=Tuple[str], default=("dic", "frag"))
parser.add_argument("--image_size", type=Tuple[int, int], default=(1008,888), help="default image size")
parser.add_argument("--in_padding", type=Tuple[int, int], default=(0,4), help="padding added to the image before going in the model")
parser.add_argument("--out_padding", type=Tuple[int, int], default=(0,1), help="padding added to the output heatmap")
parser.add_argument("--downsampling_factor", type=float, default=0.25, help="scale factor for each side of the heatmap wrt the default image size")
parser.add_argument("--heatmap_sigma", type=float, default=7, help="sigma for the gaussian kernel to compute the heatmap")
parser.add_argument("--train_shuffle", type=bool, default=True, help="should training data be shuffled ?")

args = parser.parse_args()

color_and_classes = {"dic": "red", "frag": "blue", "ring":"yellow"}

with open(args.pickle_root, "rb") as pf:
    annotation_list = pickle.load(pf)

hmap_norm = NoBackgroundNorm()
image_norm = Normalize(mean=(0.83,), std=(0.12,))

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
subsets = datamodule.subsets

model_path = "/net/serpico-fs2/adeschem/code/detection_boosting/trained_models/run_final_papier_noaug_reg_lambda_02_rho_01/epoch_99.pth"

unet_model = DownsamplingUnet(
    encoder_name="resnet18",
    encoder_depth=4,
    decoder_channels=[256, 128],
    encoder_weights=None,
    in_channels=1,
    classes=2,
)
unet_model.load_state_dict(torch.load(model_path))
unet_model = unet_model.cuda()
unet_model.eval()

# retrieving features

features, decoder_features, counts, heatmaps, images = [], [], [], [], []

for index, (image, heatmap, unnorm_image, indices) in tqdm(enumerate(val_dataloader), total=len(val_dataloader)):

    if index < 100:

        counts.append(int(torch.sum(heatmap) / 19.1867))
        heatmaps.append(heatmap)
        images.append(unnorm_image)

        with torch.no_grad():

            feat = unet_model.encoder(image.cuda())
            _, decoded_feat = unet_model.decoder.decode_features(*feat)
            

            feat = [f.cpu() for f in feat]
            decoded_feat = [f.cpu() for f in decoded_feat]

            features.append(feat)
            decoder_features.append(decoded_feat)

    else:

        break

# plotting self attention with dicentric chromosomes

def pixel_level_sa(heatmaps: List[torch.Tensor],
                   features: List[torch.Tensor],
                   images: List[torch.Tensor], 
                   image_size: Tuple[int, int] = (896, 1008),
                   save_folder: str = "") -> None:

    resize = Resize(size=image_size, interpolation=InterpolationMode.NEAREST)

    for index, (heatmap, feature, image) in tqdm(enumerate(zip(heatmaps, features, images)), total=len(heatmaps)):

        if int(torch.sum(heatmap) / 19.1867) != 0:

            _, _, feat_height, feat_width = feature.size()
            _, _, hmap_height, hmap_width = heatmap.size()

            thresh_heatmap = (heatmap > 0.01)
            cc_heatmap = label(thresh_heatmap.squeeze().numpy().astype(int), background=0)

            # computing aberration location 

            where_y, where_x = np.where(thresh_heatmap.squeeze().numpy().astype(int) == np.unique(cc_heatmap)[1])
            x_min, x_max, y_min, y_max = np.min(where_x), np.max(where_x), np.min(where_y), np.max(where_y)
            x_center, y_center = (x_min + x_max)/2, (y_min + y_max)/2
            rel_x, rel_y = x_center/hmap_width, y_center/hmap_height

            # retrieving corresponding feature pixel, computing attention map and saving image 

            aberr_pixel = feature[:,:,int(rel_y*feat_height), int(rel_x*feat_width)].squeeze()
            vectors = einops.rearrange(feature, "b c h w -> b (h w) c")
            attentions = torch.einsum("b n c, c -> b n", vectors, aberr_pixel)
            attentions = einops.rearrange(attentions, "b (h w) -> b h w", h=feat_height, w=feat_width)
            attentions = (attentions - torch.min(attentions)) / (torch.max(attentions) - torch.min(attentions))

            resized_attention = resize(attentions)
            resized_heatmap = resize(heatmap)
            to_save = torch.cat([image, resized_heatmap, resized_attention.unsqueeze(0)], dim=2)

            save_image(to_save, os.path.join(save_folder, "{}.png".format(str(index).zfill(4))))

def patch_level_sa(heatmaps: List[torch.Tensor],
                   features: List[torch.Tensor],
                   images: List[torch.Tensor], 
                   kernel_size: Tuple[int, int],
                   image_size: Tuple[int, int] = (896, 1008),
                   save_folder: str = "") -> None:

    resize = Resize(size=image_size, interpolation=InterpolationMode.NEAREST)
    unfold = torch.nn.Unfold(kernel_size=kernel_size, padding=1)

    for index, (heatmap, feature, image) in tqdm(enumerate(zip(heatmaps, features, images)), total=len(heatmaps)):
        
        mean, std = torch.mean(feature, dim=1).unsqueeze(0), torch.std(feature, dim=1).unsqueeze(0)
        feature = (feature - mean)/std

        if int(torch.sum(heatmap) / 19.1867) != 0:

            _, _, feat_height, feat_width = feature.size()
            _, _, hmap_height, hmap_width = heatmap.size()

            thresh_heatmap = (heatmap > 0.01)
            cc_heatmap = label(thresh_heatmap.squeeze().numpy().astype(int), background=0)

            # computing aberration location 

            where_y, where_x = np.where(thresh_heatmap.squeeze().numpy().astype(int) == np.unique(cc_heatmap)[1])
            x_min, x_max, y_min, y_max = np.min(where_x), np.max(where_x), np.min(where_y), np.max(where_y)
            x_center, y_center = (x_min + x_max)/2, (y_min + y_max)/2
            rel_x, rel_y = x_center/hmap_width, y_center/hmap_height

            # retrieving corresponding feature pixel, computing attention map and saving image 

            x_coord, y_coord = int(rel_x*feat_width), int(rel_y*feat_height)
            aberr_patch = feature[:,:,y_coord-1:y_coord+2, x_coord-1:x_coord+2].reshape((1,-1))
            patches = unfold(feature)
            attentions = torch.einsum("b p n, b p -> b n", patches, aberr_patch)
            attentions = einops.rearrange(attentions, "b (h w) -> b h w", h=feat_height, w=feat_width)
            attentions = (attentions - torch.min(attentions)) / (torch.max(attentions) - torch.min(attentions))

            resized_attention = resize(attentions)
            resized_heatmap = resize(heatmap)
            to_save = torch.cat([image, resized_heatmap, resized_attention.unsqueeze(0)], dim=2)

            save_image(to_save, os.path.join(save_folder, "{}.png".format(str(index).zfill(4))))

# locations: dicentric: x=573, y=297 / nuclei: x=971, y=357 / background: x=702, y=93 

def retrieve_patches(features: List[torch.Tensor],
                     image: List[torch.Tensor], 
                     kernel_sizes: Tuple[int, int],
                     locations,
                     overlapping=True):

    patches = []

    for feature, ksize in zip(features, kernel_sizes):

        print("feature.size(): {}".format(feature.size()))

        if overlapping:
            unfold = torch.nn.Unfold(kernel_size=ksize, stride=ksize[0])
        else:
            unfold = torch.nn.Unfold(kernel_size=ksize, stride=1)

        unfolded = unfold(feature)

        res_patches = []

        for loc_key in locations.keys():


            _, _, feat_height, feat_width = feature.size()
            _, _, image_height, image_width = image.size()

            # computing aberration location 

            x_center, y_center = locations[loc_key]
            rel_x, rel_y = x_center/image_width, y_center/image_height
            x_coord, y_coord = int(rel_x*feat_width), int(rel_y*feat_height)

            print("x_coord, y_coord: {0}, {1}".format(x_coord, y_coord))

            index = torch.zeros((1,1,feature.size()[-2], feature.size()[-1]))
            index[:,:,y_coord, x_coord] = 1
            unfolded_index = unfold(index)

            _, _, where_nz = torch.where(unfolded_index == 1)
            min_nz, max_nz = torch.min(where_nz), torch.max(where_nz)

            patch_center = int((min_nz + max_nz)/2)

            print("patch_center: {}".format(patch_center))

            patch = unfolded[:,:,patch_center]
            res_patches.append(patch)
        
        res_patches = torch.cat(res_patches)
        patches.append(res_patches)
    
    return patches

def sa_grid_non_overlapping(images, feats, heatmaps, patches, kernel_sizes, image_size=(896, 1008), nrow=4):

    resize = Resize(size=image_size, interpolation=InterpolationMode.NEAREST)

    for res_index, ksize in enumerate(kernel_sizes):

        images_and_heatmaps = []
        attention_maps = []
        unfold = torch.nn.Unfold(kernel_size=ksize, stride=ksize[0])

        for image, feature, heatmap in zip(images, feats, heatmaps):
            
            temp_feature = feature[1:][res_index]
            _, _, feat_height, feat_width = temp_feature.size()
            
            unfolded_feature = unfold(temp_feature)
            unfolded_feature = unfolded_feature / torch.linalg.vector_norm(unfolded_feature, dim=1, keepdim=True)
            res_patches = patches[res_index] / torch.linalg.vector_norm(patches[res_index], dim=1, keepdim=True)

            attentions = torch.einsum("b p n, b p -> b n", unfolded_feature, res_patches)

            # bringing attentions back to spatial shape with einops 

            attentions = einops.rearrange(attentions, "c (h w) -> () c h w", h=int(feat_height/ksize[0]), w=int(feat_width/ksize[1]))
            softmax_attentions = torch.nn.functional.softmax(attentions, dim=1)
            resized_attention = resize(softmax_attentions)
            resized_heatmap = resize(heatmap)
            resized_rgb_heatmap = torch.zeros((1,3,*image_size))
            resized_rgb_heatmap[:,0:2,:,:] = resized_heatmap
            image_and_hmap = 0.4*image + 0.6*resized_rgb_heatmap

            images_and_heatmaps.append(image_and_hmap)
            attention_maps.append(resized_attention)

        grid_images = torch.cat(images_and_heatmaps + attention_maps, dim=0)
        grid = make_grid(grid_images, nrow=nrow, normalize=False)
        save_image(grid, "grid_res_{}.png".format(res_index))

def sa_grid_overlapping(images, feats, heatmaps, patches, kernel_sizes, image_size=(896, 1008), nrow=4):

    resize = Resize(size=image_size, interpolation=InterpolationMode.NEAREST)

    for res_index, ksize in enumerate(kernel_sizes):

        images_and_heatmaps = []
        attention_maps = []

        for image, feature, heatmap in zip(images, feats, heatmaps):
            
            temp_feature = feature[1:][res_index]
            _, _, feat_height, feat_width = temp_feature.size()

            unfold = torch.nn.Unfold(kernel_size=ksize, stride=1)
            fold = torch.nn.Fold(output_size=(feat_height, feat_width), kernel_size=ksize, stride=1)

            norm_block = fold(unfold(torch.ones((1,1,feat_height, feat_width))))
            unfolded_feature = unfold(temp_feature)
            unfolded_feature = unfolded_feature / torch.linalg.vector_norm(unfolded_feature, dim=1, keepdim=True)
            res_patches = patches[res_index] / torch.linalg.vector_norm(patches[res_index], dim=1, keepdim=True)

            attentions = torch.einsum("b p n, b p -> b n", unfolded_feature, res_patches)
            attentions = einops.rearrange(attentions, "p n -> () p n")

            # bringing attentions back to spatial shape with fold 

            attentions = einops.repeat(attentions, "b p n -> b (repeat p) n", repeat=ksize[0]*ksize[1])
            attentions = fold(attentions) / norm_block
            softmax_attentions = torch.nn.functional.softmax(attentions, dim=1)
            
            resized_attention = resize(softmax_attentions)
            resized_heatmap = resize(heatmap)
            resized_rgb_heatmap = torch.zeros((1,3,*image_size))
            resized_rgb_heatmap[:,0:2,:,:] = resized_heatmap
            image_and_hmap = 0.4*image + 0.6*resized_rgb_heatmap

            images_and_heatmaps.append(image_and_hmap)
            attention_maps.append(resized_attention)

        grid_images = torch.cat(images_and_heatmaps + attention_maps, dim=0)
        grid = make_grid(grid_images, nrow=nrow, normalize=False)
        save_image(grid, "overlapping grid_res_{}.png".format(res_index))

"""
patches = retrieve_patches(features=features[528][1:], image=images[528], 
                           kernel_sizes=[(7,7), (5,5), (3,3), (1,1)], 
                           locations={"dic": (573,297), "nuclei": (971, 357), "background": (702, 93)})
sa_grid_non_overlapping(images=images[0:8], feats=features[0:8],
                        heatmaps=heatmaps[0:8], patches=patches, 
                        kernel_sizes=[(7,7), (5,5), (3,3), (1,1)])
patch_level_sa(heatmaps=heatmaps, features=features, images=images, kernel_size=(3,3), save_folder="patch_attention_plots")
"""

# PCA based feature visualization

def pca_features(ftmap, ft_pca=3):

    batch, channel, height, width = ftmap.size()

    pca = PCA(ft_pca)
    ftmap_f = einops.rearrange(ftmap, 'b ft I J -> (b I J) ft')
    trftmap_f = pca.fit_transform(ftmap_f.detach())
    trftmap = einops.rearrange(trftmap_f, '(b I J) ft -> b ft I J', b=batch, ft=ft_pca, I=height, J=width)

    return trftmap, pca

def pca_grids(images, heatmaps, features, index, image_size=(896, 1008), nrow=2):

    resize = Resize(size=image_size, interpolation=InterpolationMode.NEAREST)
    images = torch.cat(images)
    resized_heatmap = resize(torch.cat(heatmaps))
    resized_rgb_heatmap = torch.zeros((images.size()[0],3,*image_size))
    resized_rgb_heatmap[:,0:2,:,:] = resized_heatmap
    image_and_hmap = 0.4*images + 0.6*resized_rgb_heatmap

    for res in range(len(features[0][1:])):

        res_features = []

        for image, feature in zip(images, features):

            res_features.append(feature[1:][res])
        
        print("PCA res {}".format(res))
        pca_feat, pca = pca_features(torch.cat(res_features))
        resized_feat = resize(torch.from_numpy(pca_feat))
        resized_feat = torch.nn.functional.softmax(resized_feat, dim=1)

        grid_images = torch.cat([image_and_hmap, resized_feat], dim=0)
        grid = make_grid(grid_images, nrow=nrow, normalize=False)
        save_image(grid, "pca_feat_grid_res_{0}_{1}.png".format(res, index))

def decoder_pca_grids(images, heatmaps, features, index, image_size=(896, 1008), nrow=2):

    resize = Resize(size=image_size, interpolation=InterpolationMode.NEAREST)
    images = torch.cat(images)
    resized_heatmap = resize(torch.cat(heatmaps))
    resized_rgb_heatmap = torch.zeros((images.size()[0],3,*image_size))
    resized_rgb_heatmap[:,0:2,:,:] = resized_heatmap
    image_and_hmap = 0.4*images + 0.6*resized_rgb_heatmap

    for res in range(len(features[0])):

        res_features = []

        for image, feature in zip(images, features):
            
            res_features.append(feature[res])
        
        print("PCA res {}".format(res))
        pca_feat, pca = pca_features(torch.cat(res_features))
        resized_feat = resize(torch.from_numpy(pca_feat))
        resized_feat = torch.nn.functional.softmax(resized_feat, dim=1)

        grid_images = torch.cat([image_and_hmap, resized_feat], dim=0)
        grid = make_grid(grid_images, nrow=nrow, normalize=False)
        save_image(grid, "decoder_pca_feat_grid_res_{0}_{1}.png".format(res, index))

for index in range(int(len(images) / 8) - 1):
    #pca_grids(images=images[0:2], features=features[0:2], heatmaps=heatmaps[0:2])
    #decoder_pca_grids(images=images[0:2], features=decoder_features[0:2], heatmaps=heatmaps[0:2])
    pca_grids(images=images[index*8:(index + 1)*8], features=features[index*8: (index + 1)*8], heatmaps=heatmaps[index*8:(index+1)*8], nrow=4, index=index)
    decoder_pca_grids(images=images[index*8:(index + 1)*8], features=decoder_features[index*8: (index + 1)*8], heatmaps=heatmaps[index*8:(index+1)*8], nrow=4, index=index)


