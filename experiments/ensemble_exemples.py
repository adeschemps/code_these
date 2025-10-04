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

model_names = ["epoch_{}.pth".format(index) for index in range(50,100)]
model_names = [(os.path.join(args.save_ckpt_path, args.exp_name, model_name), "resnet18") for model_name in model_names]

sampled = sample(model_names, 4)
print("sampled: {}".format(sampled))
ensemble = Ensemble(models=sampled, n_classes=2)
dic_colors = [(237,237,237), (245, 199, 196), (247, 173, 168), (245, 84, 73), (255,0,0)]
frag_colors = [(237,237,237),(160, 222, 170), (94, 181, 108), (36, 120, 49), (1, 145, 24)]
for index, (image, label, unnorm_image, idx) in tqdm(enumerate(test_dataloader), total=len(test_dataloader)):

    prediction = ensemble.inference(image)
    prediction = resize(prediction)
    plot = torch.zeros((4,3,896,1008))
    plot[:,0:2,:,:] = prediction

    if index == 59:

        ipdb.set_trace()

    grid = make_grid(plot, nrow=2, normalize=False, padding=2, pad_value=1)
    save_image(grid, "ensemble_predictions/heatmap_prediction_{}.png".format(str(index).zfill(4)))
    save_image(unnorm_image, "ensemble_predictions/input_image_{}.png".format(str(index).zfill(4)))

    # binarized grid 

    binary = plot > 0.2 
    binary_grid = make_grid(binary, nrow=2, pad_value=1)
    save_image(binary_grid.float(), "ensemble_predictions/binary_heatmap_{}.png".format(str(index).zfill(4)))

    # sum prediction 

    binary_sum = torch.sum(binary, dim=0, keepdim=True)
    binary_dic = binary_sum[:,0,:,:]
    binary_frag = binary_sum[:,1,:,:]

    image = torch.zeros((3, 896, 1008)).type(torch.uint8)
    if len(torch.unique(binary_dic)) != 1:
        try:
            dic_masks = einops.rearrange(one_hot(binary_dic).squeeze(), "h w c -> c h w")
        except:
            ipdb.set_trace()
    else:
        dic_masks = torch.zeros_like(image)
    draw = draw_segmentation_masks(image, dic_masks.bool(), alpha=1, colors=dic_colors)
    save_image(draw / 255, "ensemble_predictions/dic_masks_{}.png".format(str(index).zfill(4)))
    
    if len(torch.unique(binary_frag)) != 1:
        frag_masks = einops.rearrange(one_hot(binary_frag).squeeze(), "h w c -> c h w")
    else:
        frag_masks = torch.zeros_like(image)
    draw = draw_segmentation_masks(image, frag_masks.bool(), alpha=1, colors=frag_colors)
    save_image(draw / 255, "ensemble_predictions/frag_masks_{}.png".format(str(index).zfill(4)))


