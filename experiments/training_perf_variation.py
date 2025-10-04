import argparse
import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import sys

sys.path.append("/net/serpico-fs2/adeschem/code/detection_boosting")

import ipdb
import torch
import wandb
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from tqdm import tqdm
from utils.datamodules.datamodule import HeatmapDatamodule
from utils.datamodules.normalizations import NoBackgroundNorm
from utils.evaluation.heatmap_scoring import (gradient_grid,
                                              prediction_grid,
                                              predictions)
from utils.evaluation.simple_spatial_scoring import make_eval, make_plots
from utils.models.regularizations import tv_l1_reg, sparse_variation
from utils.models.unet_model import DownsamplingUnet
import numpy as  np 
import matplotlib.pyplot as plt 
import seaborn as sns 
from scipy.interpolate import interp2d

parser = argparse.ArgumentParser()

# training arguments 

parser.add_argument("--device", type=str, default="cuda", help="device to run computations on")
parser.add_argument("--epochs", type=int, default=100, help="number of training epochs")
parser.add_argument("--learning_rate", type=float, default=3e-4, help="gradient descent learning rate")
parser.add_argument("--weight_decay", type=float, default=0.1, help="weight decay parameter")
parser.add_argument("--batch_size", type=int, default=12, help="batch size for gradient descent")
parser.add_argument("--log_interval", type=int, default=1, help="interval (in epochs) between logging periods")
parser.add_argument("--validate", type=bool, default=True, help="running validation period")

# regularization arguments

parser.add_argument("--reg_lambda", type=float, default=0.001, help="lambda value for TV-L1 regularization")
parser.add_argument("--reg_rho", type=float, default=0.1, help="lambda value for TV-L1 regularization")

# datamodule arguments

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

# loading from checkpoint arguments 

parser.add_argument("--save_ckpt_path", type=str, default="/net/serpico-fs2/adeschem/code/detection_boosting/trained_models")
parser.add_argument("--exp_name", type=str, default="run_final_papier_noaug_reg_lambda_02_rho_01")

args = parser.parse_args()

print("run arguments: {}".format(args))

"""
print("loading data ...")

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
test_dataloader = datamodule.test_dataloader()
subsets = datamodule.subsets

model_names = ["epoch_{}.pth".format(str(index)) for index in range(50,100)]
model_names = [os.path.join(args.save_ckpt_path, args.exp_name, name) for name in model_names]
criterion = torch.nn.MSELoss(reduction="sum")

classes = {
           "dic": {"precisions": [], "recalls": [], "fdrs": []},
           "frag": {"precisions": [], "recalls": [], "fdrs": []}
          }

for model in model_names:

    print("model file: {}".format(model))

    # loading model 

    unet_model = DownsamplingUnet(
    encoder_name="resnet18",
    encoder_depth=4,
    decoder_channels=[256, 128],
    encoder_weights=None,
    in_channels=1,
    classes=2,
    )
    unet_model.load_state_dict(torch.load(model))
    unet_model.cuda()

    sum_loss, reg_loss, preds, inputs, heatmaps = predictions(val_dataloader=test_dataloader,
                                                            unet_model=unet_model,
                                                            criterion=criterion,
                                                            reg_lambda=args.reg_lambda)
    stat_curves, confidences = make_eval(pred_heatmaps=preds,
                                         true_heatmaps=heatmaps,
                                         classes={obj_class: i for obj_class, i in zip(args.classes, range(len(args.classes)))})

    # interpolation to common grid points

    confidences = np.concatenate((confidences, np.ones((1,confidences.shape[1]))))

    for index, key in enumerate(classes.keys()):
        
        precision_curve = stat_curves[:, index, 0] / (stat_curves[:, index, 0] + stat_curves[:, index, 1])
        recall_curve = stat_curves[:, index, 0] / (stat_curves[:, index, 0] + stat_curves[:, index, 2])
        fdr_curve = stat_curves[:, index, 1] / (stat_curves[:, index, 1] + stat_curves[:, index, 0])

        # interpolating to a common set of grid points 

        precision_curve = np.concatenate((precision_curve, np.ones(1)))
        recall_curve = np.concatenate((recall_curve, np.zeros(1)))
        fdr_curve = np.concatenate((fdr_curve, np.zeros(1)))

        interp_precision = np.interp(np.linspace(0, 1, 11), confidences[:, index], precision_curve)
        interp_recall = np.interp(np.linspace(0, 1, 11), confidences[:, index], recall_curve)
        interp_fdr = np.interp(np.linspace(0, 1, 11), confidences[:, index], fdr_curve)

        classes[key]["precisions"].append(interp_precision)
        classes[key]["recalls"].append(interp_recall)
        classes[key]["fdrs"].append(interp_fdr)



for class_index, class_key in enumerate(classes.keys()):
    np.save(os.path.join(save_path, "precisions_{}.npy".format(class_key)), np.array(classes[class_key]["precisions"]))
    np.save(os.path.join(save_path, "recalls_{}.npy".format(class_key)), np.array(classes[class_key]["recalls"]))
    np.save(os.path.join(save_path, "fdrs_{}.npy".format(class_key)), np.array(classes[class_key]["fdrs"]))

# plotting performance curves 
"""

save_path = "data/performance_noreg_noaug/test"

classes = {
           "dic": {"precisions": [], "recalls": []},
           "frag": {"precisions": [], "recalls": []}
          }

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(36, 12))

fig.suptitle("Model performance (unregularized model)", fontsize=32)
colors = ("red", "blue", "green")
class_matches = {"dic": "dicentrics", "frag": "fragments"}
stat_matches = {"precisions": "precision", "recalls": "recall", "fdrs": "false discovery rate"}
metafer_performance = {"precisions": 0.72, "recalls": 0.30}

for class_index, class_key in enumerate(classes.keys()):
        
    for stat_index, stat_key in enumerate(classes[class_key].keys()):

        stat = np.load(os.path.join(save_path, "{0}_{1}.npy".format(stat_key, class_key)))
        q_50_stat = np.quantile(stat, 0.5, 0)


        q_5_stat = np.quantile(stat, 0.05, 0)
        q_95_stat = np.quantile(stat, 0.95, 0)

        ax[class_index].fill_between(np.linspace(0,1,11), q_5_stat, q_95_stat, color=colors[stat_index], alpha=0.2)
        ax[class_index].plot(np.linspace(0,1,11), q_50_stat, color=colors[stat_index], label=stat_matches[stat_key])
        ax[class_index].grid(visible=True)
        ax[class_index].set_xlim([0, 1])
        ax[class_index].set_ylim([0, 1])
        ax[class_index].set_facecolor('whitesmoke')
        ax[class_index].set_title("performance on {}".format(class_matches[class_key]), fontsize=32)
        ax[class_index].tick_params(axis='both', which='major', labelsize=20)

        if class_key == "dic":

            ax[class_index].hlines(y=metafer_performance[stat_key], color=colors[stat_index], xmin=0, xmax=1, linestyles="dashed")

    ax[class_index].set_xlabel("confidence", fontsize=32)
    ax[class_index].set_ylabel("precision (red), recall (blue)", fontsize=32)

#plt.legend(loc="upper left", fontsize=32)
plt.savefig("plots/article_plots/performance_noreg_noaug/prf_quantiles_test_no_fdr.png", bbox_inches="tight")
plt.close()


