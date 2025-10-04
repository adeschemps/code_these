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

from joblib import Parallel, delayed 
from PIL import Image 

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

"""
n_members, n_repeats = 10, 100
repeats_data = {"dic": [], "frag": []}

image_path = "/net/serpico-fs2/adeschem/data/metaphase_data/weak_annotations/final_dataset/images"
data_path = "/net/serpico-fs2/adeschem/code/detection_boosting/experiments/data/ensemble_fpr"
image_names = pickle.load(open("no_label_no_aberr.pickle", "rb"))

to_tensor, padding, normalization = transforms.ToTensor(), transforms.Pad(args.in_padding), transforms.Normalize(mean=(0.83,), std=(0.12,))

model_names = ["epoch_{}.pth".format(index) for index in range(50,100)]
model_names = [(os.path.join(args.save_ckpt_path, args.exp_name, model_name), "resnet18") for model_name in model_names]
sampled = sample(model_names, n_members)
print("sampled: {}".format(sampled))
ensemble = Ensemble(models=sampled, n_classes=2)
votes_confidence_maps = torch.zeros(10, 10, 2)

c_thresholds = torch.linspace(0, 1, 11)[:-1]
c_thresholds = c_thresholds.view((c_thresholds.size()[0], 1, 1, 1, 1))
v_thresholds = torch.linspace(0, 10, 11)[:-1]
v_thresholds = v_thresholds.view((1, v_thresholds.size()[0], 1, 1, 1))

for index, image in tqdm(enumerate(image_names), total=len(image_names)):

    img = to_tensor(Image.open(os.path.join(image_path, image)).resize(args.image_size))
    img = padding(normalization(img)).unsqueeze(0)

    with torch.no_grad():

        ensemble_heatmap = ensemble.inference(img.cuda()).cpu()
    
    # adding a threshold dimension of size n (size of threshold vector)

    ensemble_heatmap = einops.rearrange(ensemble_heatmap, "e c h w -> () e c h w")
    thresholded_heatmap = ensemble_heatmap > c_thresholds

    # summing over ensemble members 

    summed_binary = torch.sum(thresholded_heatmap, dim=1, keepdim=True)

    # thresholding over voting threshold vectors 

    votes_thresholded = summed_binary > v_thresholds

    # summing over all spatial locations and all classes to retrieve all pixels where the
    # number of votes is over a given thresholds 

    votes_confidence_map = torch.sum(votes_thresholded, dim=(3, 4))
    votes_confidence_map = (votes_confidence_map > 0).int()

    votes_confidence_maps += votes_confidence_map 

torch.save(votes_confidence_maps / len(image_names), "votes_confidence_maps.pt")
"""
# first dimension: confidences, second dimension: votes, third dimension: class (dicentrics, fragments)

plot_data = torch.load("votes_confidence_maps.pt").numpy()
import matplotlib 


def heatmap(data, row_labels, col_labels, ax=None,
            cbar_kw=None, cbarlabel="", **kwargs):
    """
    Create a heatmap from a numpy array and two lists of labels.

    Parameters
    ----------
    data
        A 2D numpy array of shape (M, N).
    row_labels
        A list or array of length M with the labels for the rows.
    col_labels
        A list or array of length N with the labels for the columns.
    ax
        A `matplotlib.axes.Axes` instance to which the heatmap is plotted.  If
        not provided, use current axes or create a new one.  Optional.
    cbar_kw
        A dictionary with arguments to `matplotlib.Figure.colorbar`.  Optional.
    cbarlabel
        The label for the colorbar.  Optional.
    **kwargs
        All other arguments are forwarded to `imshow`.
    """

    if ax is None:
        ax = plt.gca()

    if cbar_kw is None:
        cbar_kw = {}

    # Plot the heatmap
    im = ax.imshow(data, **kwargs)

    # Create colorbar
    cbar = ax.figure.colorbar(im, ax=ax, **cbar_kw)
    cbar.ax.set_ylabel(cbarlabel, rotation=-90, va="bottom", fontsize=12)

    # Show all ticks and label them with the respective list entries.
    ax.set_xticks(np.arange(data.shape[1]), labels=col_labels, fontsize=12)
    ax.set_yticks(np.arange(data.shape[0]), labels=row_labels, fontsize=12)
    ax.set_xlabel("votes", fontsize=16)
    ax.set_ylabel("confidences", fontsize=16)

    # Let the horizontal axes labeling appear on top.
    ax.tick_params(top=True, bottom=False,
                   labeltop=True, labelbottom=False)

    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=-30, ha="right",
             rotation_mode="anchor")

    # Turn spines off and create white grid.
    ax.spines[:].set_visible(False)

    ax.set_xticks(np.arange(data.shape[1]+1)-.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0]+1)-.5, minor=True)
    ax.grid(which="minor", color="w", linestyle='-', linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)

    return im, cbar


def annotate_heatmap(im, data=None, valfmt="{x:.2f}",
                     textcolors=("black", "white"),
                     threshold=None, **textkw):
    """
    A function to annotate a heatmap.

    Parameters
    ----------
    im
        The AxesImage to be labeled.
    data
        Data used to annotate.  If None, the image's data is used.  Optional.
    valfmt
        The format of the annotations inside the heatmap.  This should either
        use the string format method, e.g. "$ {x:.2f}", or be a
        `matplotlib.ticker.Formatter`.  Optional.
    textcolors
        A pair of colors.  The first is used for values below a threshold,
        the second for those above.  Optional.
    threshold
        Value in data units according to which the colors from textcolors are
        applied.  If None (the default) uses the middle of the colormap as
        separation.  Optional.
    **kwargs
        All other arguments are forwarded to each call to `text` used to create
        the text labels.
    """

    if not isinstance(data, (list, np.ndarray)):
        data = im.get_array()

    # Normalize the threshold to the images color range.
    if threshold is not None:
        threshold = im.norm(threshold)
    else:
        threshold = im.norm(data.max())/2.

    # Set default alignment to center, but allow it to be
    # overwritten by textkw.
    kw = dict(horizontalalignment="center",
              verticalalignment="center")
    kw.update(textkw)

    # Get the formatter in case a string is supplied
    if isinstance(valfmt, str):
        valfmt = matplotlib.ticker.StrMethodFormatter(valfmt)

    # Loop over the data and create a `Text` for each "pixel".
    # Change the text's color depending on the data.
    texts = []
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            kw.update(color=textcolors[int(im.norm(data[i, j]) > threshold)])
            text = im.axes.text(j, i, valfmt(data[i, j], None) + "%", **kw)
            texts.append(text)

    return texts

confidences = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
votes = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]

fig, ax = plt.subplots(figsize=(12,9))

plt.title("False positive rate (dicentrics)", fontsize=16)

im, cbar = heatmap(plot_data[1:,1:,0]*100, confidences, votes, ax=ax,
                   cmap="coolwarm", cbarlabel="false discovery rate")
texts = annotate_heatmap(im, valfmt="{x:.1f}")

fig.tight_layout()
plt.savefig("heatmap_dicentrics_percentage.png", bbox_inches="tight")
plt.close()


fig, ax = plt.subplots(figsize=(12,9))

plt.title("False positive rate (fragments)", fontsize=16)

im, cbar = heatmap(plot_data[1:,1:,1]*100, confidences, votes, ax=ax,
                   cmap="coolwarm", cbarlabel="false discovery rate")
texts = annotate_heatmap(im, valfmt="{x:.1f}")

fig.tight_layout()
plt.savefig("heatmap_fragments_percentage.png", bbox_inches="tight")
plt.close()
