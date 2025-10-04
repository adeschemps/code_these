import argparse
import os
import pickle
from typing import Tuple

import sys

sys.path.append("/net/serpico-fs2/adeschem/code/detection_boosting")

import torch
from torchvision import transforms
from tqdm import tqdm
from utils.datamodules.datamodule import HeatmapDatamodule
from utils.datamodules.normalizations import NoBackgroundNorm
from utils.evaluation.heatmap_scoring import predictions
from utils.models.unet_model import DownsamplingUnet
import numpy as  np 
import matplotlib.pyplot as plt 
import seaborn as sns 
import sklearn 
import ipdb 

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
subsets = datamodule.subsets

model_names = ["epoch_{}.pth".format(str(index)) for index in range(50,100)]
model_names = [os.path.join(args.save_ckpt_path, args.exp_name, name) for name in model_names]
criterion = torch.nn.MSELoss(reduction="sum")

classes = {
           "dic": {"precisions": [], "recalls": [], "fdrs": []},
           "frag": {"precisions": [], "recalls": [], "fdrs": []}
          }

model_precisions, model_recalls = [], []

for model in model_names:

    print("model: {}".format(model))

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

    sum_loss, reg_loss, preds, inputs, heatmaps = predictions(val_dataloader=val_dataloader,
                                                              unet_model=unet_model,
                                                              criterion=criterion,
                                                              reg_lambda=args.reg_lambda)
    
    precisions, recalls= [], []

    for confidence in np.linspace(0.01, 1, 11):

        # retrieving co-detections and co-occurences

        co_occurrences, co_detections = [], []

        for index, (hmap, pred) in tqdm(enumerate(zip(heatmaps, preds)), total=len(heatmaps)):

            sums = torch.sum(hmap, dim=(0,2,3))

            if sums[0] > 0 and sums[1] > 0: 

                co_occurrences.append(1)
            
            else:

                co_occurrences.append(0)

            thresh_pred = pred > confidence

            pred_sums = torch.sum(thresh_pred, dim=(0,2,3))

            if pred_sums[0] > 0 and pred_sums[1] > 0: 

                co_detections.append(1)
            
            else:

                co_detections.append(0)

        # computing precision and recall for a given confidence threshold 

        precisions.append(sklearn.metrics.precision_score(co_occurrences, co_detections,zero_division=1))
        recalls.append(sklearn.metrics.recall_score(co_occurrences, co_detections))

    model_precisions.append(precisions)
    model_recalls.append(recalls)

ipdb.set_trace()

model_precisions, model_recalls = np.array(model_precisions), np.array(model_recalls)

fig, ax = plt.subplots(figsize=(12, 8))

median_precision = np.quantile(model_precisions, 0.5, 0)
q_5_precision = np.quantile(model_precisions, 0.05, 0)
q_95_precision = np.quantile(model_precisions, 0.95, 0)

median_recall = np.quantile(model_recalls, 0.5, 0)
q_5_recall = np.quantile(model_recalls, 0.05, 0)
q_95_recall = np.quantile(model_recalls, 0.95, 0)

ax.plot(np.linspace(0.01, 1, 11), median_precision, color="red", label="precision")
ax.fill_between(np.linspace(0.01, 1, 11), q_5_precision, q_95_precision, color="red", alpha=0.2)

ax.plot(np.linspace(0.01, 1, 11), median_recall, color="blue", label="recall")
ax.fill_between(np.linspace(0.01, 1, 11), q_5_recall, q_95_recall, color="blue", alpha=0.2)

plt.legend(loc="upper left", fontsize=16)
ax.set_facecolor('whitesmoke')
ax.grid()
ax.set_xlabel("confidence", fontsize=16)
ax.set_ylabel("precision, recall", fontsize=16)
ax.set_title("median precision-recall curve for co-occurrence detection", fontsize=16)




            
            



        
        





