from utils.datamodules.normalizations import ClassicHmapNorm, NoBackgroundNorm
from utils.evaluation.simple_spatial_scoring import make_curve, make_plots
from utils.evaluation.heatmap_scoring import predictions, prediction_grid
from utils.boosting_utils import score_batch, make_histogram, load_image
from utils.evaluation.heatmap_scoring import confusion_matrices
from utils.datamodules.datamodule import HeatmapDatamodule
from utils.models.unet_model import DownsamplingUnet
from utils.models.regularizations import tv_l1_reg
from torch.utils.data import DataLoader
from torchvision import transforms

from utils.boosting_utils import update_weights, image_grids
from torch import nn
import torch

from tqdm import tqdm

from skimage.measure import label
from torchvision.transforms import ToTensor 
from typing import List, Dict, Tuple
import torchvision
import pickle

import numpy as np 
from PIL import Image 
from torchvision.utils import make_grid 

import matplotlib.pyplot as plt
import argparse
import wandb

import os 

from pathlib import Path 
import ipdb 

parser = argparse.ArgumentParser()

# training arguments 

parser.add_argument("--device", type=str, default="cuda", help="device to run computations on")
parser.add_argument("--epochs", type=int, default=100, help="number of training epochs")
parser.add_argument("--learning_rate", type=float, default=0.3, help="gradient descent learning rate")
parser.add_argument("--weight_decay", type=float, default=0.1, help="weight decay parameter")
parser.add_argument("--batch_size", type=int, default=12, help="batch size for gradient descent")
parser.add_argument("--log_interval", type=int, default=1, help="interval (in epochs) between logging periods")
parser.add_argument("--validate", type=bool, default=True, help="running validation period")

# boosting arguments 

parser.add_argument("--eta", type=float, default=0.01, help="autocorrelation of weights")
parser.add_argument("--boosting_start", type=int, default=20, help="when should boosting weighting procedure start")
parser.add_argument("--boosting_update", type=bool, default=False, help="training with adaboost for reweighting of samples and checkpoints")
parser.add_argument("--boosting_weighting", type=bool, default=True, help="training with adaboost for reweighting of samples and checkpoints")

# regularization arguments

parser.add_argument("--reg_lambda", type=float, default=0.0, help="lambda value for TV-L1 regularization")

# datamodule arguments

parser.add_argument("--pickle_root", type=str, default="/net/serpico-fs2/adeschem/data/metaphase_data/strong_annotations/training_datasets/image_regression/full_dataset/full_dataset.pickle")
parser.add_argument("--num_workers", type=int, default=4, help="number of dataloader workers")
parser.add_argument("--test_rate", type=float, default=0.1, help="percentage of images to keep for testing")
parser.add_argument("--seed", type=int, default=1, help="seed for dataset splitting")
parser.add_argument("--classes", type=Tuple[str], default=("dic",))
parser.add_argument("--image_size", type=Tuple[int], default=(1008,888), help="default image size")
parser.add_argument("--in_padding", type=Tuple[int], default=(0,4), help="padding added to the image before going in the model")
parser.add_argument("--out_padding", type=Tuple[int], default=(0,1), help="padding added to the output heatmap")
parser.add_argument("--downsampling_factor", type=float, default=0.25, help="scale factor for each side of the heatmap wrt the default image size")
parser.add_argument("--heatmap_sigma", type=float, default=7, help="sigma for the gaussian kernel to compute the heatmap")
parser.add_argument("--train_shuffle", type=bool, default=True, help="should training data be shuffled ?")

# loading from checkpoint arguments 

parser.add_argument("--load_ckpt_path", type=str, default=None)
parser.add_argument("--save_ckpt_path", type=str, default="/net/serpico-fs2/adeschem/code/detection_boosting/trained_models")
parser.add_argument("--plot_folder", type=str, default="/net/serpico-fs2/adeschem/code/detection_boosting/plot_folder")
parser.add_argument("--exp_name", type=str, default="weighting_scaled_lr_noreg")

args = parser.parse_args()

print("run arguments: {}".format(args))

wandb.init(project="boosting_detection", name=args.exp_name)
wandb.config.update(args)

def train(train_dataloader: DataLoader,
          val_dataloader: DataLoader,
          unet_model: nn.Module,
          criterion: nn.Module,
          epochs: int,
          log_interval: int,
          optimizer: torch.optim,
          validate: bool,
          annotation_list: List[Dict],
          image_norm: transforms,
          subsets: List,
          reg_lambda: float,
          device: str,
          classes: Tuple[str],
          out_padding: torchvision.transforms,
          upsample,
          boosting_weighting: bool,
          boosting_update: bool,
          eta: float,
          boosting_start: int,
          start_epoch: int,
          checkpoint_dir: str,
          plot_folder: str) -> None:

    to_tensor = ToTensor()

    # first column: index is in train set, second column: weight (same for sample_stats)

    total_len = sum([len(sub) for sub in subsets])
    sample_weights = torch.zeros((total_len,2))
    sample_weights[subsets[0],:] = 1

    # initial sample weight is 1/n

    sample_weights[:,1] = sample_weights[:,1] / torch.sum(sample_weights[:,0])
    sample_stats = torch.zeros((total_len, 1 + 2*len(classes)))
    sample_stats[subsets[0],0] = 1

    for epoch in range(epochs - start_epoch):

        weighted_error = 0 

        with tqdm(train_dataloader, unit="batch") as tepoch:

            for images, labels, unnorm_image, idx in tepoch:

                tepoch.set_description(f"Epoch {epoch + start_epoch}")

                images = images.float().to(device)
                labels = labels.float().to(device)

                # input and label are multiplied by torch.sqrt(batch_weights), so that 
                # square loss is weighted by the correct amount

                batch_weights = sample_weights[idx.long().squeeze(),1]
                batch_weights = torch.sqrt(batch_weights)
                batch_weights = batch_weights.view((batch_weights.size()[0], 1, 1, 1)).cuda()
                
                prediction = unet_model.forward(images)
                prediction = torch.sigmoid(prediction)

                if boosting_weighting: 
                    
                    train_loss = criterion(batch_weights*prediction, batch_weights*labels) / torch.sum(batch_weights)

                    # updating weighted loss based on per-image scores 

                    local_stats = score_batch(pred_heatmap=prediction, true_heatmap=labels)
                    stat_prod = 1 - torch.mean(local_stats, dim=1)
                    stat_prod *= sample_weights[idx.long().squeeze(),1]
                    weighted_error += torch.sum(stat_prod)

                    sample_stats[idx.long().squeeze(),1:] = local_stats
                    
                else: 

                    train_loss = criterion(prediction, labels) 

                if reg_lambda > 0.0:
                    
                    heatmap_reg = tv_l1_reg(prediction).sum()
                    train_loss += reg_lambda*heatmap_reg
                    wandb.log({"regularization": ((reg_lambda*heatmap_reg)/images.size()[0]).item()})

                unet_model.zero_grad()
                train_loss.backward()
                optimizer.step()

                tepoch.set_postfix(loss=train_loss.item()/images.size()[0])
                wandb.log({"train loss": train_loss.item()/images.size()[0]})

            if epoch >= boosting_start and boosting_update: 
                
                # computing checkpoint weight, updating sample weights
                # retrieving lowest and highest weighted images, computing the prediction grid for analysis
                # logging histogram of sample weights

                new_weights, ckpt_lambda = update_weights(weighted_error=weighted_error,
                                                          sample_stats=sample_stats,
                                                          sample_weights=sample_weights)
                low_grid, high_grid = image_grids(sample_weights=sample_weights,
                                                  annotation_list=annotation_list,
                                                  upsample=upsample)
                fig = make_histogram(sample_weights[sample_weights[:,0] == 1])
                sample_weights[sample_weights[:,0] == 1,1] = new_weights

                wandb.log({"checkpoint weight": ckpt_lambda,
                           "weighted error rate": weighted_error,
                           "predictions on highest weighted images": wandb.Image(high_grid),
                           "predictions on lowest weighted images": wandb.Image(low_grid)})
                wandb.log({"histogram of sample weights": wandb.plot.histogram(wandb.Table(data = sample_weights[:,1].squeeze().numpy(),
                                                                               columns="sample weights"),
                                                                               title="sample weights histogram")})

            if epoch % log_interval == 0 and validate:

                torch.save(unet_model.state_dict(),
                           os.path.join(checkpoint_dir, "epoch_" + str(epoch + start_epoch) + ".pth"))

                unet_model.eval()

                with torch.no_grad():
                    sum_loss, reg_loss, preds, inputs, heatmaps = predictions(val_dataloader=val_dataloader,
                                                                              unet_model=unet_model,
                                                                              criterion=criterion,
                                                                              reg_lambda=reg_lambda)
                    pred_grid = prediction_grid(predictions=preds,
                                                inputs=inputs,
                                                nrow=5,
                                                upsample=upsample)
                    stat_curves, confidences = make_curve(pred_heatmaps=preds,
                                                          true_heatmaps=heatmaps,
                                                          classes={obj_class: i for obj_class, i in zip(classes, range(len(classes)))})
                    make_plots(curves=stat_curves, confidences=confidences, classes=classes, save_path=plot_folder)
                    confusion_matrices(pred_heatmaps=preds,
                                       true_heatmaps=heatmaps,
                                       save_path=plot_folder,
                                       normalization_factor=19.1867,
                                       classes=classes)
                                       
                wandb.log({"validation loss": sum_loss,
                           "softmax val grid": wandb.Image(pred_grid)})
                
                if reg_lambda != 0: 

                    wandb.log({"validation regularization": reg_loss})

                # logging matplotlib plots

                for c in classes:

                    wandb.log(
                              {
                               "confusion matrix": wandb.Image(os.path.join(plot_folder, "confmatrix_{}.png".format(c))),
                               "pr, rc and fdr": wandb.Image(os.path.join(plot_folder, "statistics_{}.png".format(c)))
                              }
                             )

                unet_model.train()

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

torch.cuda.manual_seed(1)
unet_model = DownsamplingUnet(
    encoder_name="resnet18",
    encoder_depth=4,
    decoder_channels=[256, 128],
    encoder_weights=None,
    in_channels=1,
    classes=1,
)
unet_model = unet_model.cuda()

optimizer = torch.optim.Adam(unet_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
criterion = torch.nn.MSELoss(reduction="sum")

if args.load_ckpt_path is not None:

    unet_model.load_state_dict(torch.load(args.load_ckpt_path))
    start_epoch = int(args.load_ckpt_path.split("_")[-1].split(".")[0])

else:

    start_epoch = 0
    checkpoint_dir = os.path.join(args.save_ckpt_path, args.exp_name)
    Path(os.path.join(args.save_ckpt_path, args.exp_name)).mkdir(parents=True, exist_ok=True)
    
Path(os.path.join(args.plot_folder, args.exp_name)).mkdir(parents=True, exist_ok=True)

train(train_dataloader=train_dataloader,
      val_dataloader=val_dataloader,
      unet_model=unet_model,
      criterion=criterion,
      epochs=args.epochs,
      log_interval=args.log_interval,
      optimizer=optimizer,
      validate=args.validate,
      annotation_list=annotation_list,
      image_norm=image_norm,
      subsets=datamodule.subsets,
      reg_lambda=args.reg_lambda,
      device=args.device,
      classes=args.classes,
      out_padding=args.out_padding,
      upsample=torch.nn.Upsample(scale_factor=int(1/args.downsampling_factor)),
      boosting_weighting=args.boosting_weighting,
      boosting_update=args.boosting_update,
      eta=args.eta, 
      boosting_start=args.boosting_start,
      start_epoch=start_epoch,
      checkpoint_dir=checkpoint_dir,
      plot_folder=os.path.join(args.plot_folder, args.exp_name))

