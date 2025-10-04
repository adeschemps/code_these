import argparse
import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import ipdb
import torch
import wandb
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from tqdm import tqdm
from utils.datamodules.box_datamodule import BoxDatamodule
from utils.datamodules.normalizations import NoBackgroundNorm
from utils.evaluation.simple_spatial_scoring import make_eval, make_plots
from utils.evaluation.box_evaluation import to_coordinates, predictions
from utils.models.regularizations import tv_l1_reg
from utils.models.centernet import CenterUnet

from torchvision.utils import save_image, draw_bounding_boxes
from skimage.measure import label
import numpy as np
import einops
import random

parser = argparse.ArgumentParser()

# training arguments

parser.add_argument("--device", type=str, default="cuda", help="device to run computations on")
parser.add_argument("--epochs", type=int, default=100, help="number of training epochs")
parser.add_argument("--learning_rate", type=float, default=3e-4, help="gradient descent learning rate")
parser.add_argument("--weight_decay", type=float, default=0.1, help="weight decay parameter")
parser.add_argument("--batch_size", type=int, default=12, help="batch size for gradient descent")
parser.add_argument("--log_interval", type=int, default=1, help="interval (in epochs) between logging periods")
parser.add_argument("--validate", type=bool, default=True, help="running validation period")
parser.add_argument("--lambda_hmap", type=float, default=1.0, help="weighting for heatmap loss")
parser.add_argument("--lambda_bbox", type=float, default=1.0, help="weighting for bounding box regression loss")
parser.add_argument("--lambda_offset", type=float, default=1.0, help="weighting for offset loss")
parser.add_argument("--reduction", type=str, default="sum")

# regularization arguments

parser.add_argument("--reg_lambda", type=float, default=0.0, help="lambda value for TV-L1 regularization")
parser.add_argument("--reg_rho", type=float, default=0.5, help="lambda value for TV-L1 regularization")

# datamodule arguments

parser.add_argument("--pickle_root", type=str, default="/net/serpico-fs2/adeschem/data/metaphase_data/strong_annotations/training_datasets/bboxes_dataset/full_dataset/full_dataset.pickle")
parser.add_argument("--num_workers", type=int, default=4, help="number of dataloader workers")
parser.add_argument("--test_rate", type=float, default=0.1, help="percentage of images to keep for testing")
parser.add_argument("--seed", type=int, default=1, help="seed for dataset splitting")
parser.add_argument("--classes", type=Tuple[str], default=("dic",))
parser.add_argument("--image_size", type=Tuple[int, int], default=(1008,888), help="default image size")
parser.add_argument("--in_padding", type=Tuple[int, int], default=(0,4), help="padding added to the image before going in the model")
parser.add_argument("--out_padding", type=Tuple[int, int], default=(0,1), help="padding added to the output heatmap")
parser.add_argument("--downsampling_factor", type=float, default=0.25, help="scale factor for each side of the heatmap wrt the default image size")
parser.add_argument("--heatmap_sigma", type=float, default=7, help="sigma for the gaussian kernel to compute the heatmap")
parser.add_argument("--train_shuffle", type=bool, default=True, help="should training data be shuffled ?")

# loading from checkpoint arguments

parser.add_argument("--load_ckpt_path", type=str, default=None)
parser.add_argument("--save_ckpt_path", type=str, default="/net/serpico-fs2/adeschem/code/detection_boosting/trained_models")
parser.add_argument("--plot_folder", type=str, default="/net/serpico-fs2/adeschem/code/detection_boosting/plot_folder")
parser.add_argument("--exp_name", type=str, default="centernet_irba_data_dic_only")
parser.add_argument("--wandb", type=bool, default=True)

# logging arguments

parser.add_argument("--nrow", type=int, default=4)

args = parser.parse_args()

print("run arguments: {}".format(args))

if args.wandb:
    wandb.init(project="boosting_detection", name=args.exp_name)
else:
    wandb.init(mode="disabled")

wandb.config.update(args)

def train(train_dataloader: DataLoader,
          val_dataloader: DataLoader,
          unet_model: nn.Module,
          hmap_criterion: nn.Module,
          reg_criterion: nn.Module,
          epochs: int,
          log_interval: int,
          optimizer,
          validate: bool,
          lambda_hmap: float,
          lambda_bbox: float,
          lambda_offset: float,
          downsampling_factor: float,
          device: str,
          start_epoch: int,
          checkpoint_dir: str,
          nrow: int) -> None:
    
    upsample = torch.nn.Upsample(scale_factor=int(1/args.downsampling_factor))
    colors = [(247, 168, 168), (247, 108, 108), (247, 68, 68), (247, 12, 12)]
    confidences = [0.2, 0.4, 0.6, 0.8]

    for epoch in range(epochs - start_epoch):

        with tqdm(train_dataloader, unit="batch") as tepoch:

            for images, labels, unnorm_images, bbox_hmap, offset_hmap, idx in tepoch:

                tepoch.set_description(f"Epoch {epoch + start_epoch}")

                images,labels = images.float().to(device), labels.float().to(device)
                bbox_hmap, offset_hmap = bbox_hmap.float().to(device), offset_hmap.float().to(device)

                # computing heatmap loss

                hmap_pred, bbox_pred, offset_pred = unet_model.forward(images)
                hmap_pred = torch.sigmoid(hmap_pred)
                heatmap_loss = hmap_criterion(hmap_pred, labels)

                # computing offset and bounding box losses (only computed in the center of objects, errors are not penalized elsewhere)

                where_b, where_y, where_x = torch.where(torch.sum(bbox_hmap, dim=1) > 0)
                bbox_loss = reg_criterion(bbox_pred[where_b, :, where_y, where_x], bbox_hmap[where_b, :, where_y, where_x])
                offset_loss = reg_criterion(offset_pred[where_b, :, where_y, where_x], offset_hmap[where_b, :, where_y, where_x])

                # computing global weighted loss

                train_loss = lambda_hmap*heatmap_loss + lambda_bbox*bbox_loss + lambda_offset*offset_loss

                unet_model.zero_grad()
                train_loss.backward()
                optimizer.step()

                tepoch.set_postfix(loss=train_loss.item()/images.size()[0],
                                   heatmap_loss=lambda_hmap*heatmap_loss.item()/images.size()[0],
                                   bbox_loss=lambda_bbox*bbox_loss.item()/images.size()[0],
                                   offset_loss=lambda_offset*offset_loss.item()/images.size()[0])

                wandb.log({"heatmap loss": heatmap_loss.item()/images.size()[0]})
                wandb.log({"bounding box regression loss": bbox_loss.item()/images.size()[0]})
                wandb.log({"offset regression loss": offset_loss.item()/images.size()[0]})
                wandb.log({"global training loss": train_loss.item()/images.size()[0]})

            if epoch % log_interval == 0 and validate:

                torch.save(unet_model.state_dict(),
                           os.path.join(checkpoint_dir, "epoch_" + str(epoch + start_epoch) + ".pth"))

                unet_model.eval()

                #with torch.no_grad():

                loss_dict, preds, inputs, ground_truths = predictions(val_dataloader=val_dataloader,
                                                                      unet_model=unet_model,
                                                                      hmap_criterion=criterion,
                                                                      reg_criterion=reg_criterion,
                                                                      lambda_hmap=lambda_hmap,
                                                                      lambda_bbox=lambda_bbox,
                                                                      lambda_offset=lambda_offset
                                                                      )


                wandb.log(
                          {"validation loss": loss_dict["global_loss"],
                           "validation regularization loss": loss_dict["regularization_loss"],
                           "validation heatmap loss": loss_dict["heatmap_loss"],
                           "validation bounding box loss": loss_dict["bbox_loss"],
                           "validation offset loss": loss_dict["offset_loss"]
                           }
                          )

                # logging prediction grid containing bounding boxes

                true_images, pred_images, true_heatmaps, pred_heatmaps = [], [], [], []
                random_indices = random.sample(range(len(inputs)), int((nrow**2)/2))
                s_preds, s_inputs, s_gts = [], [], []
    
                for index in random_indices:

                    s_preds.append(preds[index])
                    s_inputs.append(inputs[index])
                    s_gts.append(ground_truths[index])

                for s_pred, s_input, s_gt in zip(s_preds, s_inputs, s_gts):
                    
                    true_hmap, true_bboxes, true_offsets = s_gt["heatmap"], s_gt["bboxes"], s_gt["offsets"]

                    # plotting true heatmaps for visualization
                    
                    up_true = upsample(einops.rearrange(true_hmap, "c h w -> () c h w"))
                    true_heatmaps.append(up_true*0.5 + s_input*0.5)

                    where_y, where_x = torch.where(torch.sum(true_bboxes, dim=0) > 0)
                    true_coords = to_coordinates(where_x=where_x,
                                                 where_y=where_y,
                                                 bboxes_hmap=true_bboxes,
                                                 offsets_hmap=true_offsets,
                                                 downsampling_factor=downsampling_factor)
                    s_input = einops.rearrange(s_input, "() c h w -> c h w")
                    draw = draw_bounding_boxes((s_input*255).type(torch.uint8), torch.Tensor(true_coords), colors="red")
                    draw = (draw - torch.min(draw)) / (torch.max(draw) - torch.min(draw))
                    draw = einops.rearrange(draw, "c h w -> () c h w")
                    true_images.append(draw)

                    # computing bounding boxes coordinates for predicted heatmaps

                    pred_hmap, pred_bboxes, pred_offsets = s_pred["heatmap"], s_pred["bboxes"], s_pred["offsets"]

                    # plotting predicted heatmaps for visualization 

                    up_pred = upsample(einops.rearrange(pred_hmap, "c h w -> () c h w"))
                    pred_heatmaps.append(up_pred*0.5 + s_input*0.5)

                    # iterating over confidence thresholds 

                    draw = torch.zeros(1)
                    s_input = (s_input*255).type(torch.uint8)
                    any_bounding_box = False

                    for index, confidence in enumerate(confidences):

                        thresh_pred = torch.sum(pred_hmap, dim=0).squeeze() > confidence
                        connected_components = label(thresh_pred.numpy().squeeze(), background=0)
                        centers_x, centers_y = [], []

                        for cc in np.unique(connected_components):

                            if cc > 0:
                                # x and y are flipped in torch tensors representing images
                                where_y, where_x = np.where(connected_components == cc)
                                min_x, max_x, min_y, max_y = np.min(where_x), np.max(where_x), np.min(where_y), np.max(where_y)
                                centers_x.append(int((min_x + max_x)/2))
                                centers_y.append(int((min_y + max_y)/2))

                        where_x, where_y = torch.Tensor(centers_x), torch.Tensor(centers_y)

                        if where_x.size()[0] != 0:

                            pred_coords = to_coordinates(where_x=where_x,
                                                        where_y=where_y,
                                                        bboxes_hmap=pred_bboxes,
                                                        offsets_hmap=pred_offsets,
                                                        downsampling_factor=downsampling_factor)
                            draw = draw_bounding_boxes(s_input, torch.Tensor(pred_coords), colors=colors[index])
                            any_bounding_box = True

                    if any_bounding_box:
                        draw = (draw - torch.min(draw)) / (torch.max(draw) - torch.min(draw))
                        draw = draw*0.5 + up_pred*0.5
                        pred_images.append(draw)
                    else:
                        s_input = s_input / 255
                        s_input = einops.repeat(s_input, "c h w -> (repeat c) h w", repeat=3)
                        s_input = s_input*0.5 + up_pred*0.5
                        pred_images.append(s_input)

                images = torch.cat([torch.cat(true_images), torch.cat(pred_images)], dim=0)
                grid = make_grid(images, nrow=nrow, normalize=False)
                heatmap_grid = make_grid(torch.cat(true_heatmaps + pred_heatmaps), nrow=nrow, normalize=False)
                
                wandb.log({"prediction grid": wandb.Image(grid)})
                wandb.log({"heatmap grid": wandb.Image(heatmap_grid)})



                unet_model.train()

color_and_classes = {"dic": "red", "frag": "blue", "ring":"yellow"}

with open(args.pickle_root, "rb") as pf:
    annotation_list = pickle.load(pf)

hmap_norm = NoBackgroundNorm()
image_norm = transforms.Normalize(mean=(0.83,), std=(0.12,))

datamodule = BoxDatamodule(batch_size=args.batch_size,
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

"""
for index, (image, heatmap, unnorm_image, bbox_hmap, offset_hmap, idx) in tqdm(enumerate(val_dataloader), total=len(val_dataloader)):

    where_y, where_x = torch.where(torch.sum(bbox_hmap.squeeze(), dim=0) > 0)
    bbox_coordinates = to_coordinates(where_x=where_x,
                                      where_y=where_y,
                                      bboxes_hmap=bbox_hmap.squeeze(),
                                      offsets_hmap=offset_hmap.squeeze(),
                                      downsample_factor=0.25)
    unnorm_image = einops.rearrange(unnorm_image, "() c h w -> c h w")
    draw = draw_bounding_boxes((unnorm_image*255).type(torch.uint8), torch.Tensor(bbox_coordinates), colors="red")
    draw = (draw - torch.min(draw)) / (torch.max(draw) - torch.min(draw))
    save_image(draw, "bbox_plots/{}.png".format(str(index).zfill(4)))
"""

torch.cuda.manual_seed(1)
unet_model = CenterUnet(
    encoder_name="resnet18",
    encoder_depth=4,
    decoder_channels=[256, 128],
    encoder_weights=None,
    in_channels=1,
    classes=len(args.classes),
)
unet_model = unet_model.cuda()

optimizer = torch.optim.Adam(unet_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
criterion = torch.nn.MSELoss(reduction=args.reduction)
reg_criterion = torch.nn.L1Loss(reduction=args.reduction)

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
      hmap_criterion=criterion,
      reg_criterion=reg_criterion,
      epochs=args.epochs,
      log_interval=args.log_interval,
      optimizer=optimizer,
      validate=args.validate,
      lambda_hmap=args.lambda_hmap,
      lambda_bbox=args.lambda_bbox,
      lambda_offset=args.lambda_offset,
      downsampling_factor=args.downsampling_factor,
      device=args.device,
      start_epoch=start_epoch,
      checkpoint_dir=os.path.join(args.save_ckpt_path, args.exp_name),
      nrow=args.nrow)

