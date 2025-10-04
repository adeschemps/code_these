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
from tqdm import tqdm
from utils.datamodules.augmented_datamodule import HeatmapDatamodule
from utils.datamodules.normalizations import NoBackgroundNorm
from utils.evaluation.heatmap_scoring import (gradient_grid,
                                              prediction_grid,
                                              predictions)
from utils.evaluation.simple_spatial_scoring import make_eval, make_plots
from utils.models.regularizations import tv_l1_reg, sparse_variation
from utils.models.unet_model import DownsamplingUnet
import albumentations as A 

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

parser.add_argument("--reg_lambda", type=float, default=0.2, help="lambda value for TV-L1 regularization")
parser.add_argument("--reg_rho", type=float, default=0.1, help="lambda value for TV-L1 regularization")

# datamodule arguments

parser.add_argument("--pickle_root", type=str, default="/net/serpico-fs2/adeschem/data/metaphase_data/strong_annotations/training_datasets/image_regression/full_dataset/full_dataset.pickle")
parser.add_argument("--num_workers", type=int, default=0, help="number of dataloader workers")
parser.add_argument("--test_rate", type=float, default=0.1, help="percentage of images to keep for testing")
parser.add_argument("--seed", type=int, default=1, help="seed for dataset splitting")
parser.add_argument("--classes", type=Tuple[str], default=("dic", "frag",))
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
parser.add_argument("--exp_name", type=str, default="run_final_papier_aug_reg_lambda_02_rho_01")
parser.add_argument("--wandb", type=bool, default=False, help="use wandb logging ?")
args = parser.parse_args()

print("run arguments: {}".format(args))

if args.wandb:
    wandb.init(project="boosting_detection", name=args.exp_name)
else:
    wandb.init(mode="disabled")

def train(train_dataloader: DataLoader,
          val_dataloader: DataLoader,
          unet_model: nn.Module,
          criterion: nn.Module,
          epochs: int,
          log_interval: int,
          optimizer,
          validate: bool,
          reg_lambda: float,
          reg_rho: float,
          device: str,
          classes: List[str],
          upsample,
          start_epoch: int,
          checkpoint_dir: str,
          plot_folder: str) -> None:

    for epoch in range(epochs - start_epoch):

        with tqdm(train_dataloader, unit="batch") as tepoch:

            for images, labels, unnorm_image, idx in tepoch:

                tepoch.set_description(f"Epoch {epoch + start_epoch}")

                images = images.float().to(device)
                labels = labels.float().to(device)

                prediction = unet_model.forward(images)
                prediction = torch.sigmoid(prediction)
                train_loss = criterion(prediction, labels)

                if reg_lambda > 0.0:
                    
                    heatmap_reg = sparse_variation(image=prediction, rho=reg_rho).sum()
                    train_loss += reg_lambda*heatmap_reg
                    wandb.log({"regularization": ((reg_lambda*heatmap_reg)/images.size()[0]).item()})

                unet_model.zero_grad()
                train_loss.backward()
                optimizer.step()

                tepoch.set_postfix(loss=train_loss.item()/images.size()[0])
                wandb.log({"train loss": train_loss.item()/images.size()[0]})
                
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
                                            upsample=upsample,
                                            class_indices=[i for i in range(len(classes))])
                grad_grid = gradient_grid(predictions=preds,
                                            nrow=5,
                                            upsample=upsample)
                stat_curves, confidences, conf_surfaces = make_eval(pred_heatmaps=preds,
                                                                    true_heatmaps=heatmaps,
                                                                    classes={obj_class: i for obj_class, i in zip(classes, range(len(classes)))})
                make_plots(curves=stat_curves,
                            confidences=confidences, 
                            classes=classes,
                            save_path=plot_folder, 
                            conf_surfaces=conf_surfaces)

                wandb.log({"validation loss": sum_loss,
                           "softmax val grid": wandb.Image(pred_grid),
                           "gradient module grid": wandb.Image(grad_grid)})
                
                if reg_lambda != 0: 

                    wandb.log({"validation regularization": reg_loss})

                # logging matplotlib plots

                for c in classes:

                    wandb.log(
                              {
                               "pr, rc and fdr, class: {}".format(c): wandb.Image(os.path.join(plot_folder, "statistics_{}.png".format(c))),
                               "confidence vs precision per count, class: {}".format(c): wandb.Image(os.path.join(plot_folder, "per_class_precision_{}.png".format(c))),
                               "confidence vs recall per count, class {}".format(c): wandb.Image(os.path.join(plot_folder, "per_class_recall_{}.png".format(c)))
                              }
                             )

                unet_model.train()

color_and_classes = {"dic": "red", "frag": "blue", "ring":"yellow"}

hmap_norm = NoBackgroundNorm()
image_norm = transforms.Normalize(mean=(0.83,), std=(0.12,))

flips = A.Compose([A.HorizontalFlip(p=0.5),
                   A.VerticalFlip(p=0.5)
                  ])

augmentations = A.Compose([A.GaussianBlur(sigma_limit=(50, 100), p=0.5),
                           A.GaussNoise(var_limit=(50, 100), p=0.5),
                           A.ColorJitter(p=0.2),
                           A.Downscale(p=0.2),
                           A.InvertImg(p=0.5),
                           A.Posterize(p=0.5)])
 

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
                               image_norm=image_norm,
                               flips=flips,
                               augmentations=augmentations)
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
      reg_lambda=args.reg_lambda,
      reg_rho=args.reg_rho,
      device=args.device,
      classes=args.classes,
      upsample=torch.nn.Upsample(scale_factor=int(1/args.downsampling_factor)),
      start_epoch=start_epoch,
      checkpoint_dir=os.path.join(args.save_ckpt_path, args.exp_name),
      plot_folder=os.path.join(args.plot_folder, args.exp_name))

