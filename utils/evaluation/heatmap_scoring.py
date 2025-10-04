from sklearn.metrics import confusion_matrix 
from torch.nn.functional import softmax
from torchvision.utils import make_grid
from torch.utils.data import DataLoader
from skimage.measure import label
import matplotlib.pyplot as plt
from torch import nn, sigmoid
import seaborn as sn 
import pandas as pd 
import numpy as np 
import torch 

from typing import List, Tuple
import ipdb 
from torchvision import transforms
import os 

from utils.models.regularizations import tv_l1_reg, sparse_variation
from utils.models.regularizations import image_gradient

from tqdm import tqdm

def predictions(val_dataloader: DataLoader,
                unet_model: nn.Module,
                criterion: nn.Module,
                reg_lambda: float = 0) -> Tuple:

    batch_size = val_dataloader.batch_size
    loss = 0
    regularization_loss = 0
    predictions, inputs, heatmaps = [], [], []

    unet_model.eval()

    for image, label, unnorm_images, *other in val_dataloader:

        if torch.cuda.is_available():
            image = image.cuda()
            label = label.cuda()

        with torch.no_grad():

            prediction = unet_model.forward(image).detach()

            if isinstance(criterion, torch.nn.modules.loss.MSELoss): 

                prediction = sigmoid(prediction)

            elif isinstance(criterion, torch.nn.modules.loss.CrossEntropyLoss):

                prediction = torch.nn.functional.softmax(prediction, dim=1)

            if reg_lambda != 0:

                reg = sparse_variation(prediction).sum()
                reg_loss = reg_lambda*reg

            batch_loss = criterion(label, prediction)

            if reg_lambda != 0:
                
                batch_loss = batch_loss + reg_loss 
                regularization_loss += reg_loss.item()

            loss += batch_loss.item()
        
        for index in range(prediction.size()[0]):

            predictions.append(prediction[index].unsqueeze(0).cpu())
            inputs.append(unnorm_images[index].unsqueeze(0).cpu())
            heatmaps.append(label[index].unsqueeze(0).cpu())

    unet_model.train()

    return loss / len(val_dataloader)*batch_size, regularization_loss / len(val_dataloader)*batch_size, predictions, inputs, heatmaps

def prediction_grid(predictions: List[torch.Tensor],
                    inputs: List[torch.Tensor],
                    nrow: int,
                    blend_factor: float = 0.6,
                    upsample: transforms = None,
                    class_indices: List[int] = [0,1,2]) -> torch.Tensor:
    
    """
    makes a prediction grid for a spot detection model. 

    args:
        -(List[torch.Tensor]) predictions: list of prediction tensors, of size [1,len(class_indices), height, width]
        -(List[torch.Tensor]) inputs: list of tensors containing input images
        -(int) nrow: number of rows in the grid
        -(float) blend_factor: percentage of heatmap vs input image in the final image 
        -(torchvision.transforms) upsample: eventual upsampling transform in case of low resolution output model
        -(List[int]) class_indices: list of class channels predicted by the model. 
    """

    n_images = int(nrow ** 2)
    softmax_grid_images = []
    index_values = np.random.choice(len(predictions), n_images, replace=False)

    for index in index_values:

        prediction, label = predictions[index], inputs[index]
                
        if upsample is not None:
            prediction = upsample(prediction)
        
        to_plot = torch.zeros((1,3,prediction.size()[-2], prediction.size()[-1]))
        to_plot[:,class_indices] = prediction
        blended_soft = label.cpu() * (1 - blend_factor) + to_plot.cpu() * blend_factor
        softmax_grid_images.append(blended_soft)

    softmax_grid_images = torch.cat(softmax_grid_images)
    softmax_grid = make_grid(softmax_grid_images, nrow=nrow, normalize=False)

    return softmax_grid

def gradient_grid(predictions: List[torch.Tensor],
                  nrow: int,
                  upsample = None) -> torch.Tensor:
    
    """
    makes a prediction grid for a spot detection model. 

    args:
        -(List[torch.Tensor]) predictions: list of prediction tensors, of size [1,len(class_indices), height, width]
        -(List[torch.Tensor]) inputs: list of tensors containing input images
        -(int) nrow: number of rows in the grid
        -(float) blend_factor: percentage of heatmap vs input image in the final image 
        -(torchvision.transforms) upsample: eventual upsampling transform in case of low resolution output model
        -(List[int]) class_indices: list of class channels predicted by the model. 
    """

    n_images = int(nrow ** 2)
    grad_images = []
    index_values = np.random.choice(len(predictions), n_images, replace=False)

    for index in index_values:

        prediction = predictions[index]
        grad_prediction = image_gradient(prediction)
        grad_prediction = (grad_prediction - torch.min(grad_prediction)) / (torch.max(grad_prediction) - torch.min(grad_prediction))
                
        if upsample is not None:
            grad_prediction = upsample(grad_prediction)

        grad_images.append(grad_prediction)

    grad_images = torch.cat(grad_images)
    grad_grid = make_grid(grad_images, nrow=nrow, normalize=False)

    return grad_grid

def histogram_maximums(val_dataloader, model_ensemble):

    maximums = {"frag": [],
                "dic": [],
                "ring": []}
    maximums_aberr = {"frag": [],
                      "dic": [],
                      "ring": []}

    for index, (image, heatmap, unnorm_image) in tqdm(enumerate(val_dataloader), total=len(val_dataloader)):

        is_aberr = []

        for index in range(heatmap.size()[0]):

            class_hmap = heatmap[:,index,:,:].squeeze().numpy()
            thresh_hmap = class_hmap > 0.01
            objects = label(thresh_hmap, background=0)
            n_objects = len(np.unique(objects)) - 1

            if n_objects == 0:

                is_aberr.append(False)

            
            else:

                is_aberr.append(True)
        
        ensemble_stack = model_ensemble.inference(image.cuda())

        for bool_aberr in is_aberr:

            for class_index, class_key in enumerate(maximums.keys()):

                for model_index, model_key in enumerate(maximums[class_key].keys()):

                    if bool_aberr:

                        maximums_aberr[class_key][model_key].append(torch.max(ensemble_stack[model_index, class_index,:,:]).item())
                    
                    else:

                        maximums[class_key][model_key].append(torch.max(ensemble_stack[model_index, class_index,:,:]).item())


def confusion_matrices(pred_heatmaps: List[torch.Tensor],
                       true_heatmaps: List[torch.Tensor],
                       save_path: str,
                       normalization_factor: float = 56.49,
                       classes: Tuple[str] = ("frag", "dic", "ring")) -> None:

    true_counts = {name: [] for name in classes}
    pred_counts = {name: [] for name in classes}

    for index_image, (pred_heatmap, true_heatmap) in enumerate(zip(pred_heatmaps, true_heatmaps)):
    
        for index, key in enumerate(true_counts.keys()):

            thresh_hmap = (true_heatmap[:, index] > 0.1)
            cc = label(thresh_hmap.squeeze().cpu().numpy().astype(int), background=0)
            true_count = int(np.sum(np.unique(cc) > 0))
            pred_count = int(torch.round(torch.sum(pred_heatmap[:, index])/normalization_factor))

            true_counts[key].append(true_count)
            pred_counts[key].append(pred_count)
        
    for index, key in enumerate(true_counts.keys()):
        
        conf_matrix = confusion_matrix(np.array(true_counts[key]),
                                       np.array(pred_counts[key]),
                                       normalize="true")
        df_cm = pd.DataFrame(conf_matrix)
        fig, ax = plt.subplots(figsize=(10,10))
        sn.set(font_scale=1.4) # for label size
        sn.heatmap(df_cm, annot=True, annot_kws={"size": 12}, cmap="YlGnBu") # font size
        plt.savefig(os.path.join(save_path, "confmatrix_{}.png".format(key)))
        plt.close()