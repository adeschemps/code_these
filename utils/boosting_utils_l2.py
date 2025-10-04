import torch
from typing import Tuple, List, Dict
from torchvision import transforms 
from skimage.measure import label
import matplotlib.pyplot as plt 
from PIL import Image 
from torchvision.utils import make_grid
from typing import Tuple, Dict, List 
import numpy as np 
import os 


def score_batch(pred_heatmap: torch.Tensor,
                true_heatmap: torch.Tensor,
                threshold: float = 0.01,
                reduction: str = "sum"):

    n_samples = pred_heatmap.size()[0]
    local_stats = torch.zeros((n_samples, pred_heatmap.size()[1]))
    criterion = torch.nn.MSELoss(reduction=reduction)

    for batch_sample in range(n_samples):

        for class_index in range(pred_heatmap.size()[1]):
            
            with torch.no_grad():

                mse = criterion(pred_heatmap[batch_sample, class_index], true_heatmap[batch_sample, class_index])
                        
            local_stats[batch_sample, class_index] = mse
    
    return local_stats

def make_histogram(sample_weights: torch.Tensor, save_path: str):

    fig, ax = plt.subplots(1, figsize=(12, 10))
    plt.hist(sample_weights[:,1].squeeze().numpy(),
             bins=100,
             color="red",
             density=True)
    plt.savefig(os.path.join(save_path, "weights_histogram.png"))
    plt.close()

    return fig

def load_image(filename: str,
               image_size: Tuple[int] = (1008, 888),
               in_padding: transforms = transforms.Pad(padding=(0,4)),
               to_tensor: transforms = transforms.ToTensor(),
               image_norm: transforms = transforms.Normalize(mean=(0.83,), std=(0.12,))):

    img = Image.open(filename)

    if img.size != image_size:

        img = img.resize(size=image_size)

    img_tensor = to_tensor(img).unsqueeze(0)
    norm_img, img_tensor = in_padding(image_norm(img_tensor)), in_padding(img_tensor)

    return norm_img, img_tensor

def update_weights(weighted_error: torch.Tensor,
                   sample_stats: torch.Tensor,
                   sample_weights: torch.Tensor,
                   eta: float):

    for class_index in range(sample_stats.size()[1] - 1):

        exp_term = torch.exp(eta*sample_stats[sample_stats[:,0] == 1,class_index])
        new_weights = sample_weights[sample_weights[:,0] == 1, 1]*exp_term 
        new_weights = new_weights / torch.sum(new_weights)

    return new_weights, ckpt_lambda