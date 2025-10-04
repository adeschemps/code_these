import torch
from typing import Tuple, List, Dict
from torchvision import transforms 
from skimage.measure import label
import matplotlib.pyplot as plt 
from PIL import Image 
from torchvision.utils import make_grid
from typing import Tuple, Dict, List 
import numpy as np 


def score_batch(pred_heatmap: torch.Tensor,
                true_heatmap: torch.Tensor,
                threshold: float = 0.01):

    n_samples = pred_heatmap.size()[0]
    local_stats = torch.zeros((n_samples, 2*pred_heatmap.size()[1]))

    for batch_sample in range(n_samples):

        for class_index in range(pred_heatmap.size()[1]):

            thresh_pred = (pred_heatmap[batch_sample,class_index] > threshold) 
            thresh_gt = (true_heatmap[batch_sample,class_index] > 1e-6)
            intersection = thresh_pred*thresh_gt

            cc_intersection = label(intersection.cpu().squeeze().numpy().astype(int), background=0)
            cc_detections = label(thresh_pred.cpu().squeeze().numpy().astype(int))
            cc_true_objects = label(thresh_gt.cpu().squeeze().numpy().astype(int))

            true_positives = max(len(np.unique(cc_intersection)) - 1, 0)
            false_positives = max(len(np.unique(cc_detections)) - 1 - true_positives, 0)
            false_negatives = max(len(np.unique(cc_true_objects)) - 1 - true_positives, 0)

            if true_positives > 0:

                precision =  true_positives / (true_positives + false_positives)
                recall = true_positives / (true_positives + false_negatives)

            elif false_positives == 0: 
                
                # weighting is different if precision or recall is 0: sample weighting should 
                # go down if there are no objects in the image, as this is a correct prediction

                precision, recall = 1, 1

            else:

                precision, recall = 0, 0 
            
            local_stats[batch_sample,2*class_index:2*(class_index + 1)] = torch.Tensor([precision, recall])
    
    return local_stats

def make_histogram(sample_weights: torch.Tensor):

    fig, ax = plt.subplots(1, figsize=(12, 10))
    plt.hist(sample_weights[:,1].squeeze().numpy(),
             bins=100,
             color="red",
             density=True)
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
                   sample_weights: torch.Tensor):

    ckpt_lambda = torch.log((1 - weighted_error)/weighted_error)
    global_prod = torch.mean(sample_stats[sample_stats[:,0] == 1, 1:], dim=1)

    exp_term = torch.exp(-eta*ckpt_lambda*global_prod)
    new_weights = sample_weights[sample_weights[:,0] == 1, 1]*exp_term 
    new_weights = new_weights / torch.sum(new_weights)

    return new_weights, ckpt_lambda

def image_grids(sample_weights: torch.Tensor,
                annotation_list: Tuple[Dict],
                unet_model: torch.nn.Module,
                upsample,
                nrow: int = 5) -> Tuple[List]:

    weights, indices = torch.sort(sample_weights[sample_weights[:,0] == 1, 1])
    indices = [int(index) for index in list(indices)]
    low_annotations, high_annotations = [], []

    for index in indices[0:int(nrow**2)]:

        low_annotations.append(annotation_list[index])

    for index in indices[-int(nrow**2):]:

        high_annotations.append(annotation_list[index])

    low_blended, high_blended = [], []

    with torch.no_grad(): 

        for l_ann in low_annotations: 
            
            norm_img, img_tensor = load_image(l_ann["filename"])
            prediction = torch.sigmoid(unet_model.forward(norm_img.cuda())).detach()
            up_prediction = upsample(prediction)

            # converting prediction to RGB 

            plot_prediction = torch.zeros((1,3, up_prediction.size()[-2], up_prediction.size()[-1]))
            plot_prediction[:,0,:,:] = up_prediction

            blended = plot_prediction.cpu()*0.6 + img_tensor.cpu()*0.4
            low_blended.append(blended)

        for h_ann in high_annotations: 

            norm_img, img_tensor = load_image(h_ann["filename"])
            prediction = torch.sigmoid(unet_model.forward(norm_img.cuda())).detach()
            up_prediction = upsample(prediction)

            # converting prediction to RGB 

            plot_prediction = torch.zeros((1,3, up_prediction.size()[-2], up_prediction.size()[-1]))
            plot_prediction[:,0,:,:] = up_prediction

            blended = plot_prediction.cpu()*0.6 + img_tensor.cpu()*0.4
            high_blended.append(blended)
    
    low_grid = make_grid(torch.cat(low_blended), nrow=nrow, normalize=False, padding=5, fill=1)
    high_grid = make_grid(torch.cat(high_blended), nrow=nrow, normalize=False, padding=5, fill=1)

    return low_grid, high_grid
