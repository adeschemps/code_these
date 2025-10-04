import sys

sys.path.append("/net/serpico-fs2/adeschem/code/detection_boosting")

from utils.evaluation.simple_spatial_scoring import score_ensemble
from utils.datamodules.normalizations import NoBackgroundNorm
from utils.datamodules.datamodule import HeatmapDatamodule
from utils.models.ensemble import Ensemble
from torchvision import transforms
import torch 

from tqdm import tqdm
import argparse
import pickle
import os 

from typing import Tuple, List, Dict
from skimage.measure import label 
import numpy as np 
import ipdb 

import matplotlib.pyplot as plt 
from matplotlib import cm
from matplotlib.ticker import LinearLocator
from torchvision.utils import make_grid, save_image 
from statsmodels.stats.inter_rater import fleiss_kappa 
from random import sample 
import ipdb 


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
parser.add_argument("--exp_name", type=str, default="run_final_papier_noreg_noaug")

args = parser.parse_args()

def fleiss_kappa_votes(predictions: List[torch.Tensor],
                       ground_truths: List[torch.Tensor],
                       c_thresholds,
                       classes: Dict):
    
    votes = {k: [] for k in classes}

    for class_index, key in enumerate(votes.keys()):

        for _, (prediction, ground_truth) in tqdm(enumerate(zip(predictions, ground_truths)), total=len(predictions)):

            thresh_gt = ground_truth[:,class_index] > 1e-6
            connected_components = label(thresh_gt.numpy().astype(np.uint8), background=0)

            for cc in np.unique(connected_components):
                
                votes_yes, votes_no = 0, 0

                if cc > 0:
                    
                    single_hmap = (connected_components == cc)

                    # iterating over ensemble members to tally binary votes 

                    for ensemble_index in range(prediction.size()[0]):
                    
                        # computing intersection of prediction and ground truth object 

                        pred_hmap = (prediction[ensemble_index,class_index] > c_thresholds[class_index]).numpy().astype(np.uint8)
                        intersection = single_hmap*pred_hmap 

                        # if this intersection is not empty, this ensemble member voted for this object

                        cc_intersection = label(intersection, background=0)

                        if len(np.unique(cc_intersection)) - 1 == 0:

                            votes_no += 1
                        
                        else:

                            votes_yes += 1 
                    
                    votes[key].append([votes_no, votes_yes])
    
    return votes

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

# ensemble agreement vs confidence 

model_names = ["epoch_{}.pth".format(index) for index in range(50,100)]
model_names = [(os.path.join(args.save_ckpt_path, args.exp_name, model_name), "resnet18") for model_name in model_names]

n_repeats, confidence_threshold = 50, 0.1 
precisions, recalls, fdrs = {k: [] for k in args.classes}, {k: [] for k in args.classes}, {k: [] for k in args.classes}

# first dimension: repeats, second dimension: confidences, third dimension: class

kappas = np.zeros(shape=(n_repeats, 11, 2))

for repeat in range(n_repeats):

    sampled = sample(model_names, 10)
    print("sampled: {}".format(sampled))
    ensemble = Ensemble(models=sampled, n_classes=2)
    predictions, heatmaps = [], []

    for index, (image, heatmap, unnorm_image, indices) in tqdm(enumerate(val_dataloader), total=len(val_dataloader)):

        with torch.no_grad():

            ensemble_stack = ensemble.inference(image)

        predictions.append(ensemble_stack.cpu())
        heatmaps.append(heatmap)

    # retrieving maximums

    """
    max_dic, max_frag = 0, 0

    for i, pred_heatmap in tqdm(enumerate(predictions), total=len(predictions)):

        local_max_dic, local_max_frag = torch.amax(pred_heatmap, dim=(0,2,3))

        if local_max_dic > max_dic:
            
            max_dic = local_max_dic

        if local_max_frag > max_frag:
            
            max_frag = local_max_frag

    conf_dic = np.arange(0.01, max_dic, (max_dic-0.01) / 10)
    conf_frag = np.arange(0.01, max_frag, (max_frag-0.01) / 10)
    confidences = np.stack((conf_dic, conf_frag), 1)
    """

    confidences = np.stack([np.linspace(0,1,11), np.linspace(0,1,11)], 1)
    
    for conf_index, conf in enumerate(confidences):

        print('confidence: {}'.format(conf))


        votes = fleiss_kappa_votes(predictions=predictions,
                                    ground_truths=heatmaps, 
                                    c_thresholds=conf, 
                                    classes=args.classes)
                                    
        for class_index, class_key in enumerate(args.classes):


            kappas[repeat, conf_index, class_index] = fleiss_kappa(np.array(votes[class_key]))

stats = {"precision": precisions, "recalls": recalls, "fdrs": fdrs}

cropped_kappas = kappas[:,1:-1,:]

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(24, 8))

for class_index, class_key in enumerate(("dicentrics", "fragments")):

    q_50_stat = np.quantile(cropped_kappas[:,:,class_index], 0.5, 0)
    q_5_stat = np.quantile(cropped_kappas[:,:,class_index], 0.05, 0)
    q_95_stat = np.quantile(cropped_kappas[:,:,class_index], 0.95, 0)

    confidence = np.linspace(0,1,11)[1:-1]

    #ipdb.set_trace()

    ax[class_index].fill_between(confidence, q_5_stat, q_95_stat, color="red", alpha=0.2)
    ax[class_index].plot(confidence, q_50_stat, color="red", label="agreement for class {}".format(class_key))
    ax[class_index].grid()
    ax[class_index].set_xlim([np.min(confidence), np.max(confidence)])
    ax[class_index].set_ylim([0, 1])
    ax[class_index].set_facecolor('whitesmoke')
    ax[class_index].set_title("agreement vs confidence, {} class".format(class_key), fontsize=16)

    ax[class_index].set_xlabel("confidence", fontsize=16)
    ax[class_index].set_ylabel("agreement", fontsize=16)

plt.legend(loc="upper left", fontsize=16)
plt.savefig(os.path.join("agreement_vs_confidence.png"), bbox_inches="tight")
plt.close()

                
    





