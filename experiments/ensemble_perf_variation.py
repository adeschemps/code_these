from utils.evaluation.simple_spatial_scoring import score_ensemble, score_ensemble_inter
from tqdm import tqdm
import os
import matplotlib.pyplot as plt

import torch 
import numpy as np 
from typing import List, Tuple

from torchvision import transforms 
import argparse  
from random import sample 

from utils.datamodules.normalizations import NoBackgroundNorm
from utils.datamodules.datamodule import HeatmapDatamodule
from utils.models.ensemble import Ensemble

import pickle 
import einops 

parser = argparse.ArgumentParser()

# datamodule arguments

parser.add_argument("--batch_size", type=int, default=12, help="batch size for gradient descent")
parser.add_argument("--pickle_root", type=str, default="/home/antonin-deschemps/Documents/data/training_datasets/complete_heatmap_dataset/balanced_2000_2000.pickle")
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
parser.add_argument("--save_ckpt_path", type=str, default="/home/antonin-deschemps/Documents/data/weights")
parser.add_argument("--exp_name", type=str, default="run_final_papier_noaug_reg_lambda_02_rho_01")

args = parser.parse_args()


# scoring functions 

def compute_interpolated_stat(data: np.array, interp_confidences: np.array, c_index: int, s_key: str):
    
    with np.errstate(divide='ignore',invalid='ignore'):

        if s_key == "precision":

            temp_res = data[:,:,c_index, 0] / (data[:,:,c_index, 0] + data[:,:,c_index, 1])

            final_res = []

            # undefined precisions are defined to be one (in case of high precision + high votes, number of detections might be 0
            # so number of true and false positives is 0)

            temp_res[np.isnan(temp_res)] = 1

            for res_row in range(temp_res.shape[0]):
                
                local_pr = temp_res[res_row, :]
                local_pr = np.concatenate([local_pr, np.ones(1)])
                interp_pr = np.interp(np.linspace(0, 1, 11), interp_confidences[:, c_index], local_pr)
                final_res.append(interp_pr)

            final_res = np.stack(final_res)

        if s_key == "recall":

            temp_res = data[:,:,c_index, 0] / (data[:,:,c_index, 0] + data[:,:,c_index, 2])

            final_res = []

            # undefined recalls are defined to be zero (in case of high precision + high votes, number of detections might be 0
            # so number of true and false positives is 0)

            temp_res[np.isnan(temp_res)] = 0

            for res_row in range(temp_res.shape[0]):
                
                local_rc = temp_res[res_row, :]
                local_rc = np.concatenate([local_rc, np.zeros(1)])
                interp_rc = np.interp(np.linspace(0, 1, 11), interp_confidences[:, c_index], local_rc)
                final_res.append(interp_rc)

            final_res = np.stack(final_res)

        if s_key == "fdr":

            temp_res = data[:,:,c_index, 1] / (data[:,:,c_index, 0] + data[:,:,c_index, 1])
            
            final_res = []

            # undefined false discovery rates are defined to be zero (in case of high precision + high votes, number of detections might be 0
            # so number of true and false positives is 0)

            temp_res[np.isnan(temp_res)] = 0

            for res_row in range(temp_res.shape[0]):
                
                local_fdr = temp_res[res_row, :]
                local_fdr = np.concatenate([local_fdr, np.zeros(1)])
                interp_fdr = np.interp(np.linspace(0, 1, 11), interp_confidences[:, c_index], local_fdr)
                final_res.append(interp_fdr)

            final_res = np.stack(final_res)

        if s_key == "fp_img":

            # FP/img is already averaged, just interpolate over confidence
            temp_res = data[:, :, c_index, 3]

            final_res = []

            for res_row in range(temp_res.shape[0]):

                local_fp = temp_res[res_row, :]
                local_fp = np.concatenate([local_fp, local_fp[-1:]])
                interp_fp = np.interp(
                    np.linspace(0, 1, 11),
                    interp_confidences[:, c_index],
                    local_fp
                )
                final_res.append(interp_fp)

            final_res = np.stack(final_res)
    
    return final_res

def make_surface(ensemble_heatmaps: List[torch.Tensor], true_heatmaps: List[torch.Tensor], classes):

    # first dimension: votes, second dimension: confidence, third dimension: class (dic, frag), fourth dimension: statistics (TP, FP, FN)

    n_members = ensemble_heatmaps[0].size()[0]
    surface = np.zeros((n_members,n_members,3,4))

    class_maximums = {k: 0 for k in classes.keys()} 

    for heatmap in ensemble_heatmaps:

        for class_index, class_key in enumerate(class_maximums.keys()):

            local_max = torch.max(heatmap[:,class_index,:,:])

            if local_max > class_maximums[class_key]:

                class_maximums[class_key] = local_max

    print("class maximums: {}".format(class_maximums))
    confidences = []

    for class_index, class_key in enumerate(class_maximums.keys()):

        confidences.append(np.reshape(np.arange(0.01, class_maximums[class_key],
                                               (class_maximums[class_key]-0.01) / n_members)
                                               ,(n_members, 1)))

    votes = [i+1 for i in range(n_members)]
    c_threshs = np.concatenate(confidences, axis=1)

    for index_c, c_thresh in enumerate(c_threshs):

        print("confidence: {}".format(c_thresh))

        for index_v, vote in enumerate(votes):

            print("vote: {}".format(vote))

            class_stats, meta_counts = score_ensemble(ensemble_hmaps=ensemble_heatmaps,
                                                      true_hmaps=true_heatmaps,
                                                      voting_thresholds=(vote,vote,vote),
                                                      confidence_thresholds=c_thresh,
                                                      classes=classes)

            for index_k, k in enumerate(class_stats.keys()):
                
                for index_s, s in enumerate(class_stats[k].keys()):
                    
                    surface[index_v, index_c, index_k, index_s] = class_stats[k][s]

    return surface, c_threshs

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
val_dataloader = datamodule.test_dataloader()

n_members, n_repeats = 10, 50
repeats_data = {"dic": [], "frag": []}
data_save_path = "//home/antonin-deschemps/Documents/code/review_papier/outputs/normal_thresholding/2000_2000/normal"

for i in range(n_repeats):

    model_names = ["epoch_{}.pth".format(index) for index in range(67,100)]
    model_names = [(os.path.join(args.save_ckpt_path, args.exp_name, model_name), "resnet18") for model_name in model_names]
    sampled = sample(model_names, n_members)
    print("sampled: {}".format(sampled))
    ensemble = Ensemble(models=sampled, n_classes=2)

    ensemble_hmaps, true_hmaps = [], []

    for index, (image, heatmap, unnorm_image, idx) in tqdm(enumerate(val_dataloader), total=len(val_dataloader)):

        with torch.no_grad():

            ensemble_heatmap = ensemble.inference(image.cuda())
        
        ensemble_hmaps.append(ensemble_heatmap.cpu())
        true_hmaps.append(heatmap.cpu())

    surface, c_threshs = make_surface(ensemble_heatmaps=ensemble_hmaps, true_heatmaps=true_hmaps, classes = {"dic":0, "frag": 1})
    interp_c_threshs = np.concatenate((c_threshs, np.ones((1, c_threshs.shape[1]))))

    for c_index, c_key in enumerate(repeats_data.keys()):
        
        local_repeat = []

        for s_key in ("precision", "recall", "fdr", "fp_img"):

            local_surface = compute_interpolated_stat(data=surface,
                                                      interp_confidences=interp_c_threshs,
                                                      c_index=c_index, s_key=s_key)
            local_repeat.append(local_surface.transpose())

        repeats_data[c_key].append(np.array(local_repeat))

for c_index, c_key in enumerate(repeats_data.keys()):

    repeats_data[c_key] = np.array(repeats_data[c_key])
    repeats_data[c_key] = einops.rearrange(repeats_data[c_key], "repeats stats confidences votes -> confidences votes repeats stats")

pickle.dump(repeats_data, open(os.path.join(data_save_path, "repeats_data_with_fpr.pickle"), "wb"))
