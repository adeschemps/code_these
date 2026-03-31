from typing import List, Tuple, Dict
from skimage.measure import label 
import matplotlib.pyplot as plt 
from tqdm import tqdm
import numpy as np 
import torch
import os 

from matplotlib import cm

"""
This file defines functions for scoring models based on hotspot intersection. 
"""

def get_votes(ensemble_hmap: torch.Tensor,
              voting_thresholds: Tuple[int],
              confidence_thresholds: Tuple[float],
              classes: Dict):
    
    """
    retrieve agregated detection for an ensemble of model
    """
    
    ensemble_preds = {k: None for k in classes.keys()}

    for class_index, class_key in enumerate(classes.keys()):

        size = ensemble_hmap.size()
        votes = np.zeros((size[-2], size[-1])).astype(int)

        for e_member in range(ensemble_hmap.size()[0]):

            detections = (ensemble_hmap[e_member, class_index,:,:] > confidence_thresholds[class_index])
            votes += detections.cpu().squeeze().numpy().astype(int)
        
        ensemble_pred = (votes >= voting_thresholds[class_index])
        ensemble_preds[class_key] = ensemble_pred.astype(int)

    return ensemble_preds

def get_ground_truth(true_hmap: List[torch.Tensor],
                     classes: Dict,
                     confidence_threshold: float=1e-6):

    ground_truths = {k: None for k in classes.keys()}

    for class_index, class_key in enumerate(classes.keys()):

        ground_truth = (true_hmap[:, class_index,:,:] > confidence_threshold)
        ground_truths[class_key] = ground_truth.cpu().squeeze().numpy().astype(int)
    
    return ground_truths

def score_ensemble(ensemble_hmaps: List[torch.Tensor],
                   true_hmaps: List[torch.Tensor],
                   voting_thresholds: Tuple[float],
                   confidence_thresholds: Tuple[float],
                   classes: Dict) -> Dict: 
    
    """
    intersection-based scoring for a an ensemble of detection models. 
    params:
        -(List[torch.Tensor]) pred_hmaps: list of tensors, of size [n_members, n_class, height, width]
        containing ensemble members
        -(List[torch.Tensor]) true_hmaps: list of tensors of size [1, n_class, height, width] containing 
        ground truth objects 
        -(Tuple[float]) confidence_thresholds: tuple of size n_class containing the voting thresholds for deciding between 
        background and prediction 
        -(Dict) classes: tuple of string containing the classes to process
    returns: 
        -(Dict[Dict]) class_stats: number of true positives, false positives and false negatives in every image
        -(Dict[Dict]) meta_counts: number of aberrations in every image. 
    """
    class_stats = {k: {"TP": 0, "FP": 0, "FN": 0, "FP_img": 0.0} for k in classes.keys()}
    n_images = len(true_hmaps)
    meta_counts = {k: {"true": [], "predicted": []} for k in classes.keys()}

    for index, (ensemble_hmap, true_hmap) in tqdm(enumerate(zip(ensemble_hmaps, true_hmaps)), total=len(true_hmaps)):

        ensemble_detections = get_votes(ensemble_hmap=ensemble_hmap,
                                        voting_thresholds=voting_thresholds,
                                        confidence_thresholds=confidence_thresholds,
                                        classes=classes)
        ground_truth = get_ground_truth(true_hmap=true_hmap, classes=classes)

        for class_key in classes.keys():

            intersection = ensemble_detections[class_key]*ground_truth[class_key]

            # true positives: number of matches between ensemble detections and ground truths
            # false positives: number of detections - number of true positives 
            # false negatives: number of objects - number of true positives 

            cc_intersection = label(intersection, background=0)
            cc_detections = label(ensemble_detections[class_key])
            cc_true_objects = label(ground_truth[class_key])

            true_positives = max(len(np.unique(cc_intersection)) - 1, 0)
            false_positives = max(len(np.unique(cc_detections)) - 1 - true_positives, 0)
            false_negatives = max(len(np.unique(cc_true_objects)) - 1 - true_positives, 0)

            # logging object-level statistics 

            class_stats[class_key]["TP"] += true_positives
            class_stats[class_key]["FP"] += false_positives
            class_stats[class_key]["FN"] += false_negatives

            # logging metaphase-level statistics 

            meta_counts[class_key]["true"].append(len(np.unique(cc_true_objects)) - 1)
            meta_counts[class_key]["predicted"].append(len(np.unique(cc_detections)) - 1)

    for k in class_stats.keys():
        class_stats[k]["FP_img"] = class_stats[k]["FP"] / n_images
    
    return class_stats, meta_counts


def score_ensemble_inter(ensemble_hmaps: List[torch.Tensor],
                         true_hmaps: List[torch.Tensor],
                         voting_thresholds: Tuple[float],
                         confidence_thresholds: Tuple[float],
                         classes: Dict) -> Dict: 
    
    """
    intersection-based scoring for a an ensemble of detection models. 
    params:
        -(List[torch.Tensor]) pred_hmaps: list of tensors, of size [n_members, n_class, height, width]
        containing ensemble members
        -(List[torch.Tensor]) true_hmaps: list of tensors of size [1, n_class, height, width] containing 
        ground truth objects 
        -(Tuple[float]) confidence_thresholds: tuple of size n_class containing the voting thresholds for deciding between 
        background and prediction 
        -(Dict) classes: tuple of string containing the classes to process
    returns: 
        -(Dict[Dict]) class_stats: number of true positives, false positives and false negatives in every image
        -(Dict[Dict]) meta_counts: number of aberrations in every image. 
    """
    class_stats = {k: {"TP": 0, "FP": 0, "FN": 0, "FP_img": 0.0} for k in classes.keys()}
    n_images = len(true_hmaps)
    meta_counts = {k: {"true": [], "predicted": []} for k in classes.keys()}


    for index, (ensemble_hmap, true_hmap) in tqdm(enumerate(zip(ensemble_hmaps, true_hmaps)), total=len(true_hmaps)):

        ensemble_detections = get_votes(ensemble_hmap=ensemble_hmap,
                                        voting_thresholds=voting_thresholds,
                                        confidence_thresholds=confidence_thresholds,
                                        classes=classes)
        ground_truth = get_ground_truth(true_hmap=true_hmap, classes=classes)

        dic_detections, frag_detections = ensemble_detections["dic"], ensemble_detections["frag"]
        cc_dic_detections, cc_frag_detections = label(dic_detections), label(frag_detections)

        # we reject dicentric detections when there are no co-occuring fragment dicentric
            
        if len(np.unique(cc_dic_detections)) - 1 >= 1 and len(np.unique(cc_frag_detections)) - 1 == 0:

            for class_key in classes.keys():

                true_positives, false_positives = 0, 0
                cc_true_objects = label(ground_truth[class_key])
                false_negatives = len(np.unique(cc_true_objects)) - 1

                # logging object-level statistics 

                class_stats[class_key]["TP"] += true_positives
                class_stats[class_key]["FP"] += false_positives
                class_stats[class_key]["FN"] += false_negatives

                # logging metaphase-level statistics 

                meta_counts[class_key]["true"].append(len(np.unique(cc_true_objects)) - 1)
                meta_counts[class_key]["predicted"].append(0)
        
        else:

            for class_key in classes.keys():

                intersection = ensemble_detections[class_key]*ground_truth[class_key]

                # true positives: number of matches between ensemble detections and ground truths
                # false positives: number of detections - number of true positives 
                # false negatives: number of objects - number of true positives 

                cc_intersection = label(intersection, background=0)
                cc_detections = label(ensemble_detections[class_key])
                cc_true_objects = label(ground_truth[class_key])

                true_positives = max(len(np.unique(cc_intersection)) - 1, 0)
                false_positives = max(len(np.unique(cc_detections)) - 1 - true_positives, 0)
                false_negatives = max(len(np.unique(cc_true_objects)) - 1 - true_positives, 0)

                # logging object-level statistics 

                class_stats[class_key]["TP"] += true_positives
                class_stats[class_key]["FP"] += false_positives
                class_stats[class_key]["FN"] += false_negatives

                # logging metaphase-level statistics 

                meta_counts[class_key]["true"].append(len(np.unique(cc_true_objects)) - 1)
                meta_counts[class_key]["predicted"].append(len(np.unique(cc_detections)) - 1)

    for k in class_stats.keys():
        class_stats[k]["FP_img"] = class_stats[k]["FP"] / n_images
    
    return class_stats, meta_counts

def make_surface(ensemble_heatmaps: List[torch.Tensor], true_heatmaps: List[torch.Tensor]):

    # first dimension: votes, second dimension: confidence, third dimension: class, fourth dimension: statistics

    n_members = ensemble_heatmaps[0].size()[0]
    surface = np.zeros((n_members,n_members,3,4))

    max_frag, max_dic, max_ring = 0, 0, 0 

    for heatmap in ensemble_heatmaps:

        local_max_frag, local_max_dic, local_max_ring = torch.max(heatmap[:,0,:,:]), torch.max(heatmap[:,1,:,:]), torch.max(heatmap[:,2,:,:])

        if local_max_frag > max_frag:

            max_frag = local_max_frag

        if local_max_dic > max_dic:

            max_dic = local_max_dic

        if local_max_ring > max_ring:

            max_ring = local_max_ring

    print('max_frag: {0}, max_dic: {1}, max_ring: {2}'.format(max_frag, max_dic, max_ring))
    frag_thresholds = np.reshape(np.arange(0.01, max_frag, (max_frag-0.01) / n_members), (n_members, 1))
    dic_thresholds = np.reshape(np.arange(0.01, max_dic, (max_dic-0.01) / n_members), (n_members, 1))
    ring_thresholds = np.reshape(np.arange(0.01, max_ring, (max_ring-0.01) / n_members), (n_members, 1))

    votes = [i+1 for i in range(n_members)]
    c_threshs = np.concatenate([frag_thresholds, dic_thresholds, ring_thresholds], axis=1)

    for index_c, c_thresh in enumerate(c_threshs):

        print("confidence: {}".format(c_thresh))

        frag_t, dic_t, ring_t = c_thresh

        for index_v, vote in enumerate(votes):

            print("vote: {}".format(vote))

            class_stats, meta_counts = score_ensemble_inter(ensemble_hmaps=ensemble_heatmaps,
                                                      true_hmaps=true_heatmaps,
                                                      voting_thresholds=(vote,vote,vote),
                                                      confidence_thresholds=(frag_t,dic_t,ring_t),
                                                      classes={"frag": 0, "dic": 1, "ring": 2})
            """
            for index_k, k in enumerate(class_stats.keys()):
                
                for index_s, s in enumerate(class_stats[k].keys()):
                    
                    surface[index_v, index_c, index_k, index_s] = class_stats[k][s]
            """
            for index_k, k in enumerate(class_stats.keys()):
                surface[index_v, index_c, index_k, 0] = class_stats[k]["TP"]
                surface[index_v, index_c, index_k, 1] = class_stats[k]["FP"]
                surface[index_v, index_c, index_k, 2] = class_stats[k]["FN"]
                surface[index_v, index_c, index_k, 3] = class_stats[k]["FP_img"]

    return surface, c_threshs

def make_plots(curves: np.array,
               confidences: np.array,
               save_path: str = "",
               classes: List = ["frag", "dic", "ring"],
               conf_surfaces: Dict = {None, None}):
        
    for index, c in enumerate(classes): 

        confidence = confidences[:,index]

        not_zero = (curves[:, index, 0] != 0.0)

        if not_zero.shape[0] != 0:

            precision_curve = curves[not_zero, index, 0] / (curves[not_zero, index, 0] + curves[not_zero, index, 1])
            recall_curve = curves[not_zero, index, 0] / (curves[not_zero, index, 0] + curves[not_zero, index, 2])
            fdr_curve = curves[not_zero, index, 1] / (curves[not_zero, index, 1] + curves[not_zero, index, 0])

            padding_length = confidences.shape[0] - np.sum(not_zero)

            if padding_length != 0:

                precision_curve = np.concatenate([precision_curve, np.zeros(padding_length)])
                recall_curve = np.concatenate([recall_curve, np.zeros(padding_length)])
                fdr_curve = np.concatenate([fdr_curve, np.zeros(padding_length)])

        else:
            precision_curve = np.zeros(confidences.shape[0])
            recall_curve = np.zeros(confidences.shape[0])
            fdr_curve = np.zeros(confidences.shape[0])

        if conf_surfaces is not None:

            for a_class in conf_surfaces.keys():

                for stat_index, stat_type in enumerate(("precision", "recall")):

                    conf_surface = conf_surfaces[a_class]
                    colors = cm.rainbow(np.linspace(0, 1, conf_surface.shape[1]))

                    fig, ax = plt.subplots(figsize=(12,10))

                    for class_index, color in zip(range(conf_surface.shape[1]), colors):

                        plt.plot(confidence, conf_surface[:, class_index, stat_index],
                                 label = "{0} {1} {2}".format(stat_type, a_class, class_index),
                                 color=color)
                    plt.ylim([0,1])
                    plt.xlim([0,1])
                    plt.grid()
                    plt.legend(loc="upper left")

                    filename = "per_class_{0}_{1}.png".format(stat_type, a_class)
                    image_path = os.path.join(save_path, filename)
                    plt.savefig(image_path, bbox_inches='tight')
                    
                    plt.close()

        fig, ax = plt.subplots(figsize=(12,10))
        
        plt.plot(confidence, precision_curve, label = "precision", color="red")
        plt.plot(confidence, recall_curve, label="recall", color="blue")
        plt.plot(confidence, fdr_curve, label = "false discovery rate", color="green")
        plt.ylim([0,1])
        plt.xlim([0,1])
        plt.grid()
        plt.legend(loc="upper left")
        plt.savefig(os.path.join(save_path, "statistics_{}.png".format(c)), bbox_inches="tight")    
        plt.close()