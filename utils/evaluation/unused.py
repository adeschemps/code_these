from sklearn.metrics import classification_report
from typing import List, Tuple, Dict
from skimage.measure import label 
import numpy as np 
import torch
import ipdb

def make_surface(ensemble_heatmaps: List[torch.Tensor], true_heatmaps: List[torch.Tensor], classes):

    # first dimension: votes, second dimension: confidence, third dimension: class (dic, frag), fourth dimension: statistics (TP, FP, FN)

    n_members = ensemble_heatmaps[0].size()[0]
    surface = np.zeros((n_members,n_members,3,3))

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

def get_ground_truth(true_hmap: List[torch.Tensor],
                     classes: Dict,
                     confidence_threshold: float=1e-6):

    ground_truths = {k: None for k in classes.keys()}

    for class_index, class_key in enumerate(classes.keys()):

        ground_truth = (true_hmap[:, class_index,:,:] > confidence_threshold)
        ground_truths[class_key] = ground_truth.cpu().squeeze().numpy().astype(int)
    
    return ground_truths

def get_vote(pred_hmap: torch.Tensor,
             confidence_thresholds: Tuple[float],
             classes: Dict):

    """
    retrieve detection for a single model
    """

    single_pred = {k: None for k in classes.keys()}
    
    for class_index, class_key in enumerate(classes.keys()):

        detections = (pred_hmap[:, class_index,:,:] > confidence_thresholds[class_index])
        single_pred[class_key] = detections.numpy().astype(int)

    return single_pred

def score_single(pred_hmaps: List[torch.Tensor],
                 true_hmaps: List[torch.Tensor],
                 confidence_thresholds: Tuple[float],
                 classes: Dict) -> Dict:
                 
    """
    intersection-based scoring for a single detection model. 
    params:
        -(List[torch.Tensor]) pred_hmaps: list of tensors, of size [1, n_class, height, width]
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
    
    class_stats = {k: {"TP": 0, "FP": 0, "FN": 0} for k in classes.keys()}
    meta_counts = {k: {"true": [], "predicted": []} for k in classes.keys()}

    for class_key in classes.keys():

        for index, (pred_hmap, true_hmap) in enumerate(zip(pred_hmaps, true_hmaps)):

            model_detections = get_vote(pred_hmap=pred_hmap,
                                        confidence_thresholds=confidence_thresholds,
                                        classes=classes)
            ground_truth = get_ground_truth(true_hmap=true_hmap, classes=classes)
            
            intersection = model_detections[class_key]*ground_truth[class_key]

            # true positives: number of matches between ensemble detections and ground truths
            # false positives: number of detections - number of true positives 
            # false negatives: number of objects - number of true positives 

            cc_intersection = label(intersection, background=0)
            cc_detections = label(model_detections[class_key])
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

    return class_stats, meta_counts

def make_eval_old(pred_heatmaps: List[torch.Tensor],
              true_heatmaps: List[torch.Tensor],
              confidence_steps: int = 10,
              verbose: bool = False, 
              classes: Dict = {"frag": 0, "dic": 1, "ring": 2},
              confmatrix_surface: bool = True):

    # first dimension: confidence, second dimension dimension: class(es), third dimension: statistics

    n_class = pred_heatmaps[0].size()[1]
    curves = np.zeros((confidence_steps,n_class,3))
    confidences = np.linspace(start=0.01, stop=1, num=confidence_steps)

    stack = torch.cat(pred_heatmaps)
    maximums = [torch.max(stack[:,i]).cpu().numpy() for i in range(n_class)]
    thresholds = [np.arange(0.01, maximum, (maximum - 0.01) / 10) for maximum in maximums]
    confidences = np.stack(thresholds, axis=1)

    meta_counts = []
    
    for index_c, conf in enumerate(confidences):

        if verbose: 

            print("confidences: {}".format(conf))

        class_stats, meta_count = score_single(pred_hmaps=pred_heatmaps,
                                               true_hmaps=true_heatmaps,
                                               confidence_thresholds=conf,
                                               classes=classes)
        meta_counts.append((conf, meta_count))

        for index_k, k in enumerate(class_stats.keys()):
            
            for index_s, s in enumerate(class_stats[k].keys()):
                
                curves[index_c, index_k, index_s] = class_stats[k][s]
        
    res = curves, confidences

    if confmatrix_surface:

        conf_surfaces = {k: None for k in classes}

        for a_class in classes:

            confidence, meta_count = meta_counts[0]
            true_pred = meta_count[a_class]
            max_value = np.max(np.array(true_pred["true"]))
            conf_surface = np.zeros((confidences.shape[0], max_value, 2))

            for conf_index, conf_dict in enumerate(meta_counts):

                # for every confidence level, we compute precision / recall for every "class" (aberration count)

                confidence, meta_count = conf_dict
                class_report = classification_report(np.array(meta_count[a_class]["true"]),
                                                     np.array(meta_count[a_class]["predicted"]),
                                                     output_dict=True,
                                                     zero_division=0)

                for label_index in range(max_value):
                    ipdb.set_trace()
                    precision, recall = class_report[str(label_index)]["precision"], class_report[str(label_index )]["recall"]
                    conf_surface[conf_index, label_index, 0] = precision
                    conf_surface[conf_index, label_index, 1] = recall

            conf_surfaces[a_class] = conf_surface
        
        res = *res, conf_surfaces

    return res

def make_eval(pred_heatmaps: List[torch.Tensor],
              true_heatmaps: List[torch.Tensor],
              confidence_steps: int = 10,
              verbose: bool = False, 
              classes: Dict = {"frag": 0, "dic": 1, "ring": 2}):

    # first dimension: confidence, second dimension dimension: class(es), third dimension: statistics

    n_class = pred_heatmaps[0].size()[1]
    curves = np.zeros((confidence_steps,n_class,3))
    confidences = np.linspace(start=0.01, stop=1, num=confidence_steps)

    stack = torch.cat(pred_heatmaps)
    maximums = [torch.max(stack[:,i]).cpu().numpy() for i in range(n_class)]
    thresholds = [np.arange(0.01, maximum, (maximum - 0.01) / 10) for maximum in maximums]
    confidences = np.stack(thresholds, axis=1)

    meta_counts = []
    
    for index_c, conf in enumerate(confidences):

        if verbose: 

            print("confidences: {}".format(conf))

        class_stats, meta_count = score_single(pred_hmaps=pred_heatmaps,
                                               true_hmaps=true_heatmaps,
                                               confidence_thresholds=conf,
                                               classes=classes)
        meta_counts.append((conf, meta_count))

        for index_k, k in enumerate(class_stats.keys()):
            
            for index_s, s in enumerate(class_stats[k].keys()):
                
                curves[index_c, index_k, index_s] = class_stats[k][s]
        
    res = curves, confidences

    return res
