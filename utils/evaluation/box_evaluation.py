import torch 
from torch.utils.data import DataLoader
from typing import Tuple 
import einops 
from torchvision.utils import draw_bounding_boxes 
import numpy as np 
from skimage.measure import label 

def to_coordinates(where_x: torch.Tensor, 
                   where_y: torch.Tensor,
                   bboxes_hmap: torch.Tensor,
                   offsets_hmap: torch.Tensor,
                   downsampling_factor: float,
                   use_offsets: bool = True) -> torch.Tensor:
    
    boxes = []
    offsets = offsets_hmap[:, where_y.long(), where_x.long()]

    # multiplying output space location by inverse downsampling factor and correcting with offset 

    true_x, true_y = where_x*(1/downsampling_factor), where_y*(1/downsampling_factor) 

    if use_offsets:

        true_x, true_y = true_x + offsets[0,:], true_y + offsets[1,:]

    for (x_d, y_d, x_t, y_t) in zip(where_x, where_y, true_x, true_y):
        
        y_size, x_size = bboxes_hmap[:, y_d.int(), x_d.int()]
        xmin, xmax = int(x_t - x_size/2), int(x_t + x_size/2)
        ymin, ymax = int(y_t - y_size/2), int(y_t + y_size/2)
        boxes.append([xmin, ymin, xmax, ymax])

    return boxes

def predictions(val_dataloader: DataLoader,
                unet_model: torch.nn.Module,
                hmap_criterion: torch.nn.Module,
                reg_criterion: torch.nn.Module,
                lambda_hmap: float,
                lambda_bbox: float,
                lambda_offset: float,
                lambda_reg: float = 0,
                sv_criterion: torch.nn.Module=None
                ) -> Tuple:

    data_len, batch_size = val_dataloader.__len__(), val_dataloader.batch_size
    global_loss, heatmap_loss, bbox_loss, offset_loss, regularization_loss = 0, 0, 0, 0, 0
    predictions, inputs, ground_truths = [], [], []

    unet_model.eval()

    for image, heatmaps, unnorm_images, bbox_hmap, offset_hmap, _ in val_dataloader:

        if torch.cuda.is_available():
            image, heatmaps = image.float().cuda(), heatmaps.float().cuda()
            bbox_hmap, offset_hmap = bbox_hmap.float().cuda(), offset_hmap.float().cuda()

        with torch.no_grad():

            hmap_pred, bbox_pred, offset_pred = unet_model.forward(image)
            hmap_pred = torch.sigmoid(hmap_pred)
            hmap_pred, bbox_pred, offset_pred = hmap_pred.detach(), bbox_pred.detach(), offset_pred.detach()
            
            # heatmap loss is computed in a dense fashion 

            hmap_l = hmap_criterion(heatmaps, hmap_pred)

            # bounding box and offset loss are only computed where there are real objects

            where_b, where_y, where_x = torch.where(torch.sum(bbox_hmap, dim=1) > 0)
            bbox_l = reg_criterion(bbox_pred[where_b, :, where_y, where_x], bbox_hmap[where_b, :, where_y, where_x])
            offset_l = reg_criterion(offset_pred[where_b, :, where_y, where_x], offset_hmap[where_b, :, where_y, where_x])
            
            batch_loss = lambda_hmap*hmap_l + lambda_bbox*bbox_l + lambda_offset*offset_l

            if lambda_reg != 0:

                reg = sv_criterion(hmap_pred)
                reg_loss = lambda_reg*reg
                batch_loss = batch_loss + reg_loss 
                regularization_loss += reg_loss.item()

            # tallying losses

            global_loss += batch_loss.item()
            heatmap_loss += hmap_l.item()
            bbox_loss += bbox_l.item()
            offset_loss += offset_l.item()

        for index in range(hmap_pred.size()[0]):

            gt_dict = {"heatmap": heatmaps[index].cpu(),
                       "bboxes": bbox_hmap[index].cpu(),
                       "offsets": offset_hmap[index].cpu()}
            
            pred_dict = {"heatmap": hmap_pred[index].cpu(),
                         "bboxes": bbox_pred[index].cpu(),
                         "offsets": offset_pred[index].cpu()}
            
            inputs.append(unnorm_images[index].unsqueeze(0).cpu())
            ground_truths.append(gt_dict)
            predictions.append(pred_dict)

    # making loss dict 

    loss_dict = {"global_loss": global_loss / (data_len*batch_size),
                 "regularization_loss": regularization_loss/ (data_len*batch_size),
                 "heatmap_loss": heatmap_loss/ (data_len*batch_size),
                 "bbox_loss": bbox_loss/ (data_len*batch_size),
                 "offset_loss": offset_loss/ (data_len*batch_size)}

    unet_model.train()

    return loss_dict, predictions, inputs, ground_truths

def plot_boxes(s_preds, s_inputs, s_gts, upsample, downsampling_factor, classes=("dic", "frag", "ring")):

    true_plots, pred_plots = [], []

    for s_pred, s_input, s_gt in zip(s_preds, s_inputs, s_gts):
    
        true_hmap, true_bboxes, true_offsets = s_gt["heatmap"], s_gt["bboxes"], s_gt["offsets"]

        # plotting true heatmaps for visualization
        
        up_true = upsample(einops.rearrange(true_hmap, "c h w -> () c h w"))
        true_plot = up_true*0.5 + s_input*0.5
        
        where_y, where_x = torch.where(torch.sum(true_bboxes, dim=0) > 0)

        for class_index, class_name in enumerate(classes):

            class_aberrs = (true_hmap[class_index] > 1e-3).squeeze().numpy()

        true_coords = to_coordinates(where_x=where_x,
                                        where_y=where_y,
                                        bboxes_hmap=true_bboxes,
                                        offsets_hmap=true_offsets,
                                        downsampling_factor=downsampling_factor)
        s_input = einops.rearrange(s_input, "() c h w -> c h w")
        draw = draw_bounding_boxes((true_plot*255).type(torch.uint8), torch.Tensor(true_coords), colors="red")
        draw = (draw - torch.min(draw)) / (torch.max(draw) - torch.min(draw))
        true_plots.append(draw)

        # computing bounding boxes coordinates for predicted heatmaps

        pred_hmap, pred_bboxes, pred_offsets = s_pred["heatmap"], s_pred["bboxes"], s_pred["offsets"]

        # plotting predicted heatmaps for visualization 

        up_pred = upsample(einops.rearrange(pred_hmap, "c h w -> () c h w"))
        pred_plot = up_pred*0.5 + s_input*0.5

        thresh_pred = torch.sum(pred_hmap.squeeze(), dim=0) > 0.2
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
            draw = draw_bounding_boxes((s_input*255).type(torch.uint8), torch.Tensor(pred_coords), colors="red")
            draw = (draw - torch.min(draw)) / (torch.max(draw) - torch.min(draw))
            pred_images.append(draw)

        else:

            s_input = einops.repeat(s_input, "c h w -> (repeat c) h w", repeat=3)
            pred_images.append(s_input)

    grid = make_grid(true_images + pred_images, nrow=nrow, normalize=False)
    heatmap_grid = make_grid(torch.cat(true_heatmaps + pred_heatmaps), nrow=nrow, normalize=False)
