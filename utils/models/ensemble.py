from typing import List, Tuple
import torch 
from .unet_model import DownsamplingUnet

class Ensemble:

    def __init__(self, models: List[Tuple], n_classes: int):
        
        models_objects = []

        for (model, encoder) in models: 

            model_class = DownsamplingUnet(
                                           encoder_name=encoder,
                                           encoder_depth=4,
                                           decoder_channels=[256, 128],
                                           encoder_weights=None,
                                           in_channels=1,
                                           classes=n_classes,
                                          )
            model_class.load_state_dict(torch.load(model, map_location=torch.device("cpu")))
            models_objects.append(model_class.eval())
        
        if torch.cuda.is_available():

            model_list = [model.cuda() for model in models_objects]
        
        else:

            model_list = models_objects

        self.model_list = model_list 
    
    def inference(self, norm_image):

        pred_grid = []

        if torch.cuda.is_available():

            norm_image = norm_image.float().cuda()

        for model in self.model_list:

            with torch.no_grad():

                prediction = model.forward(norm_image)
                prediction = torch.sigmoid(prediction)

            pred_grid.append(prediction.cpu())

        return torch.cat(pred_grid, dim=0)





            


