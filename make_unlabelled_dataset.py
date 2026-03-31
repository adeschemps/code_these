import pickle
from pathlib import Path
import cv2
import os
from tqdm import tqdm
from random import sample

datapath = Path("/home/antonin-deschemps/Documents/data/training_datasets/complete_heatmap_dataset")

labels = pickle.load((datapath / "full_dataset.pickle").open("rb"))

imagepath = "/home/antonin-deschemps/Downloads/Images_Sans_Aberr_10000"
despath = "/home/antonin-deschemps/Documents/data/images/no_aberr_images_10000"

with tqdm(os.listdir(imagepath), total=len(os.listdir(imagepath))) as pbar:
    for file in pbar:
        #valid = False
        img = cv2.imread(os.path.join(imagepath,file), cv2.IMREAD_GRAYSCALE)
        """
        import ipdb
        ipdb.set_trace()
        if img.shape == (1533, 1847):
            cropped = img[45:1431, 135:1709]
            valid = True
        if img.shape == (1070, 1032):
            cropped = img[45:970, 135:1184]
            valid = True
        if valid:
            resized = cv2.resize(cropped, (1008, 888), interpolation=cv2.INTER_AREA)
        """
        if img.shape != (888, 1008):
            img = cv2.resize(img, (1008, 888), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"{despath}/{file[:-4]}.png", img)
        labels.append({"filename": f"{despath}/{file[:-4]}.png",
                       "center_coordinates": {"red": None, "blue": None, "yellow": None},
                       "image_size": (1008, 888)})

no_aberr, with_aberr = [], []

for label in labels:
    center_coords = label["center_coordinates"]
    if center_coords["red"] is None and center_coords["blue"] is None and center_coords["yellow"] is None:
        no_aberr.append(label)
    else:
        with_aberr.append(label)

sampled_with_aberr = sample(with_aberr, 2000)
sampled_without_aberr = sample(no_aberr, 2000)

pickle.dump(sampled_with_aberr + sampled_without_aberr, open(datapath / "balanced_2000_2000.pickle" ,"wb"))
