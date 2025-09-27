
from typing import List, Dict, Tuple
from tqdm import tqdm
import os 

import pandas as pd 
import numpy as np
import cv2 as cv

import pickle 
import ipdb

from PIL import Image
from einops import rearrange
from kornia.filters import gaussian_blur2d
from torchvision.transforms import ToTensor, Normalize
from torchvision.utils import save_image, draw_bounding_boxes
import torch


zoomed_in = ["15-01_T3L14~A.380", "0620T1L1~A.19", "0622T4L2~A.158", "0626T12L3~A.252",
             "0640T1L1~A.204", "0801T9L1~A.275", "0901T16L6~A.48", "1101T9L1~A.605", 
             "1107T4L3~A.1", "1414T18_L17~A.240", "074087T2L4~A.35", "074087T2L4~A.86", 
             "104536T4L31~A.2", "104536T4L31~A.31", "104536T5L27~A.44", "135149T4L5~A.129",  
             "135151T4L3-50H~A.4", "135155T3L4~A.96", "135155T3L4~A.169", "135160T4L2~B.49", 
             "135160T4L2~B.92", "145651T2L16~G.6", "145654T2L20Caf~C.86", "145656T1L9Caf~A.132" 
             "145656T1L9Caf~A.143", "155953T3L8~A.149", "176110_T3L9~A.230", "BA-PTB_IIKL3~A.9", 
             "BA-PTB_IVKL2b~A.172", "BA-PTB-S2S-L10~A.72", "BA-USA_IIQL2~A.149"
            ]

errors = ["094369T3L2~A.64", "104539L27~A.99", "104539L30~A.28", "135156T2L13~A.48", 
          "135160T4L2~B.180", "145656T1L9Caf~A.143", "155950T1L12~A.126", "155951T3L20~A.26",
          "BA-PTB_IIIKL3~B.76", "BA-PTB_IIIKL3~B.230", "BA-PTB_IIKL3~A.156", "BA-PTB_IVKL2b~A.245", 
          "BA-USA_IVEL2~A.8", "BA-USA_VQL1~A.27", "BA-USA_VQL1~A.49" 
        ]

to_remove = zoomed_in + errors

def crop_image(path: str) -> np.array:

    """
    crops the white border around an annotated image. 
    The returned image is converted to RGB instead of the default 
    BGR convention used by opencv. 
    """

    annotation = cv.imread(path, 1)
    annotation = cv.cvtColor(annotation, cv.COLOR_BGR2RGB)
    annotation_to_gray = cv.cvtColor(annotation, cv.COLOR_BGR2GRAY)
    
    # thresholding and retrieving contour
    ret,thresh = cv.threshold(annotation_to_gray,254, 255, cv.THRESH_BINARY)
    contours,hierarchy = cv.findContours(thresh, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    
    # retrieving bouding rectangle of 2nd largest contour (largest is complete image)
    contours_sorted = sorted(contours, key=lambda x: cv.contourArea(x))
    x, y, w, h = cv.boundingRect(contours_sorted[-2])
    
    return np.array(annotation)[y:y+h, x:x+w,:]


def retrieve_coordinates(path: str) -> np.array:

    """
    retrieve the center coordinates of the annotation points
    """

    image = crop_image(path)

    colors = {"red": np.array([255, 0, 0]),
              "blue": np.array([0, 0, 255]),
              "yellow": np.array([255, 255, 0])}

    center_coordinates = {"red": None, "blue": None, "yellow": None}

    for color in colors: 

        rshpd = np.reshape(image, (image.shape[0]*image.shape[1], 3))
        temp = np.all((rshpd == colors[color]), axis=1)
        binary_image = np.reshape(temp, (image.shape[0], image.shape[1])).astype(np.uint8)
        contours, hierarchy = cv.findContours(binary_image*255, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

        if len(contours) != 0:

            coordinates = np.zeros((len(contours), 2))

            for index, contour in enumerate(contours):

                x, y, w, h = cv.boundingRect(contour)
                # relative coordinates to deal with differently sized point annotations
                # center is taken as the center of the bounding rectangle (negligible
                # error because rectangle is very small)
                coords = np.array([(x + w/2) / image.shape[1], (y + h/2) / image.shape[0]])
                coordinates[index, :] = coords
            
            center_coordinates[color] = coordinates
    
    return center_coordinates


def make_list(image_folder: str,
              annotation_folder: str,
              to_remove: List[str]) -> List[Dict]:

    """
    makes a list of annotation to be serialized and opened in a dataloader
    to provide appropriate label information for every image. 
    """

    per_image_annos = []
    imgs_found = 0

    images = os.listdir(image_folder)

    for index, image in tqdm(enumerate(images), total=len(images)):

        split_img_name = image.split(".")
        image_tag = ".".join(split_img_name[:-1])

        if image_tag not in to_remove:

            annotation_name = ".".join(split_img_name[:-1]) + "_Annoted.png"
            record = {}
            center_coordinates = retrieve_coordinates(os.path.join(annotation_folder, annotation_name))

            record["filename"] = os.path.join(image_folder, image)
            record["center_coordinates"] = center_coordinates
            record["image_size"] = Image.open(os.path.join(image_folder, image)).size

            per_image_annos.append(record)
        
        else:
            imgs_found += 1
            print("{0} out of {1} images to remove found".format(imgs_found, len(to_remove)))

    return per_image_annos


def make_training_list(image_folder: str,
                       annotation_folder: str) -> Tuple[List[Dict], List[Dict]]:

    """preprocessing for 2nd annotated dataset"""

    records = []
    removed_boxes = 0 
    removed_boxes_list = []

    blend_factor = 0.6

    for index, excel_file in enumerate(os.listdir(annotation_folder)):
        
        print("os.path.join(annotation_folder, excel_file): {}".format(os.path.join(annotation_folder, excel_file)))
        excel = pd.read_excel(os.path.join(annotation_folder, excel_file), header=None)
            
        for row in tqdm(excel[0].unique(), total=excel[0].unique().shape[0]):
            
            record = {}
            center_coordinates = {}

            blue_list = []
            red_list = []
            yellow_list = []

            subset = excel[excel[0] == row]

            row = row.replace("'", "")
            image_name = row + ".png"
            
            # PIL convention for size: width (x), height (y)

            image_size = Image.open(os.path.join(image_folder, image_name)).size
            image_width, image_height = image_size
            bounding_boxes = []

            for subset_index, subset_row in subset.iterrows():

                xmin, ymin, width, height = subset_row[3], subset_row[4], subset_row[5], subset_row[6]
                aberr_type = subset_row[2].replace("'", "")

                if width != 0 and height != 0:

                    coordinate = [(xmin + width/2)/image_width, (ymin + height/2)/image_height]
                    bounding_boxes.append([xmin, ymin, xmin + width, ymin + height])

                    if aberr_type == "Dic":

                        red_list.append(coordinate)

                    if aberr_type == "Frag":

                        blue_list.append(coordinate)

                    if aberr_type == "Ring":

                        yellow_list.append(coordinate)

                else:

                    print("removed 1 box in {}".format(image_name))
                    removed_boxes += 1

                    r_box_dic = {"name": subset_row[0], "bio_date_time": subset_row[1], "aberr_type": subset_row[2],
                                 "x_coord": subset_row[3], "y_coord": subset_row[4], "width": subset_row[5],
                                 "height": subset_row[6]}

                    removed_boxes_list.append(r_box_dic)

            if len(blue_list) != 0:
                blue_array = np.array(blue_list)
                center_coordinates["blue"] = blue_array
            else:
                center_coordinates["blue"] = None

            if len(red_list) != 0:
                red_array = np.array(red_list)
                center_coordinates["red"] = red_array
            else:
                center_coordinates["red"] = None

            if len(yellow_list) != 0:
                yellow_array = np.array(yellow_list)
                center_coordinates["yellow"] = yellow_array
            else:
                center_coordinates["yellow"] = None

            if image_name in os.listdir(image_folder):

                record["center_coordinates"] = center_coordinates
                record["filename"] = os.path.join(image_folder, image_name)
                record["image_size"] = image_size

            records.append(record)

    print("{} boxes removed".format(removed_boxes))

    return records, removed_boxes_list

def make_bboxes_list(image_folder: str,
                     annotation_folder: str) -> Tuple[List[Dict], List[Dict]]:

    """preprocessing for 2nd annotated dataset"""

    records = []
    removed_boxes = 0 
    removed_boxes_list = []

    for _, excel_file in enumerate(os.listdir(annotation_folder)):
        
        print("os.path.join(annotation_folder, excel_file): {}".format(os.path.join(annotation_folder, excel_file)))
        excel = pd.read_excel(os.path.join(annotation_folder, excel_file), header=None)
            
        for row in tqdm(excel[0].unique(), total=excel[0].unique().shape[0]):
            
            record = {}
            coordinates = {}

            blue_list, red_list, yellow_list = [], [], []

            subset = excel[excel[0] == row]

            row = row.replace("'", "")
            image_name = row + ".png"
            
            # PIL convention for size: width (x), height (y)

            image_size = Image.open(os.path.join(image_folder, image_name)).size
            image_width, image_height = image_size

            for _, subset_row in subset.iterrows():

                xmin, ymin, width, height = subset_row[3], subset_row[4], subset_row[5], subset_row[6]
                aberr_type = subset_row[2].replace("'", "")

                if width != 0 and height != 0:

                    coordinate = [xmin / image_width,
                                  ymin / image_height,
                                  (xmin + width)/image_width,
                                  (ymin + height)/image_height]

                    if aberr_type == "Dic":

                        red_list.append(coordinate)

                    if aberr_type == "Frag":

                        blue_list.append(coordinate)

                    if aberr_type == "Ring":

                        yellow_list.append(coordinate)

                else:

                    print("removed 1 box in {}".format(image_name))
                    removed_boxes += 1

                    r_box_dic = {"name": subset_row[0], "bio_date_time": subset_row[1], "aberr_type": subset_row[2],
                                 "x_coord": subset_row[3], "y_coord": subset_row[4], "width": subset_row[5],
                                 "height": subset_row[6]}

                    removed_boxes_list.append(r_box_dic)

            if len(blue_list) != 0:
                blue_array = np.array(blue_list)
                coordinates["blue"] = blue_array
            else:
                coordinates["blue"] = None

            if len(red_list) != 0:
                red_array = np.array(red_list)
                coordinates["red"] = red_array
            else:
                coordinates["red"] = None

            if len(yellow_list) != 0:
                yellow_array = np.array(yellow_list)
                coordinates["yellow"] = yellow_array
            else:
                coordinates["yellow"] = None

            if image_name in os.listdir(image_folder):

                record["coordinates"] = coordinates
                record["filename"] = os.path.join(image_folder, image_name)
                record["image_size"] = image_size

            records.append(record)

    print("{} boxes removed".format(removed_boxes))

    return records, removed_boxes_list

def make_bboxes_IRBA(image_folder: str,
                     annotations_path: str) -> Tuple[List[Dict], List[Dict]]:

    """preprocessing for IRBA annotated dataset"""

    records = []
    removed_boxes = 0 
    removed_boxes_list = []
    char_remove = ["[", "]", "'"]

    excel = pd.read_excel(annotations_path, header=None)
        
    for row in tqdm(excel[0].unique(), total=excel[0].unique().shape[0]):
        
        record = {}
        coordinates = {}

        blue_list, red_list, yellow_list = [], [], []

        subset = excel[excel[0] == row]
        
        for char in char_remove:

            row = row.replace(char, "")

        image_name = row + ".png"
        
        # PIL convention for size: width (x), height (y)

        image_size = Image.open(os.path.join(image_folder, image_name)).size
        image_width, image_height = image_size

        for _, subset_row in subset.iterrows():

            xmin, ymin, width, height = subset_row[3], subset_row[4], subset_row[5], subset_row[6]

            for char in char_remove:
                subset_row[2] = subset_row[2].replace("'", "")
            aberr_type = subset_row[2]

            for char in char_remove:

                xmin = xmin.replace(char, "")

            for char in char_remove:

                ymin = ymin.replace(char, "")

            for char in char_remove:

                width = width.replace(char, "")

            for char in char_remove:

                height = height.replace(char, "")

            xmin, ymin, width, height = int(float(xmin)), int(float(ymin)), int(float(width)), int(float(height))
            
            if width != 0 and height != 0:

                coordinate = [xmin / image_width,
                                ymin / image_height,
                                (xmin + width)/image_width,
                                (ymin + height)/image_height]

                if aberr_type == "Dic":

                    red_list.append(coordinate)

                if aberr_type == "Frag":

                    blue_list.append(coordinate)

                if aberr_type == "Ring":

                    yellow_list.append(coordinate)

            else:

                print("removed 1 box in {}".format(image_name))
                removed_boxes += 1

                r_box_dic = {"name": subset_row[0], "bio_date_time": subset_row[1], "aberr_type": subset_row[2],
                                "x_coord": subset_row[3], "y_coord": subset_row[4], "width": subset_row[5],
                                "height": subset_row[6]}

                removed_boxes_list.append(r_box_dic)

        if len(blue_list) != 0:
            blue_array = np.array(blue_list)
            coordinates["blue"] = blue_array
        else:
            coordinates["blue"] = None

        if len(red_list) != 0:
            red_array = np.array(red_list)
            coordinates["red"] = red_array
        else:
            coordinates["red"] = None

        if len(yellow_list) != 0:
            yellow_array = np.array(yellow_list)
            coordinates["yellow"] = yellow_array
        else:
            coordinates["yellow"] = None

        if image_name in os.listdir(image_folder):

            record["coordinates"] = coordinates
            record["filename"] = os.path.join(image_folder, image_name)
            record["image_size"] = image_size

        records.append(record)

    print("{} boxes removed".format(removed_boxes))

    return records, removed_boxes_list

DATA_PATH = "/net/serpico-fs2/adeschem/data/metaphase_data/genci_data"

### MAKING HEATMAP DATASETS ###

# making dataset from first annotated images set (point annotations)

print("making original heatmap dataset")

image_folder = os.path.join(DATA_PATH, "images/sa_images")
annotation_folder = os.path.join(DATA_PATH, "annotations/point_images")
annotations = make_list(image_folder=image_folder,
                        annotation_folder=annotation_folder,
                        to_remove=to_remove)
print(len("annotations: {}".format(len(annotations))))

# retrieving images with aberrations, sampling images without them to make a balanced dataset

with_aberr = [record for record in annotations if
              any(record["center_coordinates"][v] is not None for v in record["center_coordinates"])]

dataset_path = os.path.join(DATA_PATH, "training_datasets/point_dataset")

with open(os.path.join(dataset_path, "full_dataset.pickle"), "wb") as pf:
    pickle.dump(annotations, pf)

with open(os.path.join(dataset_path, "only_aberrations.pickle"), "wb") as pf:
    pickle.dump(with_aberr, pf)

# making heatmap dataset (make_training_list) from 2nd annotated dataset (march 2022)

print("making march 2022 heatmap dataset")

image_folder = os.path.join(DATA_PATH, "images/wa_images")
annotation_folder = os.path.join(DATA_PATH, "annotations/march_2022_annotations")

annotations, removed_boxes_list = make_training_list(image_folder=image_folder, annotation_folder=annotation_folder) 
with_aberr = [record for record in annotations if any(record["center_coordinates"][v] is not None for v in record["center_coordinates"])] 
print(len("annotations: {}".format(len(annotations))))

dataset_path = os.path.join(DATA_PATH, "training_datasets/march_2022_dataset")

with open(os.path.join(dataset_path, "full_dataset.pickle"), "wb") as pf:

    pickle.dump(annotations, pf)
                
with open(os.path.join(dataset_path, "only_aberrations.pickle"), "wb") as pf:

    pickle.dump(with_aberr, pf)

# dumping removed boxes 

with open("removed_boxes_list_march_2022.txt", "w") as text_file:

    for elt in removed_boxes_list:

        text_file.write(str(elt))
        text_file.write("\n")

# joining both datasets

print("joining datasets")

input_old = os.path.join(DATA_PATH, "training_datasets/point_dataset/full_dataset.pickle")
input_new = os.path.join(DATA_PATH, "training_datasets/march_2022_dataset/full_dataset.pickle")

old_list = pickle.load(open(input_old, "rb"))
march_data = pickle.load(open(input_new, "rb"))
complete_list = old_list + march_data

with_aberr = [record for record in complete_list if any(record["center_coordinates"][v] is not None for v in record["center_coordinates"])]

dataset_path = os.path.join(DATA_PATH, "training_datasets/complete_heatmap_dataset")

with open(os.path.join(dataset_path, "full_dataset.pickle"), "wb") as pf:

    pickle.dump(complete_list, pf)
                
with open(os.path.join(dataset_path, "only_aberrations.pickle"), "wb") as pf:

    pickle.dump(with_aberr, pf)

print("len(old_list): {}".format(len(old_list)))
print("len(complete_list): {}".format(len(complete_list)))
print("done")

### MAKING BBOX DATASETS ###

# making bbox dataset (make bboxes list) from march 2022 dataset 

print("making march 2022 bbox dataset")

image_folder = os.path.join(DATA_PATH, "images/wa_images")
annotation_folder = os.path.join(DATA_PATH, "annotations/march_2022_annotations")

annotations, removed_boxes_list = make_bboxes_list(image_folder=image_folder, annotation_folder=annotation_folder)
with_aberr = [record for record in annotations if any(record["coordinates"][v] is not None for v in record["coordinates"])]
print(len("annotations: {}".format(len(annotations))))
print(len("with_aberr: {}".format(len(with_aberr))))

dataset_path = os.path.join(DATA_PATH,"training_datasets/march_2022_dataset")

with open(os.path.join(dataset_path, "full_dataset_bboxes.pickle"), "wb") as pf:

    pickle.dump(annotations, pf)
                
with open(os.path.join(dataset_path, "only_aberrations_bboxes.pickle"), "wb") as pf:

    pickle.dump(with_aberr, pf)

# making bbox dataset (make bboxes list) from IRBA dataset 

print("making IRBA bbox dataset")

image_folder = os.path.join(DATA_PATH, "images/irba_images")
annotation_folder = os.path.join(DATA_PATH, "annotations/irba_annotations/CoordROI.xlsx")
annotations, removed_boxes_list = make_bboxes_IRBA(image_folder=image_folder, annotations_path=annotation_folder)
with_aberr = [record for record in annotations if any(record["coordinates"][v] is not None for v in record["coordinates"])]
print(len("annotations: {}".format(len(annotations))))
print(len("with_aberr: {}".format(len(with_aberr))))

dataset_path = os.path.join(DATA_PATH, "training_datasets/irba_dataset")

with open(os.path.join(dataset_path, "full_dataset_bboxes.pickle"), "wb") as pf:

    pickle.dump(annotations, pf)
                
with open(os.path.join(dataset_path, "only_aberrations_bboxes.pickle"), "wb") as pf:

    pickle.dump(with_aberr, pf)

print("joining datasets")

input_old = os.path.join(DATA_PATH, "training_datasets/march_2022_dataset/full_dataset_bboxes.pickle")
input_new = os.path.join(DATA_PATH, "training_datasets/irba_dataset/full_dataset_bboxes.pickle")
march_data = pickle.load(open(input_old, "rb"))
irba_data = pickle.load(open(input_new, "rb"))
complete_list = irba_data + march_data

with_aberr = [record for record in complete_list if any(record["coordinates"][v] is not None for v in record["coordinates"])]

dataset_path = os.path.join(DATA_PATH, "training_datasets/complete_bbox_dataset/full_dataset_bboxes.pickle")

with open(os.path.join(dataset_path, "full_dataset.pickle"), "wb") as pf:

    pickle.dump(complete_list, pf)
                
with open(os.path.join(dataset_path, "only_aberrations.pickle"), "wb") as pf:

    pickle.dump(with_aberr, pf)

print("len(march_data): {}".format(len(march_data)))
print("len(irba_data): {}".format(len(irba_data)))
print("done")
