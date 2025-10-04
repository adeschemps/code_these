import pickle
import ipdb 
from tqdm import tqdm 
from PIL import Image 
from lmfit import Model, report_fit
import numpy as np
import matplotlib.pyplot as plt 
from PIL import ImageOps 
from sklearn.cluster import KMeans 
from skimage.measure import label 
from torchvision.utils import save_image 
import torch 

pickle_path = "/net/serpico-fs2/adeschem/data/metaphase_data/strong_annotations/training_datasets/bboxes_dataset/full_dataset.pickle"
image_size = (1008, 888)

with open(pickle_path, "rb") as pf:
    annotations = pickle.load(pf)

# ellipse fit functions 

def f(x, y, A, x0, y0, sigma_x, sigma_y, theta):
    theta = np.radians(theta)
    sigx2 = sigma_x**2; sigy2 = sigma_y**2
    a = np.cos(theta)**2/(2*sigx2) + np.sin(theta)**2/(2*sigy2)
    b = np.sin(theta)**2/(2*sigx2) + np.cos(theta)**2/(2*sigy2)
    c = np.sin(2*theta)/(4*sigx2) - np.sin(2*theta)/(4*sigy2)
    
    expo = -a*(x-x0)**2 - b*(y-y0)**2 - 2*c*(x-x0)*(y-y0)
    return A*np.exp(expo)    

fmodel = Model(f, independent_vars=('x','y'))

print("lmfit parameter names:", fmodel.param_names)
print("lmfit independent variable:", fmodel.independent_vars)

def getest2DGF(x, y, I):
    """Given the meshgrid (Xg,Yg) in x and y and the image intensities on that grid in I
    then use the moments of your image to calculate constants a, b and c from which we can
    calculate the semi major axis length (1 sigma) and semi minor axis legth (1 sigma) and
    the angle between the major axis and the positive x axis measured counter clockwise.
    If values a, b and c do not comply to the conditions for an ellipse, then return None.
    The calling environment should check the return value."""
    
    M0 = I.sum()
    x0 = (x*I).sum()/M0
    y0 = (y*I).sum()/M0
    Mxx = (x*x*I).sum()/M0 - x0*x0
    Myy = (y*y*I).sum()/M0 - y0*y0
    Mxy = (x*y*I).sum()/M0 - x0*y0
    D = 2*(Mxx*Myy-Mxy*Mxy)
    a = Myy/D
    b = Mxx/D
    c = -Mxy/D
    if a*b-c*c < 0 or a <= 0 or b <= 0:
        return None
    
    # Find the area of one pixel expressed in grids to find amplitude A
    Nx = x[0].size
    Ny = y[:,0].size
    dx = abs(x[0,0]-x[0,-1])/Nx
    dy = abs(y[0,0]-y[-1,-1])/Ny
    A = dx*dy*M0*(a*b-c*c)**0.5/np.pi
    
    p = ((a-b)**2+4*c*c)**0.5   
    theta = np.degrees(0.5*np.arctan(2*c/(a-b))) 
    if a-b > 0: # Not HW1 but the largest axis corresponds to theta.
        theta += 90.0
    if theta < 0:
        theta += 180
    
    # Major and minor axis lengths
    major = (1/(a+b-p))**0.5
    minor = (1/(a+b+p))**0.5
    sx = major
    sy = minor
    return A, x0, y0, sx, sy, theta

for index, annotation in tqdm(enumerate(annotations)):

    image = Image.open(annotation["filename"])

    if image.size != image_size:

        image.resize(size=image_size)
    
    for key in annotation["coordinates"].keys():

        boxes = annotation["coordinates"][key]

        if boxes is not None:

            for box in boxes:

                xmin, ymin, xmax, ymax = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                height, width = (ymax - ymin), (xmax - xmin)
                crop = np.array(ImageOps.invert(image.crop((xmin, ymin, xmax, ymax))))

                # clustering image with kmeans and excluding darkest cluster center (background because image is inverted)

                rshpd_crop = np.reshape(crop, (crop.shape[0]*crop.shape[1],1))
                kmeans = KMeans(n_clusters=3, random_state=0).fit(rshpd_crop)
                labels, cluster_centers = kmeans.labels_, kmeans.cluster_centers_
                indices = np.argsort(cluster_centers, axis=0)

                # connected components labelling: retrieving only largest connected components

                no_background = np.reshape((labels == indices[-1]).astype(np.uint8), crop.shape)
                connected_components = label(no_background, background=0)

                max_cc = 1

                for cc in np.unique(connected_components[connected_components > 0]):

                    n_pixels = np.sum(connected_components == cc)

                    if n_pixels > np.sum(connected_components == max_cc):

                        max_cc = cc
                
                largest_cc = (connected_components == max_cc).astype(np.uint8)
                binarized_crop = crop*largest_cc
                
                # fitting 2D gaussian over crop 

                x, y = np.linspace(-width/2, width/2, int(width)), np.linspace(-height/2, height/2, int(height))
                Xg, Yg = np.meshgrid(x, y)

                # initial parameters are estimated from image moments
                Ae, x0e, y0e, sxe, sye, thetae = getest2DGF(Xg, Yg, crop)
                print("Found initial estimates: ", Ae, x0e, y0e, sxe, sye, thetae)
                # model is fitted using this estimation
                result = fmodel.fit(binarized_crop, x=Xg, y=Yg, A=Ae, x0=x0e, y0=y0e, sigma_x=sxe, sigma_y=sye, theta=thetae)
                # model is evaluated on image grid
                fit = fmodel.func(Xg, Yg, **result.best_values)


                fig, ax = plt.subplots(figsize=(12,6))
                to_plot = np.concatenate((binarized_crop, crop, fit), axis=1)
                im = plt.imshow(to_plot, interpolation="none", origin='lower', cmap='jet')
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.grid(color='w')
                plt.savefig("crop_plots/{}.png".format(str(index).zfill(4)))




