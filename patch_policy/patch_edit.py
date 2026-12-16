
def find_patch(patch:np.ndarray, img:np.ndarray):
    def normalize(patch):
        return (patch - patch.min()) / (patch.max() - patch.min())

    position = 0,0
    patch_shape = patch.shape
    patch = normalize(patch)
    diff_dic = {}
    for i in range(img.shape[0]-patch_shape[0]):
        for j in range(img.shape[1]-patch_shape[1]):
            sel = img[i:i+patch_shape[0],j:j+patch_shape[1]]
            diff = normalize(sel) - patch

            
            diff_dic[(j,i)] = np.abs(diff.sum())
    
    # raise ValueError("Patch not found in image")
    s = min(diff_dic, key=diff_dic.get)
    # print(*diff_dic.values())
    
    return s


import matplotlib.pyplot as plt
from patch_policy import load_traces
from igor2 import binarywave
import numpy as np 

ibw = binarywave.load("data/scan_main_0000.ibw")
wave = ibw["wave"]
data = np.array(
    wave["wData"]
)
