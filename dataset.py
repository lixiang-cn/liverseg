import os
import random
import numpy as np
import SimpleITK as sitk
import nibabel as nib
import torch
from torch.utils.data import Dataset as dataset
import pandas as pd


class Dataset(dataset):
    def __init__(self, Phase='Train', slice_size=48, n_class=2):
        frame = pd.read_csv(r'DataTableExample.csv')
        self.frame = frame[frame['Phase'] == Phase]
        self.ct_list = self.frame['Path Image'].tolist()
        self.seg_list = self.frame['Path Mask'].tolist()

        self.slice_size = slice_size
        self.n_class = n_class

    def __getitem__(self, index):
        ct_path = self.ct_list[index]
        seg_path = self.seg_list[index]
        sub_id = os.path.split(ct_path)[-1].split('.')[0].replace('volumes-', '')
        ct = sitk.ReadImage(ct_path, sitk.sitkInt16)
        seg = sitk.ReadImage(seg_path, sitk.sitkUInt8)
        ct_array = sitk.GetArrayFromImage(ct)
        seg_array = sitk.GetArrayFromImage(seg)
        ct_array = ct_array.astype(np.float32)
        start_slice = random.randint(0, ct_array.shape[0] - self.slice_size)
        end_slice = start_slice + self.slice_size - 1
        ct_array = ct_array[start_slice:end_slice + 1, :, :]
        seg_array = seg_array[start_slice:end_slice + 1, :, :]
        seg_array = np.eye(self.n_class + 1)[seg_array].transpose(3, 0, 1, 2)
        ct_array = torch.FloatTensor(ct_array).unsqueeze(0)
        seg_array = torch.FloatTensor(seg_array)
        return ct_array, seg_array, sub_id

    def __len__(self):
        return len(self.ct_list)
