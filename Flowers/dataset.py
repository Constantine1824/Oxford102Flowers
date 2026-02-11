import torch
from torch.utils.data import Dataset
import torchvision
import tarfile
import requests
from .transformer import train_transform, val_transform, test_transform
from torch.utils.data import random_split
import os
import scipy

IMAGE_URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
LABEL_URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat"

def download_datasets():
	os.makedirs('flower_data/jpg', exist_ok=True)
	img_filename = 'flowers.tgz'
	image_file = requests.get(IMAGE_URL)
	with open(img_filename, 'wb') as f:
		f.write(image_file.content)

	labels = requests.get(LABEL_URL)

	with open('flower_data/labels.mat', 'wb') as f:
		f.write(labels.content)
	
	extract_folder = 'flower_data/jpg'
	with tarfile.open(img_filename, 'r:gz') as tar:
		tar.extractall(extract_folder)
	print('Done')
  

# def download_datasets():
#   try:
#     img_resp = requests.get(IMAGE_URL)
#     print(img_resp.content)
#   except Exception as e:
#     print(e)
#   os.makedirs('flower_data/jpg', exist_ok=True)
#   img_filename = 'flowers.tgz'
#   with requests.get(IMAGE_URL, stream=True) as r:
#     with open(img_filename, 'wb') as f:
#       for chunk in r.iter_content(chunk_size=8182):
#         f.write(chunk)
#   labels = requests.get(LABEL_URL)

#   with open('flower_data/labels.mat', 'wb') as f:
#     f.write(labels.content)
  
#   extract_folder = 'flower_data/jpg'
#   with tarfile.open(img_filename, 'r:gz') as tar:
#     tar.extractall(extract_folder)
#   print('Done')
  

class FlowersDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, 'jpg/jpg')
        self.labels_mat = scipy.io.loadmat(os.path.join(root_dir, 'labels.mat'))
        self.labels = self.labels_mat['labels'][0]-1
        self.error_log = []

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        from PIL import Image 
        img_name = f'image_{idx+1:05d}.jpg'
        img_path = os.path.join(self.img_dir, img_name)
        try:
            label = self.labels[idx]
            image = Image.open(img_path)
            # image.verify()
            
            if image.size[0] < 32 or image.size[1] < 32:
                raise ValueError
            if image.mode != 'RGB':
                image = image.convert('RGB')
            if self.transform is not None:
                #print(type(image))
                image = self.transform(image)
            return image, label
        except Exception as e:
            self.error_log.append({
                'index': idx,
                'error': str(e),
                'path' : img_path
            })
            next_idx = (idx+1) % len(self)
            return self.__getitem__(next_idx)

def split_dataset(dataset: Dataset):
    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = int(len(dataset) - (train_size + val_size))
    train, val, test = random_split(dataset, [train_size, val_size, test_size])
    return train, val, test

def load_and_transform(root_dir):
    train_dataset = FlowersDataset(root_dir, transform=train_transform)
    val_dataset = FlowersDataset(root_dir, transform=val_transform)
    test_dataset = FlowersDataset(root_dir, transform=test_transform)

    train, _, _ = split_dataset(train_dataset)
    _, val, _ = split_dataset(val_dataset)
    _, _, test = split_dataset(test_dataset)
    return train, val, test
