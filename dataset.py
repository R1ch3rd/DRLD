import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_dataset
from sklearn.model_selection import train_test_split

import config


class FetalPlanesDataset(Dataset):
    """Fetal brain plane dataset loaded from HuggingFace.

    Source: qingyuyang/Fetal_Planes_DB
    Classes (3): Trans-cerebellum (0), Trans-thalamic (1), Trans-ventricular (2)

    The HF dataset has only a single 'train' split, so we perform a
    stratified 80/20 split internally using a fixed random seed.
    """

    def __init__(self, train=True, transform=None):
        self.transform = transform

        # Load from HuggingFace (cached locally after first download)
        hf_data = load_dataset(
            config.HF_DATASET_ID, split=config.HF_DATASET_SPLIT)

        # Stratified 80/20 split
        labels = hf_data["label"]
        indices = np.arange(len(hf_data))
        train_idx, test_idx = train_test_split(
            indices, train_size=config.TRAIN_RATIO,
            stratify=labels, random_state=42)

        self.indices = train_idx if train else test_idx
        self.hf_data = hf_data
        self.classes = config.CLASS_NAMES
        self.label_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.idx_to_label = {i: name for i, name in enumerate(self.classes)}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = int(self.indices[idx])
        sample = self.hf_data[real_idx]
        image = sample["image"].convert("RGB")
        label = int(sample["label"])
        if self.transform:
            image = self.transform(image)
        return image, label


def get_dataloaders(batch_size=config.CLASSIFIER_BATCH_SIZE,
                    image_size=config.IMAGE_SIZE):
    """Create train and test DataLoaders with standard transforms."""
    train_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_ds = FetalPlanesDataset(train=True, transform=train_transform)
    test_ds = FetalPlanesDataset(train=False, transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=2, pin_memory=True)
    print(f"Train: {len(train_ds)} | Test: {len(test_ds)}")
    return train_loader, test_loader


def get_raw_dataset(train=False, image_size=config.IMAGE_SIZE):
    """Get dataset returning [0,1] tensors (no normalization) for RL env."""
    raw_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
    ])
    return FetalPlanesDataset(train=train, transform=raw_transform)
