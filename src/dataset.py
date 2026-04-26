import os
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image
import cv2
import pydicom  # Added for DICOM support

def load_dicom_image(file_path):
    """Load DICOM file and return RGB numpy array."""
    ds = pydicom.dcmread(file_path)
    img = ds.pixel_array.astype(np.float32)
    if img.max() != img.min():
        img = (img - img.min()) / (img.max() - img.min()) * 255.0
    else:
        img = np.zeros_like(img)
    img = img.astype(np.uint8)
    photometric = getattr(ds, 'PhotometricInterpretation', '')
    if photometric == 'MONOCHROME1':
        img = 255 - img
    if len(img.shape) == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    return img


class BrainTumorDataset(torch.utils.data.Dataset):
    """Custom dataset with advanced augmentation"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.images = []
        self.labels = []

        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    ext = os.path.splitext(img_name)[1].lower()
                    if ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.dcm', '.dicom']:
                        self.images.append(os.path.join(class_dir, img_name))
                        self.labels.append(self.class_to_idx[class_name])

        print(f"Found {len(self.images)} images in {len(self.classes)} classes")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        ext = os.path.splitext(img_path)[1].lower()

        # Load image based on extension
        if ext in ['.dcm', '.dicom']:
            image = load_dicom_image(img_path)
        else:
            image = cv2.imread(img_path)
            if image is None:
                # Try with PIL if OpenCV fails
                image = np.array(Image.open(img_path).convert('RGB'))
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label = self.labels[idx]

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        else:
            # Default transform if none provided
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        return image, label


def get_transforms(img_size=224, is_train=True):
    """Get data transforms with augmentation for training"""

    if is_train:
        transform = A.Compose([
            A.Resize(img_size, img_size),
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Transpose(p=0.3),
            A.OneOf([
                A.MotionBlur(blur_limit=3, p=0.5),
                A.MedianBlur(blur_limit=3, p=0.5),
                A.GaussianBlur(blur_limit=3, p=0.5),
            ], p=0.3),
            A.OneOf([
                A.OpticalDistortion(distort_limit=0.05, p=0.5),
                A.GridDistortion(num_steps=5, distort_limit=0.05, p=0.5),
                A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.5),
            ], p=0.2),
            A.OneOf([
                A.CLAHE(clip_limit=2, tile_grid_size=(8, 8), p=0.5),
                A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            ], p=0.3),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.2),
            A.CoarseDropout(max_holes=4, max_height=20, max_width=20, p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        transform = A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    return transform


def get_dataloaders(data_dir, batch_size=32, img_size=224, num_workers=0):
    """
    Get dataloaders for training, validation, and testing.
    Set num_workers=0 for Windows to avoid multiprocessing issues.
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    train_dataset = BrainTumorDataset(
        root_dir=train_dir,
        transform=get_transforms(img_size, is_train=True)
    )

    val_dataset = BrainTumorDataset(
        root_dir=val_dir if os.path.exists(val_dir) else train_dir,
        transform=get_transforms(img_size, is_train=False)
    )

    test_dataset = None
    if os.path.exists(test_dir):
        test_dataset = BrainTumorDataset(
            root_dir=test_dir,
            transform=get_transforms(img_size, is_train=False)
        )
    else:
        print("Test directory not found. Using validation set for testing.")
        test_dataset = val_dataset

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    classes = train_dataset.classes

    print(f"\nDataset Summary:")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Testing samples: {len(test_dataset)}")
    print(f"Classes: {classes}")
    print(f"Class mapping: {train_dataset.class_to_idx}")

    return train_loader, val_loader, test_loader, classes