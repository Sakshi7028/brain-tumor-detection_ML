import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, classification_report, confusion_matrix)
import seaborn as sns
import random
import pydicom
from pydicom.errors import InvalidDicomError
import lime
from lime import lime_image
import shap

def generate_lime_explanation(model, image_tensor, pil_image, device, class_names, top_labels=1):
    """
    Generate LIME explanation for a prediction.
    Returns matplotlib figure.
    """
    def predict_fn(images):
        # images: numpy array (N, H, W, C) in [0,255]
        batch = torch.stack([
            transforms.ToTensor()(Image.fromarray(img.astype(np.uint8))) 
            for img in images
        ]).to(device)
        with torch.no_grad():
            out = model(batch)
            probs = F.softmax(out, dim=1).cpu().numpy()
        return probs

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        np.array(pil_image), 
        predict_fn,
        top_labels=top_labels,
        hide_color=0,
        num_samples=1000
    )
    
    # Get explanation for predicted class
    pred_idx = predict_fn(np.array(pil_image)[None])[0].argmax()
    temp, mask = explanation.get_image_and_mask(
        pred_idx, positive_only=True, num_features=10, hide_rest=False
    )
    
    fig, ax = plt.subplots(figsize=(5,5))
    ax.imshow(temp)
    ax.set_title(f'LIME Explanation: {class_names[pred_idx]}')
    ax.axis('off')
    return fig

def generate_shap_explanation(model, image_tensor, pil_image, device, class_names, background=None):
    """
    Generate SHAP explanation using GradientExplainer.
    Returns matplotlib figure.
    """
    # Convert image to tensor and add batch dim
    img_tensor = image_tensor.to(device)
    
    # Use a small background of random images from dataset? 
    # For simplicity, use a single black/zero image as reference.
    if background is None:
        background = torch.zeros((1, 3, 224, 224)).to(device)
    else:
        background = background.to(device)
    
    e = shap.GradientExplainer(model, background)
    shap_values = e.shap_values(img_tensor)
    
    # shap_values shape: (num_outputs, 1, C, H, W)
    pred_idx = torch.argmax(model(img_tensor), dim=1).item()
    sv = shap_values[pred_idx][0]  # (C, H, W)
    
    # Convert to grayscale attribution map
    sv = np.transpose(sv, (1,2,0))
    sv = np.abs(sv).mean(axis=-1)
    
    fig, ax = plt.subplots(figsize=(5,5))
    ax.imshow(pil_image)
    im = ax.imshow(sv, cmap='jet', alpha=0.5)
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f'SHAP Attribution: {class_names[pred_idx]}')
    ax.axis('off')
    return fig

def load_dicom_image(file_path):
    """
    Load a DICOM file and return a normalized numpy array (H,W) or (H,W,3).
    Handles various photometric interpretations.
    """
    ds = pydicom.dcmread(file_path)
    img = ds.pixel_array.astype(np.float32)
    
    # Normalize to [0,255]
    if img.max() != img.min():
        img = (img - img.min()) / (img.max() - img.min()) * 255.0
    else:
        img = np.zeros_like(img)
    img = img.astype(np.uint8)
    
    # Handle Photometric Interpretation
    photometric = getattr(ds, 'PhotometricInterpretation', '')
    if photometric == 'MONOCHROME1':
        img = 255 - img  # invert
    
    # Convert single channel to 3-channel RGB
    if len(img.shape) == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    
    return img

class FocalLoss(nn.Module):
    """Focal Loss for class imbalance"""
    
    def __init__(self, gamma=2, alpha=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class LabelSmoothingLoss(nn.Module):
    """Label Smoothing Loss"""
    
    def __init__(self, classes, smoothing=0.1, dim=-1):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
        self.dim = dim
        
    def forward(self, pred, target):
        pred = pred.log_softmax(dim=self.dim)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=self.dim))

class Mixup:
    """Mixup augmentation"""
    
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        
    def __call__(self, x, y):
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
            
        batch_size = x.size()[0]
        index = torch.randperm(batch_size)
        
        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam

class EarlyStopping:
    """Early stopping with model checkpointing"""
    
    def __init__(self, patience=7, min_delta=0, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model = None
    
    def __call__(self, val_loss, model=None):
        if self.best_loss is None:
            self.best_loss = val_loss
            if model:
                self.best_model = model.state_dict().copy()
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
            if model:
                self.best_model = model.state_dict().copy()
    
    def load_best_model(self, model):
        if self.best_model:
            model.load_state_dict(self.best_model)

class GradCAM:
    """Grad-CAM implementation"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        self.model.zero_grad()
        
        class_loss = output[0, target_class]
        class_loss.backward()
        
        gradients = self.gradients[0].cpu().numpy()
        activations = self.activations[0].cpu().numpy()
        
        weights = np.mean(gradients, axis=(1, 2))
        
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        cam = np.maximum(cam, 0)
        
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam

def plot_training_history(history, save_path=None):
    """Plot training history with enhanced visualization"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss', marker='o', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Validation Loss', marker='s', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Accuracy', marker='o', linewidth=2)
    axes[0, 1].plot(history['val_acc'], label='Validation Accuracy', marker='s', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0, 1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot loss difference
    if len(history['train_loss']) > 1:
        train_loss_diff = np.diff(history['train_loss'])
        val_loss_diff = np.diff(history['val_loss'])
        epochs = range(1, len(train_loss_diff) + 1)
        
        axes[1, 0].plot(epochs, train_loss_diff, label='Train Loss Δ', marker='o', linewidth=2)
        axes[1, 0].plot(epochs, val_loss_diff, label='Val Loss Δ', marker='s', linewidth=2)
        axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        axes[1, 0].set_xlabel('Epoch', fontsize=12)
        axes[1, 0].set_ylabel('Loss Change', fontsize=12)
        axes[1, 0].set_title('Loss Change Rate', fontsize=14, fontweight='bold')
        axes[1, 0].legend(fontsize=10)
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot learning rate if available
    if 'lr' in history:
        axes[1, 1].plot(history['lr'], label='Learning Rate', color='purple', linewidth=2)
        axes[1, 1].set_xlabel('Epoch', fontsize=12)
        axes[1, 1].set_ylabel('Learning Rate', fontsize=12)
        axes[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1, 1].legend(fontsize=10)
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()

def plot_confusion_matrix(cm, classes, save_path=None, normalize=False):
    """Plot confusion matrix with enhanced visualization"""
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title = 'Normalized Confusion Matrix'
    else:
        fmt = 'd'
        title = 'Confusion Matrix'
    
    plt.figure(figsize=(12, 10))
    
    sns.heatmap(cm, annot=True, fmt=fmt, xticklabels=classes, yticklabels=classes,
                cmap='Blues', cbar=True, square=True, linewidths=1, linecolor='gray')
    
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=14, fontweight='bold')
    plt.title(title, fontsize=16, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(rotation=0, fontsize=11)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()

def calculate_metrics(y_true, y_pred, classes):
    """Calculate comprehensive classification metrics"""
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'classification_report': classification_report(y_true, y_pred, target_names=classes)
    }
    
    # Per-class metrics
    metrics['per_class_precision'] = precision_score(y_true, y_pred, average=None, zero_division=0)
    metrics['per_class_recall'] = recall_score(y_true, y_pred, average=None, zero_division=0)
    metrics['per_class_f1'] = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    return metrics

def save_checkpoint(model, optimizer, epoch, val_acc, val_loss, save_path, classes=None):
    """Save model checkpoint with additional info"""
    
    checkpoint = {
        'epoch': epoch,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'val_acc': val_acc,
        'val_loss': val_loss,
        'classes': classes
    }
    
    # Save to temporary file first, then rename to avoid corruption
    temp_path = save_path + '.tmp'
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, save_path)
    
    print(f"Checkpoint saved to {save_path}")

def load_checkpoint(model, optimizer, checkpoint_path, device):
    """Load model checkpoint"""
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer'])
    
    epoch = checkpoint['epoch']
    val_acc = checkpoint['val_acc']
    val_loss = checkpoint['val_loss']
    classes = checkpoint.get('classes', None)
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"Resuming from epoch {epoch} (Val Acc: {val_acc:.2f}%, Val Loss: {val_loss:.4f})")
    
    return model, optimizer, epoch, val_acc, val_loss, classes

def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to {seed}")

if __name__ == "__main__":
    print("Enhanced utility functions module loaded")
    print("Contains: FocalLoss, LabelSmoothing, Mixup, EarlyStopping, GradCAM")
    print("Contains: Plotting functions, metrics calculation, checkpoint handling")