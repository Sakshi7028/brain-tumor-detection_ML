import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from tqdm import tqdm
import argparse
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import wandb

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import get_dataloaders
from src.model import get_model, count_parameters
from src.utils import (
    save_checkpoint, plot_training_history, calculate_metrics,
    plot_confusion_matrix, EarlyStopping, Mixup, FocalLoss,
    LabelSmoothingLoss
)

def train_epoch(model, dataloader, criterion, optimizer, scheduler, device, epoch, mixup=None):
    """Train for one epoch with mixup augmentation"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)
        
        # Apply mixup if enabled
        if mixup:
            images, labels_a, labels_b, lam = mixup(images, labels)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        
        # Calculate loss
        if mixup:
            loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
        else:
            loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        
        if mixup:
            # For mixup, we approximate accuracy
            correct += (lam * (predicted == labels_a).sum().item() + 
                       (1 - lam) * (predicted == labels_b).sum().item())
        else:
            correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{running_loss/(batch_idx+1):.4f}',
            'acc': f'{100*correct/total:.2f}%',
            'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
        })
        
        # Log to wandb
        if wandb.run:
            wandb.log({
                'train_batch_loss': loss.item(),
                'train_batch_acc': 100 * (predicted == labels).sum().item() / labels.size(0),
                'learning_rate': optimizer.param_groups[0]['lr']
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='[Val]')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss/len(pbar):.4f}',
                'acc': f'{100*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc, all_preds, all_labels

def train(args):
    """Main training function"""
    
    # Initialize wandb
    if args.use_wandb:
        wandb.init(project="brain-tumor-detection", config=vars(args))
        config = wandb.config
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Get dataloaders
    print("\nLoading datasets...")
    train_loader, val_loader, test_loader, classes = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers
    )
    
    # Save class names
    class_file = os.path.join(args.save_dir, 'class_names.json')
    with open(class_file, 'w') as f:
        json.dump(classes, f, indent=2)
    print(f"Class names saved to {class_file}")
    
    # Create model
    print(f"\nCreating model: {args.model}")
    model = get_model(
        model_name=args.model,
        num_classes=len(classes),
        pretrained=args.pretrained
    )
    model = model.to(device)
    count_parameters(model)
    
    # Define loss function
    if args.loss == 'cross_entropy':
        criterion = nn.CrossEntropyLoss()
    elif args.loss == 'focal':
        criterion = FocalLoss(gamma=args.focal_gamma)
    elif args.loss == 'label_smoothing':
        criterion = LabelSmoothingLoss(classes=len(classes), smoothing=args.label_smoothing)
    else:
        raise ValueError(f"Unknown loss: {args.loss}")
    
    # Define optimizer
        # ==================== OPTIMIZER ====================
    if args.optimizer.lower() == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999)
        )
        print(f"✅ Using Adam optimizer with lr={args.lr}, weight_decay={args.weight_decay}")

    elif args.optimizer.lower() == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999)
        )
        print(f"✅ Using AdamW optimizer with lr={args.lr}, weight_decay={args.weight_decay}")

    elif args.optimizer.lower() == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
            nesterov=True
        )
        print(f"✅ Using SGD optimizer with lr={args.lr}, momentum=0.9, weight_decay={args.weight_decay}")

    elif args.optimizer.lower() == 'rmsprop':
        optimizer = optim.RMSprop(
            model.parameters(),
            lr=args.lr,
            alpha=0.99,
            weight_decay=args.weight_decay
        )
        print(f"✅ Using RMSprop optimizer with lr={args.lr}, weight_decay={args.weight_decay}")

    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    # ==================== SCHEDULER ====================
    if args.scheduler == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
    elif args.scheduler == 'reduce':
        scheduler = lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=5, factor=0.5, verbose=True
        )
    elif args.scheduler == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    else:
        scheduler = None
    # Learning rate scheduler

    if args.scheduler == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
    elif args.scheduler == 'reduce':
        scheduler = lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=5, factor=0.5, verbose=True
        )
    elif args.scheduler == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    else:
        scheduler = None
    
    # Mixup augmentation
    mixup = Mixup(alpha=args.mixup_alpha) if args.use_mixup else None
    
    # Early stopping
    early_stopping = EarlyStopping(patience=args.patience, verbose=True)
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_val_acc = 0.0
    
    print("\n" + "="*50)
    print("STARTING TRAINING")
    print("="*50)
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, 
            scheduler, device, epoch, mixup
        )
        
        # Validate
        val_loss, val_acc, val_preds, val_labels = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Update learning rate
        if scheduler is not None:
            if args.scheduler == 'reduce':
                if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Log to wandb
        if args.use_wandb:
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'lr': optimizer.param_groups[0]['lr']
            })
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(args.save_dir, 'best_model.pt')
            save_checkpoint(
                model, optimizer, epoch, val_acc, val_loss, 
                best_model_path, classes
            )
            print(f"  ✓ New best model saved! (Val Acc: {val_acc:.2f}%)")
        
        # Save latest model
        latest_model_path = os.path.join(args.save_dir, 'latest_model.pt')
        save_checkpoint(
            model, optimizer, epoch, val_acc, val_loss, 
            latest_model_path, classes
        )
        
        # Early stopping
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print("\nEarly stopping triggered!")
            break
    
    print("\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    # Plot training history
    plot_path = os.path.join(args.save_dir, 'training_history.png')
    plot_training_history(history, save_path=plot_path)
    
    # Test the best model
    print("\n" + "="*50)
    print("TESTING BEST MODEL")
    print("="*50)
    
    # Load best model
    best_checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(best_checkpoint['state_dict'])
    
    # Test
    test_loss, test_acc, test_preds, test_labels = validate_epoch(
        model, test_loader, criterion, device
    )
    
    # Calculate metrics
    metrics = calculate_metrics(test_labels, test_preds, classes)
    
    # Print results
    print(f"\nTest Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"F1 Score (macro): {metrics['f1_macro']:.4f}")
    
    print("\nClassification Report:")
    print(metrics['classification_report'])
    
    # Plot confusion matrix
    cm_path = os.path.join(args.save_dir, 'confusion_matrix.png')
    plot_confusion_matrix(metrics['confusion_matrix'], classes, save_path=cm_path)
    
    # Save test metrics
    test_metrics_path = os.path.join(args.save_dir, 'test_metrics.json')
    metrics_to_save = {
        'accuracy': float(metrics['accuracy']),
        'precision_macro': float(metrics['precision_macro']),
        'recall_macro': float(metrics['recall_macro']),
        'f1_macro': float(metrics['f1_macro']),
        'test_loss': float(test_loss)
    }
    with open(test_metrics_path, 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    print(f"\nTest metrics saved to {test_metrics_path}")
    
    # Final wandb logging
    if args.use_wandb:
        wandb.log({
            'test_accuracy': metrics['accuracy'],
            'test_f1_macro': metrics['f1_macro'],
            'test_loss': test_loss
        })
        wandb.finish()
    
    return model, history, metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Brain Tumor Classification Model')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Path to data directory')
    parser.add_argument('--save_dir', type=str, default='saved_models',
                       help='Directory to save models and results')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='efficientnet',
                       choices=['efficientnet', 'resnet152', 'densenet', 'ensemble'],
                       help='Model architecture')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pretrained weights')
    parser.add_argument('--img_size', type=int, default=224,
                       help='Input image size')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--optimizer', type=str, default='adamw',
                       choices=['adam', 'sgd', 'adamw'],
                       help='Optimizer')
    parser.add_argument('--scheduler', type=str, default='cosine',
                       choices=['cosine', 'reduce', 'step', 'none'],
                       help='Learning rate scheduler')
    parser.add_argument('--loss', type=str, default='label_smoothing',
                       choices=['cross_entropy', 'focal', 'label_smoothing'],
                       help='Loss function')
    parser.add_argument('--patience', type=int, default=15,
                       help='Early stopping patience')
    
    # Advanced training techniques
    parser.add_argument('--use_mixup', action='store_true', default=True,
                       help='Use mixup augmentation')
    parser.add_argument('--mixup_alpha', type=float, default=0.2,
                       help='Mixup alpha parameter')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                       help='Focal loss gamma parameter')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                       help='Label smoothing parameter')
    
    # Other parameters
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--cpu', action='store_true',
                       help='Force CPU usage')
    parser.add_argument('--use_wandb', action='store_true',
                       help='Use Weights & Biases logging')
    
    args = parser.parse_args()
    
    # Print configuration
    print("\n" + "="*50)
    print("TRAINING CONFIGURATION")
    print("="*50)
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")
    print("="*50 + "\n")
    
    # Start training
    train(args)