#!/usr/bin/env python3
"""
Brain Tumor Detection - Prediction Script
This script provides functionality for making predictions using trained models
"""

import os
import sys
import json
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import cv2
from tqdm import tqdm
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
import lime
from lime import lime_image
import shap

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import project modules
from src.model import get_model
from src.utils import GradCAM, plot_confusion_matrix, calculate_metrics


class BrainTumorPredictor:
    """Main predictor class for brain tumor classification"""
    
    def __init__(self, model_path, classes_path, model_name='efficientnet', 
                 device='cuda', img_size=224, confidence_threshold=0.7):
        """
        Initialize the predictor
        
        Args:
            model_path: Path to trained model checkpoint
            classes_path: Path to class names JSON file
            model_name: Model architecture name
            device: Device to run inference on ('cuda' or 'cpu')
            img_size: Input image size
        """
        self.device = torch.device(device if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        self.img_size = img_size
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        
        # Load class names
        with open(classes_path, 'r') as f:
            self.classes = json.load(f)
        
        print(f"\n{'='*60}")
        print(f"BRAIN TUMOR PREDICTOR INITIALIZED")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        print(f"Model: {model_name}")
        print(f"Classes: {self.classes}")
        print(f"Image size: {img_size}x{img_size}")
        print(f"{'='*60}\n")
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Get target layer for Grad-CAM
        self.target_layer = self._get_target_layer()
    
    def _load_model(self, model_path):
        """Load trained model"""
        try:
            # Create model
            model = get_model(self.model_name, num_classes=len(self.classes), pretrained=False)
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            elif 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model = model.to(self.device)
            model.eval()
            
            print(f"✅ Model loaded successfully from: {model_path}")
            
            # Load epoch and accuracy if available
            if 'epoch' in checkpoint:
                print(f"   Epoch: {checkpoint['epoch']}")
            if 'val_acc' in checkpoint:
                print(f"   Validation Accuracy: {checkpoint['val_acc']:.2f}%")
            
            return model
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            sys.exit(1)
    
    def _get_target_layer(self):
        """Get target layer for Grad-CAM based on model architecture"""
        if hasattr(self.model, 'backbone'):
            if 'efficientnet' in self.model_name.lower():
                return self.model.backbone.blocks[-1][-1]
            elif 'resnet' in self.model_name.lower():
                return self.model.backbone.layer4[-1]
            elif 'densenet' in self.model_name.lower():
                return self.model.backbone.features[-1]
        elif hasattr(self.model, 'conv4'):
            return self.model.conv4[-2]
        else:
            # Default to last convolutional layer
            for module in self.model.modules():
                if isinstance(module, torch.nn.Conv2d):
                    return module
        return None
    
    def preprocess_image(self, image_path):
        """
        Preprocess image for model input
        
        Args:
            image_path: Path to image file or PIL Image
        
        Returns:
            tuple: (preprocessed_tensor, original_image)
        """
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
        else:
            image = image_path.convert('RGB')
        
        # Apply transforms
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        return input_tensor, image
    
    def predict(self, image, return_all=False):
        """
        Make prediction on a single image
        
        Args:
            image: Image path or PIL Image
            return_all: If True, return all probabilities and features
        
        Returns:
            dict: Prediction results
        """
        # Preprocess image
        input_tensor, original_image = self.preprocess_image(image)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1).cpu().numpy().flatten()
            
            # Get features for Grad-CAM if needed
            features = None
            if return_all and hasattr(self.model, 'get_features'):
                features = self.model.get_features(input_tensor)
        results['flagged'] = confidence < self.confidence_threshold
        return results 
        
        # Get prediction
        pred_idx = int(probabilities.argmax())
        pred_class = self.classes[pred_idx]
        confidence = float(probabilities[pred_idx])
        
        # Create results dictionary
        results = {
            'predicted_class': pred_class,
            'predicted_idx': pred_idx,
            'confidence': confidence,
            'probabilities': {cls: float(prob) for cls, prob in zip(self.classes, probabilities)},
            'all_probabilities': probabilities.tolist(),
            'input_tensor': input_tensor,
            'original_image': original_image
        }
        
        if return_all and features is not None:
            results['features'] = features
        
        return results
    
    def predict_batch(self, image_paths, batch_size=32):
        """
        Make predictions on multiple images
        
        Args:
            image_paths: List of image paths
            batch_size: Batch size for inference
        
        Returns:
            list: List of prediction results
        """
        results = []
        
        for i in tqdm(range(0, len(image_paths), batch_size), desc="Processing batches"):
            batch_paths = image_paths[i:i+batch_size]
            batch_images = []
            original_images = []
            
            # Load and preprocess images
            for path in batch_paths:
                input_tensor, original = self.preprocess_image(path)
                batch_images.append(input_tensor)
                original_images.append(original)
            
            # Stack tensors
            batch_tensor = torch.cat(batch_images, dim=0)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probabilities = F.softmax(outputs, dim=1).cpu().numpy()
            
            # Process results
            for j, (path, prob, original) in enumerate(zip(batch_paths, probabilities, original_images)):
                pred_idx = int(prob.argmax())
                results.append({
                    'image_path': path,
                    'filename': os.path.basename(path),
                    'predicted_class': self.classes[pred_idx],
                    'predicted_idx': pred_idx,
                    'confidence': float(prob[pred_idx]),
                    'probabilities': {cls: float(p) for cls, p in zip(self.classes, prob)},
                    'original_image': original
                })
        
        return results
    
    def generate_gradcam(self, image, target_class=None, alpha=0.5):
        """
        Generate Grad-CAM visualization
        
        Args:
            image: Image path or PIL Image
            target_class: Target class index (if None, use predicted class)
            alpha: Transparency of heatmap overlay
        
        Returns:
            tuple: (original_image, heatmap, overlay)
        """
        if self.target_layer is None:
            print("⚠️ Target layer not found for Grad-CAM")
            return None, None, None
        
        # Preprocess image
        input_tensor, original_image = self.preprocess_image(image)
        
        # Create Grad-CAM object
        gradcam = GradCAM(self.model, self.target_layer)
        
        # Generate CAM
        if target_class is None:
            # Use predicted class
            with torch.no_grad():
                outputs = self.model(input_tensor)
                target_class = outputs.argmax(dim=1).item()
        
        cam = gradcam.generate_cam(input_tensor, target_class)
        
        # Resize CAM to original image size
        cam_resized = cv2.resize(cam, original_image.size)
        
        # Create heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay heatmap on original image
        original_np = np.array(original_image)
        overlay = (heatmap * alpha + original_np * (1 - alpha)).astype(np.uint8)
        
        return original_image, heatmap, overlay
    
    def visualize_prediction(self, results, save_path=None, show_gradcam=True):
        """
        Visualize prediction results
        
        Args:
            results: Results dictionary from predict()
            save_path: Path to save visualization
            show_gradcam: Whether to show Grad-CAM
        """
        if show_gradcam:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        else:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            axes = axes.ravel()
        
        # Original image
        axes[0].imshow(results['original_image'])
        axes[0].set_title('Original MRI Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Prediction bar chart
        probs = results['all_probabilities']
        colors = ['#4CAF50' if i == results['predicted_idx'] else '#FFA726' 
                 for i in range(len(self.classes))]
        
        bars = axes[1].barh(self.classes, probs, color=colors)
        axes[1].set_xlabel('Probability', fontsize=12)
        axes[1].set_title('Class Probabilities', fontsize=14, fontweight='bold')
        axes[1].set_xlim([0, 1])
        
        # Add percentage labels
        for bar, prob in zip(bars, probs):
            width = bar.get_width()
            axes[1].text(width + 0.02, bar.get_y() + bar.get_height()/2,
                        f'{prob*100:.1f}%', ha='left', va='center', fontsize=10)
        
        # Confidence gauge
        if show_gradcam:
            # Create a simple gauge chart
            confidence = results['confidence']
            axes[2].pie([confidence, 1-confidence], 
                       colors=['#4CAF50', '#E0E0E0'],
                       labels=[f'{confidence*100:.1f}%', ''],
                       startangle=90, counterclock=False)
            axes[2].set_title(f'Confidence: {results["predicted_class"]}', 
                             fontsize=14, fontweight='bold')
            
            # Grad-CAM
            if self.target_layer is not None:
                _, heatmap, overlay = self.generate_gradcam(results['original_image'])
                
                axes[3].imshow(heatmap)
                axes[3].set_title('Grad-CAM Heatmap', fontsize=14, fontweight='bold')
                axes[3].axis('off')
                
                axes[4].imshow(overlay)
                axes[4].set_title('Overlay', fontsize=14, fontweight='bold')
                axes[4].axis('off')
                
                # Additional info
                axes[5].text(0.1, 0.9, f'Prediction: {results["predicted_class"]}', 
                            transform=axes[5].transAxes, fontsize=12, fontweight='bold')
                axes[5].text(0.1, 0.8, f'Confidence: {confidence*100:.1f}%', 
                            transform=axes[5].transAxes, fontsize=12)
                axes[5].text(0.1, 0.7, f'Model: {self.model_name}', 
                            transform=axes[5].transAxes, fontsize=10)
                axes[5].text(0.1, 0.6, f'Image Size: {self.img_size}x{self.img_size}', 
                            transform=axes[5].transAxes, fontsize=10)
                axes[5].axis('off')
        
        plt.suptitle(f'Prediction: {results["predicted_class"]}\nConfidence: {confidence*100:.1f}%', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Visualization saved to: {save_path}")
        
        plt.show()
    
    def save_results(self, results, output_path):
        """
        Save prediction results to JSON file
        
        Args:
            results: Prediction results (single or list)
            output_path: Path to save results
        """
        if isinstance(results, list):
            # Batch results
            save_data = []
            for r in results:
                save_data.append({
                    'filename': r['filename'],
                    'predicted_class': r['predicted_class'],
                    'confidence': r['confidence'],
                    'probabilities': r['probabilities']
                })
        else:
            # Single result
            save_data = {
                'predicted_class': results['predicted_class'],
                'confidence': results['confidence'],
                'probabilities': results['probabilities'],
                'timestamp': datetime.now().isoformat()
            }
        
        with open(output_path, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"✅ Results saved to: {output_path}")
    
    def export_to_csv(self, results, output_path):
        """
        Export batch results to CSV
        
        Args:
            results: List of prediction results
            output_path: Path to save CSV file
        """
        df_data = []
        for r in results:
            row = {
                'filename': r['filename'],
                'predicted_class': r['predicted_class'],
                'confidence': r['confidence']
            }
            # Add probabilities for each class
            for cls, prob in r['probabilities'].items():
                row[f'prob_{cls}'] = prob
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        df.to_csv(output_path, index=False)
        print(f"✅ Results exported to CSV: {output_path}")
        
    def generate_lime(self, image, save_path=None):
        input_tensor, pil_img = self.preprocess_image(image)
        fig = generate_lime_explanation(
            self.model, input_tensor, pil_img, self.device, self.classes
        )
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        return fig

    def generate_shap(self, image, background_loader=None, save_path=None):
        input_tensor, pil_img = self.preprocess_image(image)
        # For background, use a few random normal images from a validation set
        # We'll pass a precomputed background tensor or create a simple one
        background = torch.zeros((1, 3, self.img_size, self.img_size)).to(self.device)
        fig = generate_shap_explanation(
            self.model, input_tensor, pil_img, self.device, self.classes, background
        )
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        return fig


def main():
    """Main function for command line interface"""
    
    parser = argparse.ArgumentParser(description='Brain Tumor Detection - Prediction Script')
    
    # Required arguments
    parser.add_argument('--image_path', type=str, 
                       help='Path to single image for prediction')
    parser.add_argument('--batch_dir', type=str,
                       help='Directory containing multiple images for batch prediction')
    
    # Model arguments
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--classes_path', type=str, required=True,
                       help='Path to class names JSON file')
    parser.add_argument('--model_name', type=str, default='efficientnet',
                       choices=['efficientnet', 'resnet152', 'densenet', 'cnn', 'ensemble'],
                       help='Model architecture')
    
    # Inference arguments
    parser.add_argument('--img_size', type=int, default=224,
                       help='Input image size')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to run inference on')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for batch prediction')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='predictions',
                       help='Directory to save results')
    parser.add_argument('--save_viz', action='store_true',
                       help='Save visualization')
    parser.add_argument('--save_json', action='store_true',
                       help='Save results as JSON')
    parser.add_argument('--save_csv', action='store_true',
                       help='Save results as CSV (batch mode only)')
    
    # Visualization arguments
    parser.add_argument('--show_gradcam', action='store_true',
                       help='Show Grad-CAM visualization')
    parser.add_argument('--no_display', action='store_true',
                       help='Do not display results (save only)')
    
    # Test time augmentation
    parser.add_argument('--use_tta', action='store_true',
                       help='Use Test Time Augmentation')
    parser.add_argument('--tta_flips', type=int, default=4,
                       help='Number of flips for TTA (2, 4, or 8)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.image_path and not args.batch_dir:
        parser.error("Either --image_path or --batch_dir must be provided")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize predictor
    predictor = BrainTumorPredictor(
        model_path=args.model_path,
        classes_path=args.classes_path,
        model_name=args.model_name,
        device=args.device,
        img_size=args.img_size
    )
    
    # Single image prediction
    if args.image_path:
        print(f"\n🔍 Predicting on single image: {args.image_path}")
        
        # Check if file exists
        if not os.path.exists(args.image_path):
            print(f"❌ Image not found: {args.image_path}")
            return
        
        # Make prediction
        results = predictor.predict(args.image_path)
        
        # Display results
        print(f"\n{'='*60}")
        print(f"PREDICTION RESULTS")
        print(f"{'='*60}")
        print(f"Image: {os.path.basename(args.image_path)}")
        print(f"Predicted Class: {results['predicted_class']}")
        print(f"Confidence: {results['confidence']*100:.2f}%")
        print(f"\nAll Probabilities:")
        for cls, prob in results['probabilities'].items():
            bar = '█' * int(prob * 50)
            print(f"  {cls:12}: {bar:<50} {prob*100:.1f}%")
        print(f"{'='*60}\n")
        
        # Save results
        if args.save_json:
            json_path = os.path.join(args.output_dir, f"{os.path.splitext(os.path.basename(args.image_path))[0]}_results.json")
            predictor.save_results(results, json_path)
        
        # Save visualization
        if args.save_viz:
            viz_path = os.path.join(args.output_dir, f"{os.path.splitext(os.path.basename(args.image_path))[0]}_viz.png")
            predictor.visualize_prediction(results, save_path=viz_path, show_gradcam=args.show_gradcam)
        
        # Display if not suppressed
        if not args.no_display:
            predictor.visualize_prediction(results, show_gradcam=args.show_gradcam)
    
    # Batch prediction
    if args.batch_dir:
        print(f"\n🔍 Batch prediction on directory: {args.batch_dir}")
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_paths = []
        
        for ext in image_extensions:
            image_paths.extend(glob.glob(os.path.join(args.batch_dir, f'*{ext}')))
            image_paths.extend(glob.glob(os.path.join(args.batch_dir, f'*{ext.upper()}')))
        
        if not image_paths:
            print(f"❌ No images found in {args.batch_dir}")
            return
        
        print(f"Found {len(image_paths)} images")
        
        # Make batch predictions
        results = predictor.predict_batch(image_paths, batch_size=args.batch_size)
        
        # Display summary
        print(f"\n{'='*60}")
        print(f"BATCH PREDICTION SUMMARY")
        print(f"{'='*60}")
        
        # Count predictions by class
        class_counts = {}
        for r in results:
            class_counts[r['predicted_class']] = class_counts.get(r['predicted_class'], 0) + 1
        
        print("\nPredictions by class:")
        for cls in predictor.classes:
            count = class_counts.get(cls, 0)
            percentage = (count / len(results)) * 100
            print(f"  {cls:12}: {count:3d} images ({percentage:.1f}%)")
        
        print(f"\nAverage confidence: {np.mean([r['confidence'] for r in results])*100:.2f}%")
        print(f"{'='*60}\n")
        
        # Display first few results
        print("First 5 predictions:")
        for i, r in enumerate(results[:5]):
            print(f"  {i+1}. {r['filename']:30} -> {r['predicted_class']:12} (conf: {r['confidence']*100:.1f}%)")
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if args.save_json:
            json_path = os.path.join(args.output_dir, f"batch_predictions_{timestamp}.json")
            predictor.save_results(results, json_path)
        
        if args.save_csv:
            csv_path = os.path.join(args.output_dir, f"batch_predictions_{timestamp}.csv")
            predictor.export_to_csv(results, csv_path)
        
        # Save visualizations for first few images
        if args.save_viz:
            viz_dir = os.path.join(args.output_dir, f"visualizations_{timestamp}")
            os.makedirs(viz_dir, exist_ok=True)
            
            for r in results[:min(10, len(results))]:
                viz_path = os.path.join(viz_dir, f"{os.path.splitext(r['filename'])[0]}_viz.png")
                predictor.visualize_prediction(r, save_path=viz_path, show_gradcam=args.show_gradcam)
            
            print(f"✅ Visualizations saved to: {viz_dir}")


if __name__ == "__main__":
    import glob
    main()