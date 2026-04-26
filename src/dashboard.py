import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

def compute_metrics(model, dataloader, device, class_names):
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    
    probs = np.vstack(all_probs)
    labels = np.hstack(all_labels)
    preds = np.argmax(probs, axis=1)
    
    # Per-class ROC/AUC
    fpr = {}
    tpr = {}
    roc_auc = {}
    for i, cls in enumerate(class_names):
        fpr[cls], tpr[cls], _ = roc_curve(labels == i, probs[:, i])
        roc_auc[cls] = auc(fpr[cls], tpr[cls])
    
    # Sensitivity = recall per class
    cm = confusion_matrix(labels, preds)
    sensitivity = np.diag(cm) / cm.sum(axis=1)
    specificity = []
    for i in range(len(class_names)):
        tn = np.sum(np.delete(np.delete(cm, i, axis=0), i, axis=1))
        fp = np.sum(cm[:, i]) - cm[i, i]
        specificity.append(tn / (tn + fp) if (tn+fp) > 0 else 0)
    
    return {
        'probs': probs, 'labels': labels, 'preds': preds,
        'fpr': fpr, 'tpr': tpr, 'roc_auc': roc_auc,
        'sensitivity': sensitivity, 'specificity': specificity,
        'confusion_matrix': cm
    }

def plot_roc_curves(metrics, class_names):
    fig = go.Figure()
    for cls in class_names:
        fig.add_trace(go.Scatter(
            x=metrics['fpr'][cls], y=metrics['tpr'][cls],
            name=f"{cls} (AUC={metrics['roc_auc'][cls]:.3f})",
            mode='lines'
        ))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', 
                             line=dict(dash='dash'), name='Random'))
    fig.update_layout(title='ROC Curves per Class', xaxis_title='False Positive Rate',
                      yaxis_title='True Positive Rate')
    return fig

def plot_metrics_table(metrics, class_names):
    df = pd.DataFrame({
        'Class': class_names,
        'Sensitivity (Recall)': metrics['sensitivity'],
        'Specificity': metrics['specificity'],
        'AUC': [metrics['roc_auc'][c] for c in class_names]
    })
    fig = go.Figure(data=[go.Table(
        header=dict(values=list(df.columns), fill_color='paleturquoise', align='left'),
        cells=dict(values=[df[c] for c in df.columns], fill_color='lavender', align='left'))
    ])
    return fig 