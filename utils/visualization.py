"""
Visualization Utilities for Medical Image Analysis
Generates comparison plots, histograms, and heatmaps
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_image(img, output_path):
    """Save an image to disk (handles both grayscale and color)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, img)


def save_comparison_plot(images_dict, output_path, title="Image Processing Results", cols=3):
    """
    Save a side-by-side comparison plot of multiple images.
    images_dict: {'label': image_array, ...}
    """
    n = len(images_dict)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    fig.suptitle(title, fontsize=16, fontweight='bold', color='#e0e0e0')
    fig.patch.set_facecolor('#1a1a2e')

    if rows == 1:
        axes = [axes] if cols == 1 else list(axes)
    else:
        axes = [ax for row in axes for ax in row]

    for i, (label, img) in enumerate(images_dict.items()):
        ax = axes[i]
        if len(img.shape) == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap='gray')
        ax.set_title(label, fontsize=11, color='#00d4ff', fontweight='bold')
        ax.axis('off')
        ax.set_facecolor('#16213e')

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
        axes[j].set_facecolor('#1a1a2e')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()


def save_histogram_plot(img, output_path, title="Intensity Histogram"):
    """Save intensity histogram of an image."""
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')

    hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
    ax.fill_between(range(256), hist, alpha=0.7, color='#00d4ff')
    ax.plot(hist, color='#00d4ff', linewidth=1)
    ax.set_title(title, fontsize=14, color='#e0e0e0', fontweight='bold')
    ax.set_xlabel('Pixel Intensity', color='#b0b0b0')
    ax.set_ylabel('Frequency', color='#b0b0b0')
    ax.tick_params(colors='#b0b0b0')
    for spine in ax.spines.values():
        spine.set_color('#333')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()


def save_feature_radar_chart(features, output_path, title="Feature Analysis"):
    """Save a radar chart of normalized features."""
    # Select key features for radar
    keys = [k for k in features.keys() if isinstance(features[k], (int, float)) and not np.isnan(features[k])]
    if len(keys) > 12:
        keys = keys[:12]

    values = [features[k] for k in keys]
    labels = [k.replace('_', '\n') for k in keys]

    # Normalize
    max_val = max(abs(v) for v in values) if values else 1
    values_norm = [v / max_val for v in values]

    # Radar chart
    n = len(keys)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    values_norm.append(values_norm[0])
    angles.append(angles[0])

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')

    ax.fill(angles, values_norm, color='#00d4ff', alpha=0.25)
    ax.plot(angles, values_norm, color='#00d4ff', linewidth=2)
    ax.scatter(angles[:-1], values_norm[:-1], color='#ff6b6b', zorder=5, s=40)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=7, color='#b0b0b0')
    ax.set_title(title, fontsize=14, color='#e0e0e0', fontweight='bold', pad=20)
    ax.tick_params(colors='#b0b0b0')
    ax.grid(color='#333')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()


def generate_heatmap_overlay(img_gray, output_path, title="Analysis Heatmap"):
    """Generate a pseudo-heatmap overlay showing areas of interest."""
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_gray)

    # Create heatmap
    heatmap = cv2.applyColorMap(enhanced, cv2.COLORMAP_JET)

    # If original is grayscale, convert to color
    original_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    # Blend
    overlay = cv2.addWeighted(original_color, 0.5, heatmap, 0.5, 0)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, overlay)
    return overlay
