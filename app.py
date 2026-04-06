"""
Flask Web Application for Medical Image Analysis
Provides upload UI, analysis pipeline, and downloadable reports
"""

import os
import sys
import uuid
import json
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, send_file, flash, jsonify

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing.preprocess import preprocess_pipeline
from segmentation.segment import segment_pipeline
from models.feature_extractor import extract_all_features
from models.classifier import load_trained_model, predict_chest_xray, predict_brain_mri
from utils.visualization import (
    save_image, save_comparison_plot, save_histogram_plot,
    save_feature_radar_chart, generate_heatmap_overlay
)
from utils.report_generator import create_medical_report

import cv2
import numpy as np

app = Flask(__name__)
app.secret_key = 'medical-image-analysis-2024'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
REPORTS_FOLDER = os.path.join(BASE_DIR, 'static', 'reports')
MODELS_DIR = os.path.join(BASE_DIR, 'models', 'pretrained')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tif', 'tiff', 'bmp', 'dcm'}

# Global model references
chest_model = None
brain_model = None


def load_models():
    """Load trained models on startup."""
    global chest_model, brain_model

    chest_path = os.path.join(MODELS_DIR, 'chest_xray_model.pth')
    brain_path = os.path.join(MODELS_DIR, 'brain_mri_model.pth')

    if os.path.exists(chest_path):
        try:
            chest_model = load_trained_model(chest_path, model_type='chest')
            print(f"  ✅ Loaded Chest X-ray model from {chest_path}")
        except Exception as e:
            print(f"  ⚠️ Failed to load Chest X-ray model: {e}")

    if os.path.exists(brain_path):
        try:
            brain_model = load_trained_model(brain_path, model_type='brain')
            print(f"  ✅ Loaded Brain MRI model from {brain_path}")
        except Exception as e:
            print(f"  ⚠️ Failed to load Brain MRI model: {e}")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Main upload page."""
    # Check which models are available
    models_status = {
        'chest_xray': os.path.exists(os.path.join(MODELS_DIR, 'chest_xray_model.pth')),
        'brain_mri': os.path.exists(os.path.join(MODELS_DIR, 'brain_mri_model.pth')),
    }
    return render_template('index.html', models_status=models_status)


@app.route('/analyze', methods=['POST'])
def analyze():
    """Process uploaded image through the analysis pipeline."""
    if 'image' not in request.files:
        flash('No image file uploaded', 'error')
        return redirect(url_for('index'))

    file = request.files['image']
    scan_type = request.form.get('scan_type', 'chest_xray')

    if file.filename == '':
        flash('No file selected', 'error')
        return redirect(url_for('index'))

    if not allowed_file(file.filename):
        flash('Invalid file type. Allowed: PNG, JPG, JPEG, TIF, TIFF, BMP', 'error')
        return redirect(url_for('index'))

    # Generate unique session ID
    session_id = str(uuid.uuid4())[:8]
    session_dir = os.path.join(UPLOAD_FOLDER, session_id)
    os.makedirs(session_dir, exist_ok=True)

    # Save uploaded file
    ext = file.filename.rsplit('.', 1)[1].lower()
    original_filename = f"original.{ext}"
    original_path = os.path.join(session_dir, original_filename)
    file.save(original_path)

    try:
        # ===== 1. PREPROCESSING =====
        is_tif = ext in ('tif', 'tiff')
        preprocess_results = preprocess_pipeline(original_path, is_tif=is_tif)

        # Save preprocessed images
        saved_images = {}
        for name, img in preprocess_results.items():
            if name == 'original':
                out_path = os.path.join(session_dir, 'original_display.png')
                if len(img.shape) == 3:
                    save_image(img, out_path)
                else:
                    save_image(img, out_path)
                saved_images['original'] = f'uploads/{session_id}/original_display.png'
            elif isinstance(img, np.ndarray):
                out_path = os.path.join(session_dir, f'{name}.png')
                save_image(img, out_path)
                saved_images[name] = f'uploads/{session_id}/{name}.png'

        # Preprocessing comparison plot
        preprocess_plot_images = {
            'Original': preprocess_results['grayscale'],
            'Gaussian Blur': preprocess_results['gaussian_blur'],
            'CLAHE Enhanced': preprocess_results['clahe'],
            'Sharpened': preprocess_results['sharpened'],
        }
        preprocess_plot_path = os.path.join(session_dir, 'preprocessing_comparison.png')
        save_comparison_plot(preprocess_plot_images, preprocess_plot_path, "Preprocessing Results")
        saved_images['preprocessing_comparison'] = f'uploads/{session_id}/preprocessing_comparison.png'

        # ===== 2. SEGMENTATION =====
        img_gray = preprocess_results['clahe']  # Use CLAHE-enhanced for segmentation
        img_color = preprocess_results['original']
        if len(img_color.shape) == 2:
            img_color = cv2.cvtColor(img_color, cv2.COLOR_GRAY2BGR)

        seg_results = segment_pipeline(img_gray, img_color)

        # Save segmentation images
        for name, img in seg_results.items():
            if isinstance(img, np.ndarray):
                out_path = os.path.join(session_dir, f'seg_{name}.png')
                save_image(img, out_path)
                saved_images[f'seg_{name}'] = f'uploads/{session_id}/seg_{name}.png'

        # Segmentation comparison plot
        seg_plot_images = {}
        for name in ['otsu_threshold', 'adaptive_threshold', 'canny_edges', 'morphological', 'roi_annotated']:
            if name in seg_results and isinstance(seg_results[name], np.ndarray):
                label = name.replace('_', ' ').title()
                seg_plot_images[label] = seg_results[name]

        if seg_plot_images:
            seg_plot_path = os.path.join(session_dir, 'segmentation_comparison.png')
            save_comparison_plot(seg_plot_images, seg_plot_path, "Segmentation Results")
            saved_images['segmentation_comparison'] = f'uploads/{session_id}/segmentation_comparison.png'

        # ===== 3. FEATURE EXTRACTION =====
        features = extract_all_features(img_gray)

        # Histogram
        histogram_path = os.path.join(session_dir, 'histogram.png')
        save_histogram_plot(img_gray, histogram_path, "Pixel Intensity Distribution")
        saved_images['histogram'] = f'uploads/{session_id}/histogram.png'

        # Feature radar chart
        radar_path = os.path.join(session_dir, 'feature_radar.png')
        save_feature_radar_chart(features, radar_path, "Feature Analysis")
        saved_images['feature_radar'] = f'uploads/{session_id}/feature_radar.png'

        # ===== 4. HEATMAP =====
        heatmap_path = os.path.join(session_dir, 'heatmap.png')
        generate_heatmap_overlay(img_gray, heatmap_path)
        saved_images['heatmap'] = f'uploads/{session_id}/heatmap.png'

        # ===== 5. CLASSIFICATION =====
        prediction = None
        global chest_model, brain_model

        if scan_type == 'chest_xray' and chest_model is not None:
            prediction = predict_chest_xray(chest_model, original_path)
        elif scan_type == 'brain_mri' and brain_model is not None:
            prediction = predict_brain_mri(brain_model, original_path)

        # If no model, generate analysis-based prediction
        if prediction is None:
            prediction = generate_analysis_based_prediction(features, seg_results, scan_type)

        # ROI info
        roi_info = seg_results.get('roi_info', None)

        # ===== 6. GENERATE PDF REPORT =====
        report_filename = f"Medical_Report_{scan_type}_{session_id}.pdf"
        report_path = os.path.join(REPORTS_FOLDER, report_filename)

        create_medical_report(
            output_path=report_path,
            scan_type=scan_type,
            original_image_path=os.path.join(session_dir, 'original_display.png'),
            enhanced_image_path=os.path.join(session_dir, 'clahe.png'),
            segmented_image_path=os.path.join(session_dir, 'seg_roi_annotated.png'),
            heatmap_image_path=os.path.join(session_dir, 'heatmap.png'),
            histogram_image_path=os.path.join(session_dir, 'histogram.png'),
            features=features,
            prediction=prediction,
            roi_info=roi_info,
        )
        saved_images['report'] = report_filename

        # ===== RENDER RESULTS =====
        return render_template(
            'results.html',
            scan_type=scan_type,
            images=saved_images,
            features=features,
            prediction=prediction,
            roi_info=roi_info,
            session_id=session_id,
            report_filename=report_filename,
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        flash(f'Error processing image: {str(e)}', 'error')
        return redirect(url_for('index'))


def generate_analysis_based_prediction(features, seg_results, scan_type):
    """
    Generate a prediction based on image analysis when no trained model is available.
    Uses heuristics on extracted features.
    """
    # Analyze intensity features for anomaly indicators
    intensity_std = features.get('intensity_std', 0)
    intensity_entropy = features.get('intensity_entropy', 0)
    shape_area = features.get('shape_area', 0)
    glcm_contrast = features.get('glcm_contrast_mean', 0)
    roi_info = seg_results.get('roi_info', None)

    # Simple heuristic scoring
    anomaly_score = 0

    # High contrast regions may indicate abnormalities
    if glcm_contrast > 100:
        anomaly_score += 0.2
    if intensity_std > 60:
        anomaly_score += 0.15
    if intensity_entropy > 6.5:
        anomaly_score += 0.1

    # Large ROI relative to image may indicate abnormality
    if roi_info and roi_info.get('area', 0) > 5000:
        anomaly_score += 0.15

    # Ensure score is between 0 and 1
    anomaly_score = min(anomaly_score, 0.85)
    normal_score = 1.0 - anomaly_score

    if scan_type == 'chest_xray':
        if anomaly_score > 0.4:
            return {
                'class': 'PNEUMONIA (Analysis-based)',
                'confidence': anomaly_score,
                'probabilities': {'NORMAL': normal_score, 'PNEUMONIA': anomaly_score},
                'note': 'Prediction based on image analysis heuristics. Train the model for ML-based predictions.'
            }
        else:
            return {
                'class': 'NORMAL (Analysis-based)',
                'confidence': normal_score,
                'probabilities': {'NORMAL': normal_score, 'PNEUMONIA': anomaly_score},
                'note': 'Prediction based on image analysis heuristics. Train the model for ML-based predictions.'
            }
    else:
        if anomaly_score > 0.4:
            return {
                'class': 'ABNORMAL - Potential Anomaly Detected (Analysis-based)',
                'confidence': anomaly_score,
                'probabilities': {'NORMAL': normal_score, 'ABNORMAL': anomaly_score},
                'note': 'Prediction based on image analysis heuristics. Train the model for ML-based predictions.'
            }
        else:
            return {
                'class': 'NORMAL (Analysis-based)',
                'confidence': normal_score,
                'probabilities': {'NORMAL': normal_score, 'ABNORMAL': anomaly_score},
                'note': 'Prediction based on image analysis heuristics. Train the model for ML-based predictions.'
            }


@app.route('/download_report/<filename>')
def download_report(filename):
    """Download generated PDF report."""
    report_path = os.path.join(REPORTS_FOLDER, filename)
    if os.path.exists(report_path):
        return send_file(report_path, as_attachment=True, download_name=filename)
    flash('Report not found', 'error')
    return redirect(url_for('index'))


@app.route('/api/models_status')
def models_status():
    """API endpoint to check model training status."""
    return jsonify({
        'chest_xray': os.path.exists(os.path.join(MODELS_DIR, 'chest_xray_model.pth')),
        'brain_mri': os.path.exists(os.path.join(MODELS_DIR, 'brain_mri_model.pth')),
    })


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  🏥 Medical Image Analysis System")
    print("=" * 60)
    print("  Loading models...")
    load_models()
    print("  Starting server on http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
