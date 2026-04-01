<<<<<<< HEAD
# OncoVision-AI
AI-powered breast cancer detection system using U-Net segmentation and CNN classification with Grad-CAM visualization.
=======
# OncoVision AI - Breast Cancer Segmentation & Analysis Platform

An advanced web application for breast cancer detection using deep learning models trained on the Kaggle Breast Ultrasound Images Dataset. Features real-time image segmentation, tumor classification, and personalized treatment recommendations.

## 🌟 Features

### AI/ML Capabilities
- **U-Net Segmentation Model**: Precise tumor boundary detection
- **CNN Classification Model**: Multi-class cancer type prediction (Benign, Malignant, Normal)
- **Real-time Analysis**: Fast inference on uploaded ultrasound images
- **Confidence Scoring**: Probability distributions for each prediction

### Medical Intelligence
- **Treatment Recommendations**: Personalized based on diagnosis
- **Medication Guidance**: Evidence-based pharmaceutical options
- **Lifestyle Advice**: Diet and exercise recommendations
- **Follow-up Care**: Scheduling and monitoring guidelines

### User Interface
- **Modern Design**: Professional medical aesthetic with smooth animations
- **Interactive Results**: Multiple visualization modes for segmentation
- **Responsive Layout**: Works on desktop, tablet, and mobile devices
- **Intuitive Workflow**: Simple upload → analyze → review process

## 📊 Dataset

This project uses the **Breast Ultrasound Images Dataset** from Kaggle:
- **Source**: https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset
- **Size**: 780 images with ground truth masks
- **Classes**: Benign (437), Malignant (210), Normal (133)
- **Format**: PNG images with corresponding segmentation masks

### Dataset Structure
```
Dataset_BUSI_with_GT/
├── benign/
│   ├── images/
│   └── masks/
├── malignant/
│   ├── images/
│   └── masks/
└── normal/
    ├── images/
    └── masks/
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 8GB+ RAM recommended for training
- GPU (optional but recommended for faster training)

### Step 1: Clone or Download Project Files

Ensure you have all the following files:
- `breast_cancer_segmentation.py` - ML training script
- `app.py` - Flask API backend
- `index.html` - Web interface
- `requirements.txt` - Python dependencies

### Step 2: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download the Dataset

1. Go to https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset
2. Download the dataset (requires Kaggle account)
3. Extract to a folder named `Dataset_BUSI_with_GT` in the project directory

Your project structure should look like:
```
project/
├── Dataset_BUSI_with_GT/
│   ├── benign/
│   ├── malignant/
│   └── normal/
├── breast_cancer_segmentation.py
├── app.py
├── index.html
└── requirements.txt
```

## 🧠 Training the Models

### Train Both Models

Run the training script to train both the segmentation and classification models:

```bash
python breast_cancer_segmentation.py
```

**Training Parameters:**
- **Segmentation Model**:
  - Architecture: U-Net
  - Input size: 256x256 grayscale
  - Loss: Dice Loss
  - Metrics: Dice Coefficient, Accuracy
  - Epochs: 50 (with early stopping)
  - Batch size: 16

- **Classification Model**:
  - Architecture: CNN
  - Input size: 256x256 grayscale
  - Loss: Sparse Categorical Crossentropy
  - Metrics: Accuracy
  - Epochs: 50 (with early stopping)
  - Batch size: 32

**Output Files:**
- `best_segmentation_model.h5` - Trained segmentation model
- `best_classifier_model.h5` - Trained classification model
- `training_history.png` - Training curves visualization

**Expected Training Time:**
- CPU: 2-4 hours
- GPU (CUDA): 20-40 minutes

### Model Performance

After training, you should see metrics similar to:

**Segmentation Model:**
- Validation Dice Coefficient: ~0.85-0.92
- Validation Accuracy: ~0.88-0.94

**Classification Model:**
- Validation Accuracy: ~0.85-0.92
- Per-class F1 scores: 0.80-0.95

## 🖥️ Running the Application

### Step 1: Start the Backend API

Make sure your trained models (`breast_cancer_seg_model.h5` and `breast_cancer_classifier.h5`) are in the same directory as `app.py`.

```bash
python app.py
```

You should see:
```
Loading models...
✓ Segmentation model loaded
✓ Classification model loaded

============================================================
Breast Cancer Analysis API Server
============================================================

Endpoints:
  GET  /api/health              - Health check
  POST /api/predict             - Analyze breast ultrasound image
  GET  /api/treatment-info/<condition> - Get treatment details

Server starting on http://localhost:5000
============================================================
```

### Step 2: Open the Web Interface

Open `index.html` in a modern web browser:
- Chrome (recommended)
- Firefox
- Safari
- Edge

**Note**: Due to CORS restrictions, you may need to use a local web server:

```bash
# Option 1: Python's built-in server
python -m http.server 8000

# Then visit: http://localhost:8000
```

## 📱 Using the Application

### 1. Upload Image
- Click the upload zone or drag and drop an ultrasound image
- Supported formats: PNG, JPG, JPEG
- Image will be automatically preprocessed

### 2. Analyze
- Click the "🔍 Analyze Image" button
- Wait for AI processing (typically 2-5 seconds)
- View results in real-time

### 3. Review Results

**Classification Results:**
- Predicted class (Benign/Malignant/Normal)
- Confidence percentage
- Probability distribution across all classes

**Segmentation Results:**
- Tumor segmentation mask
- Overlay visualization on original image
- Tumor area calculation (pixels and percentage)

**Treatment Recommendations:**
- Personalized treatment options
- Medication suggestions
- Lifestyle and dietary advice
- Follow-up care guidelines

### 4. Explore Recommendations

Use the tabs to view:
- **Treatments**: Medical procedures and interventions
- **Medications**: Pharmaceutical options and purposes
- **Lifestyle**: Daily habits and activities
- **Diet**: Nutritional recommendations

## 🔌 API Documentation

### Health Check
```http
GET /api/health
```

**Response:**
```json
{
  "status": "healthy",
  "segmentation_model": true,
  "classification_model": true
}
```

### Predict
```http
POST /api/predict
Content-Type: application/json

{
  "image": "data:image/png;base64,iVBORw0KG..."
}
```

**Response:**
```json
{
  "classification": {
    "predicted_class": "Malignant",
    "confidence": 0.94,
    "probabilities": {
      "Benign": 0.03,
      "Malignant": 0.94,
      "Normal": 0.03
    }
  },
  "segmentation": {
    "mask": "data:image/png;base64,...",
    "overlay": "data:image/png;base64,...",
    "tumor_area_pixels": 5234,
    "tumor_percentage": 7.89
  },
  "recommendations": {
    "severity": "High",
    "description": "...",
    "treatments": [...],
    "medications": [...],
    "lifestyle": [...],
    "diet": [...],
    "follow_up": "..."
  }
}
```

### Get Treatment Info
```http
GET /api/treatment-info/<condition>
```

Conditions: `Benign`, `Malignant`, `Normal`

## 🎨 Design Features

The web interface features a sophisticated medical-grade design:

- **Color Scheme**: Deep ocean blues with cyan accents for a medical/technical feel
- **Typography**: Anybody for headings (modern, dynamic), DM Sans for body (professional, readable)
- **Animations**: Smooth transitions and micro-interactions
- **Responsive**: Adapts to all screen sizes
- **Accessibility**: High contrast ratios and clear visual hierarchy

## ⚠️ Important Notes

### Medical Disclaimer
This application is for **EDUCATIONAL AND RESEARCH PURPOSES ONLY**. It is NOT intended for:
- Clinical diagnosis
- Treatment decisions
- Replacing professional medical advice
- Unsupervised medical use

**Always consult qualified healthcare professionals for medical decisions.**

### Model Limitations
- Trained on specific ultrasound image types
- Performance may vary with different imaging equipment
- Not validated for clinical use
- Requires diverse training data for generalization

### Data Privacy
- All processing happens locally
- No data is stored or transmitted to external servers
- Images are processed in-memory and discarded after analysis

## 🛠️ Troubleshooting

### Models Not Loading
**Error**: "Segmentation model not found"

**Solution**:
1. Ensure you've run `python breast_cancer_segmentation.py` first
2. Check that `.h5` files are in the same directory as `app.py`
3. Verify file names match exactly

### CORS Errors
**Error**: "Access to fetch blocked by CORS policy"

**Solution**:
1. Use a local web server (see Running the Application)
2. Or open index.html from `http://localhost:8000` instead of `file://`

### Low Accuracy
**Issue**: Model predictions seem inaccurate

**Solution**:
1. Ensure you trained on the complete dataset
2. Check for data imbalance - may need class weights
3. Try training for more epochs
4. Verify images are preprocessed correctly

### Backend Connection Failed
**Error**: Cannot connect to API

**Solution**:
1. Verify Flask server is running on port 5000
2. Check firewall settings
3. Ensure correct API_URL in index.html
4. Look for error messages in Flask terminal

## 📈 Model Architecture Details

### U-Net Segmentation
```
Encoder:
  Conv2D(64) → Conv2D(64) → MaxPool
  Conv2D(128) → Conv2D(128) → MaxPool
  Conv2D(256) → Conv2D(256) → MaxPool
  Conv2D(512) → Conv2D(512) → MaxPool

Bottleneck:
  Conv2D(1024) → Conv2D(1024)

Decoder:
  UpConv + Skip + Conv2D(512) → Conv2D(512)
  UpConv + Skip + Conv2D(256) → Conv2D(256)
  UpConv + Skip + Conv2D(128) → Conv2D(128)
  UpConv + Skip + Conv2D(64) → Conv2D(64)
  
Output:
  Conv2D(1, sigmoid)
```

### CNN Classifier
```
Input (256x256x1)
  ↓
Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
Conv2D(256) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
GlobalAveragePooling
  ↓
Dense(256) → Dropout(0.5)
  ↓
Dense(128) → Dropout(0.5)
  ↓
Dense(3, softmax)
```

## 🔄 Future Enhancements

Potential improvements:
- [ ] Multi-task learning (joint segmentation + classification)
- [ ] Attention mechanisms for better feature extraction
- [ ] Data augmentation for improved generalization
- [ ] Ensemble models for higher accuracy
- [ ] Real-time webcam support
- [ ] Batch processing for multiple images
- [ ] Export reports to PDF
- [ ] Integration with PACS systems
- [ ] Explainability features (Grad-CAM, LIME)

## 📚 References

1. **Dataset**: Al-Dhabyani et al. (2020) "Dataset of breast ultrasound images" Data in Brief
2. **U-Net**: Ronneberger et al. (2015) "U-Net: Convolutional Networks for Biomedical Image Segmentation"
3. **Medical AI**: Topol, E. (2019) "Deep Medicine: How AI Can Make Healthcare Human Again"

## 📄 License

This project is for educational purposes. Please ensure compliance with:
- Dataset license terms from Kaggle
- TensorFlow and other library licenses
- Medical device regulations if adapting for clinical use

## 🤝 Contributing

This is an educational project. Suggestions for improvements:
- Open issues for bugs or feature requests
- Fork and submit pull requests
- Share your training results and model improvements

## 📧 Support

For questions or issues:
1. Check the Troubleshooting section
2. Review TensorFlow documentation
3. Consult Kaggle dataset discussion forums

---

**Built with ❤️ for medical AI education and research**

**Remember**: This tool supports medical professionals but never replaces them.
>>>>>>> 6e34ba53 (Initial commit - OncoVision AI)
