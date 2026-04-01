# 🚀 Quick Start Guide

Get OncoVision AI running in 5 minutes!

## Prerequisites Check

Before starting, ensure you have:
- [ ] Python 3.8+ installed (`python --version`)
- [ ] pip installed (`pip --version`)
- [ ] At least 8GB RAM
- [ ] Modern web browser (Chrome, Firefox, Safari, or Edge)

## 5-Minute Setup

### Step 1: Install Dependencies (2 minutes)

```bash
pip install -r requirements.txt
```

### Step 2: Download Dataset (1 minute)

1. Visit: https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset
2. Click "Download" (requires free Kaggle account)
3. Extract ZIP to create `Dataset_BUSI_with_GT` folder in this directory

### Step 3: Train Models (Variable time)

**Option A: Full Training (Recommended for best accuracy)**
```bash
python breast_cancer_segmentation.py
```
- Time: 20-40 min (GPU) or 2-4 hours (CPU)
- Output: `breast_cancer_seg_model.h5` and `breast_cancer_classifier.h5`

**Option B: Quick Test (Use pre-trained models if available)**
- If you have pre-trained models, place them in this directory
- Skip to Step 4

### Step 4: Start Backend (30 seconds)

```bash
python app.py
```

Wait for:
```
✓ Segmentation model loaded
✓ Classification model loaded
Server starting on http://localhost:5000
```

### Step 5: Open Frontend (30 seconds)

**Method 1: Direct Open**
- Double-click `index.html`
- If images don't load, use Method 2

**Method 2: Local Server (Recommended)**

Open a NEW terminal window:
```bash
python -m http.server 8000
```

Then visit: http://localhost:8000

## ✅ Verify Everything Works

1. **Backend Check**
   - Visit: http://localhost:5000/api/health
   - Should see: `{"status": "healthy", ...}`

2. **Frontend Check**
   - Open the web interface
   - Should see "OncoVision AI" header
   - Upload zone should be interactive

3. **Full Test**
   - Upload a sample ultrasound image
   - Click "🔍 Analyze Image"
   - See results within 2-5 seconds

## 🎯 Your First Analysis

1. **Find a Test Image**
   - Use an image from `Dataset_BUSI_with_GT/benign/images/`
   - Or download sample ultrasound images online

2. **Upload & Analyze**
   - Click upload zone
   - Select image file
   - Click "Analyze Image"

3. **Explore Results**
   - View classification (Benign/Malignant/Normal)
   - See tumor segmentation overlay
   - Read treatment recommendations
   - Check lifestyle advice

## 🐛 Quick Troubleshooting

### "Module not found" error
```bash
pip install --upgrade -r requirements.txt
```

### "Model not found" error
- Ensure Step 3 completed successfully
- Check for `.h5` files in directory
- Verify file names match exactly

### Backend won't start
- Check if port 5000 is in use
- Try a different port: `flask run --port 5001`
- Update API_URL in index.html to match

### Frontend shows errors
- Use local server (Method 2 above)
- Check browser console for details
- Ensure backend is running first

### Predictions seem wrong
- Verify complete dataset download
- Check training completed without errors
- Try training for more epochs

## 📊 What to Expect

### Training Metrics (After 50 epochs)
- **Segmentation**: Dice ~0.85-0.92
- **Classification**: Accuracy ~0.85-0.92

### Inference Speed
- **CPU**: 2-5 seconds per image
- **GPU**: 0.5-1 second per image

### Memory Usage
- **Training**: 4-6 GB RAM
- **Inference**: 1-2 GB RAM

## 🎓 Next Steps

Once everything is working:

1. **Test Multiple Images**
   - Try different cancer types
   - Compare predictions with ground truth
   - Note confidence scores

2. **Understand Results**
   - Read treatment recommendations
   - Compare across different classes
   - Learn about medical terminology

3. **Experiment**
   - Adjust training parameters
   - Try data augmentation
   - Experiment with model architecture

4. **Read Full Documentation**
   - Check `README.md` for complete details
   - Explore API endpoints
   - Learn about model architecture

## 💡 Pro Tips

- **Faster Training**: Use Google Colab with free GPU
- **Better Results**: Train longer or use transfer learning
- **Production Use**: Add input validation and error handling
- **Scaling**: Implement batch processing and caching

## 🆘 Still Having Issues?

1. Check the full README.md
2. Review error messages carefully
3. Verify all prerequisites are met
4. Make sure you're following steps in order

## 🎉 Success!

If you see analysis results, congratulations! You've successfully:
- ✅ Installed dependencies
- ✅ Downloaded dataset  
- ✅ Trained AI models
- ✅ Started the backend
- ✅ Opened the frontend
- ✅ Ran your first analysis

Now explore the platform and learn about AI-powered medical diagnostics!

---

**Need Help?** Check README.md for detailed troubleshooting and documentation.
