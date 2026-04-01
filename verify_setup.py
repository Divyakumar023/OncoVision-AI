"""
Setup Verification Script for OncoVision AI
Run this script to verify your environment is properly configured
"""

import sys
import os

def print_header(text):
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)

def print_status(check, status, message=""):
    symbol = "✓" if status else "✗"
    color = "\033[92m" if status else "\033[91m"
    reset = "\033[0m"
    print(f"{color}{symbol}{reset} {check}: {message}")

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    required = (3, 8)
    status = version >= required
    message = f"Python {version.major}.{version.minor}.{version.micro}"
    if not status:
        message += f" (Required: {required[0]}.{required[1]}+)"
    return status, message

def check_package(package_name):
    """Check if a Python package is installed"""
    try:
        __import__(package_name)
        return True, f"{package_name} installed"
    except ImportError:
        return False, f"{package_name} NOT installed"

def check_file_exists(filepath):
    """Check if a file exists"""
    exists = os.path.exists(filepath)
    message = f"Found: {filepath}" if exists else f"Missing: {filepath}"
    return exists, message

def check_dataset():
    """Check if dataset is downloaded"""
    dataset_path = "Dataset_BUSI_with_GT"
    if not os.path.exists(dataset_path):
        return False, "Dataset not found. Please download from Kaggle."
    
    # Check subdirectories
    required_dirs = ['benign/images', 'benign/masks', 
                     'malignant/images', 'malignant/masks',
                     'normal/images', 'normal/masks']
    
    missing = []
    for subdir in required_dirs:
        if not os.path.exists(os.path.join(dataset_path, subdir)):
            missing.append(subdir)
    
    if missing:
        return False, f"Missing directories: {', '.join(missing)}"
    
    # Count images
    benign_count = len([f for f in os.listdir(os.path.join(dataset_path, 'benign/images')) if f.endswith('.png')])
    malignant_count = len([f for f in os.listdir(os.path.join(dataset_path, 'malignant/images')) if f.endswith('.png')])
    normal_count = len([f for f in os.listdir(os.path.join(dataset_path, 'normal/images')) if f.endswith('.png')])
    
    total = benign_count + malignant_count + normal_count
    
    return True, f"Dataset found: {total} images (B:{benign_count}, M:{malignant_count}, N:{normal_count})"

def main():
    print_header("OncoVision AI - Environment Verification")
    
    all_passed = True
    
    # Python version
    print("\n📋 System Requirements")
    status, msg = check_python_version()
    print_status("Python Version", status, msg)
    all_passed &= status
    
    # Required packages
    print("\n📦 Python Packages")
    required_packages = [
        'tensorflow',
        'keras', 
        'numpy',
        'cv2',
        'sklearn',
        'matplotlib',
        'PIL',
        'flask',
        'flask_cors'
    ]
    
    packages_map = {
        'cv2': 'opencv-python',
        'sklearn': 'scikit-learn',
        'PIL': 'Pillow'
    }
    
    for package in required_packages:
        status, msg = check_package(package)
        display_name = packages_map.get(package, package)
        print_status(display_name, status, msg)
        all_passed &= status
    
    # Project files
    print("\n📁 Project Files")
    required_files = [
        'breast_cancer_segmentation.py',
        'app.py',
        'index.html',
        'requirements.txt',
        'README.md'
    ]
    
    for filepath in required_files:
        status, msg = check_file_exists(filepath)
        print_status(os.path.basename(filepath), status, msg)
        all_passed &= status
    
    # Models (optional)
    print("\n🧠 Trained Models")
    model_files = [
        'breast_cancer_seg_model.h5',
        'breast_cancer_classifier.h5'
    ]
    
    models_exist = True
    for model in model_files:
        status, msg = check_file_exists(model)
        print_status(os.path.basename(model), status, msg)
        models_exist &= status
    
    if not models_exist:
        print("\n⚠️  Models not found. Run 'python breast_cancer_segmentation.py' to train them.")
    
    # Dataset
    print("\n📊 Dataset")
    status, msg = check_dataset()
    print_status("BUSI Dataset", status, msg)
    
    if not status:
        print("\n📥 To download dataset:")
        print("   1. Visit: https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset")
        print("   2. Download and extract to this directory")
        print("   3. Ensure folder is named 'Dataset_BUSI_with_GT'")
    
    # Final status
    print_header("Verification Complete")
    
    if all_passed and models_exist and status:
        print("\n🎉 SUCCESS! Your environment is fully configured.")
        print("\n📝 Next steps:")
        print("   1. Run: python app.py")
        print("   2. Open: index.html in your browser")
        print("   3. Start analyzing breast ultrasound images!")
    elif all_passed and status:
        print("\n✅ Environment is ready for training!")
        print("\n📝 Next steps:")
        print("   1. Run: python breast_cancer_segmentation.py")
        print("   2. Wait for training to complete (~20-40 min with GPU)")
        print("   3. Then run: python app.py")
    else:
        print("\n❌ Some requirements are missing.")
        print("\n📝 Fix the issues above and run this script again.")
        print("\n💡 Quick fixes:")
        print("   - Missing packages: pip install -r requirements.txt")
        print("   - Missing files: Re-download the project")
        print("   - Missing dataset: Download from Kaggle (see above)")
    
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    main()
