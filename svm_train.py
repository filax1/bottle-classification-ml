import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
from skimage.feature import hog
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns


BASE_PATH = r"C:\Users\filim\OneDrive\Documents\development\dataset-20260607T063007Z-3-001\dataset"

def extract_features_from_folder(folder_path, label, target_size=(224, 224)):
    """Extract HOG + Color features from all images in folder"""
    features = []
    labels = []
    
    if not os.path.exists(folder_path):
        print(f" Warning: {folder_path} does not exist")
        return np.array([]), np.array([])
    
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.webp'))]
    
    for img_file in tqdm(files, desc=f"Processing {label}"):
        img_path = os.path.join(folder_path, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        
        # HOG features (shape)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        hog_feat = hog(gray, orientations=9, pixels_per_cell=(8,8),
                       cells_per_block=(2,2), visualize=False)
        
        # Color features
        color_feat = []
        for channel in range(3):
            hist = cv2.calcHist([img], [channel], None, [32], [0, 256])
            hist = hist / hist.sum()
            color_feat.extend(hist.flatten())
        
        # Combine
        combined = np.concatenate([hog_feat, color_feat])
        features.append(combined)
        labels.append(label)
    
    return np.array(features), np.array(labels)

# ============================================
# MAIN EXECUTION
# ============================================
print("="*60)
print("SVM TRAINING FOR RECYCLABLE BOTTLE CLASSIFICATION")
print("="*60)

# Check if dataset exists
if not os.path.exists(BASE_PATH):
    print(f"\n ERROR: Dataset not found at {BASE_PATH}")
    print("Please update BASE_PATH to your dataset location")
    exit()

print(f"\n Dataset found at: {BASE_PATH}")

# Load data
print("\n" + "="*60)
print("STEP 1: LOADING IMAGES AND EXTRACTING FEATURES")
print("="*60)

X_train, y_train = [], []
X_val, y_val = [], []
X_test, y_test = [], []

classes = ['plastic', 'glass', 'metal']

for class_name in classes:
    print(f"\n--- Processing {class_name.upper()} ---")
    
    # Train
    train_path = os.path.join(BASE_PATH, 'train', class_name)
    if os.path.exists(train_path):
        f, l = extract_features_from_folder(train_path, class_name)
        if len(f) > 0:
            X_train.extend(f)
            y_train.extend(l)
            print(f"  Train: {len(f)} images")
    
    # Validation
    val_path = os.path.join(BASE_PATH, 'val', class_name)
    if os.path.exists(val_path):
        f, l = extract_features_from_folder(val_path, class_name)
        if len(f) > 0:
            X_val.extend(f)
            y_val.extend(l)
            print(f"  Val: {len(f)} images")
    
    # Test
    test_path = os.path.join(BASE_PATH, 'test', class_name)
    if os.path.exists(test_path):
        f, l = extract_features_from_folder(test_path, class_name)
        if len(f) > 0:
            X_test.extend(f)
            y_test.extend(l)
            print(f"  Test: {len(f)} images")

# Convert to numpy arrays
X_train = np.array(X_train)
y_train = np.array(y_train)
X_val = np.array(X_val)
y_val = np.array(y_val)
X_test = np.array(X_test)
y_test = np.array(y_test)

print("\n" + "="*60)
print("STEP 2: DATA SUMMARY")
print("="*60)
print(f"Training images: {len(X_train)}")
print(f"Validation images: {len(X_val)}")
print(f"Test images: {len(X_test)}")
print(f"Feature size per image: {X_train.shape[1] if len(X_train) > 0 else 'N/A'}")

if len(X_train) == 0:
    print("\n ERROR: No images loaded! Check your folder structure.")
    print("Expected structure:")
    print("  bottle_dataset/train/plastic/")
    print("  bottle_dataset/train/glass/")
    print("  bottle_dataset/train/metal/")
    exit()

# ============================================
# STEP 3: SCALE FEATURES
# ============================================
print("\n" + "="*60)
print("STEP 3: SCALING FEATURES")
print("="*60)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_val_encoded = label_encoder.transform(y_val)
y_test_encoded = label_encoder.transform(y_test)

print("Features scaled")

# ============================================
# STEP 4: TRAIN SVM
# ============================================
print("\n" + "="*60)
print("STEP 4: TRAINING SVM")
print("="*60)

svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42, probability=True)
svm.fit(X_train_scaled, y_train_encoded)

print("SVM training complete!")

# ============================================
# STEP 5: EVALUATE
# ============================================
print("\n" + "="*60)
print("STEP 5: EVALUATION RESULTS")
print("="*60)

# Validation
y_val_pred = svm.predict(X_val_scaled)
val_accuracy = accuracy_score(y_val_encoded, y_val_pred)

# Test
y_test_pred = svm.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test_encoded, y_test_pred)
test_precision = precision_score(y_test_encoded, y_test_pred, average='weighted')
test_recall = recall_score(y_test_encoded, y_test_pred, average='weighted')
test_f1 = f1_score(y_test_encoded, y_test_pred, average='weighted')

print(f"\nValidation Accuracy: {val_accuracy:.4f}")
print(f"\nTest Set Performance:")
print(f"   Accuracy:  {test_accuracy:.4f}")
print(f"   Precision: {test_precision:.4f}")
print(f"   Recall:    {test_recall:.4f}")
print(f"   F1-Score:  {test_f1:.4f}")

# Per-class report
print(f"\nDetailed Classification Report:")
print(classification_report(y_test_encoded, y_test_pred, target_names=classes))

# ============================================
# STEP 6: CONFUSION MATRIX
# ============================================
print("\n" + "="*60)
print("STEP 6: CONFUSION MATRIX")
print("="*60)

cm = confusion_matrix(y_test_encoded, y_test_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=classes, yticklabels=classes)
plt.title('Confusion Matrix - SVM Classifier')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

print("\nConfusion matrix saved as 'confusion_matrix.png'")

# ============================================
# STEP 7: SAVE RESULTS
# ============================================
print("\n" + "="*60)
print("STEP 7: SAVING RESULTS")
print("="*60)

with open('svm_results.txt', 'w') as f:
    f.write("="*50 + "\n")
    f.write("SVM CLASSIFICATION RESULTS\n")
    f.write("Recyclable Bottle Classification\n")
    f.write("="*50 + "\n\n")
    f.write(f"Dataset Statistics:\n")
    f.write(f"  Total images: {len(X_train) + len(X_val) + len(X_test)}\n")
    f.write(f"  Train: {len(X_train)}\n")
    f.write(f"  Validation: {len(X_val)}\n")
    f.write(f"  Test: {len(X_test)}\n\n")
    f.write(f"Test Set Performance:\n")
    f.write(f"  Accuracy:  {test_accuracy:.4f}\n")
    f.write(f"  Precision: {test_precision:.4f}\n")
    f.write(f"  Recall:    {test_recall:.4f}\n")
    f.write(f"  F1-Score:  {test_f1:.4f}\n")

print("Results saved to 'svm_results.txt'")

print("\n" + "="*60)
print("SVM COMPLETE!")
print("="*60)
print("\nFiles created:")
print("  - svm_results.txt (metrics)")
print("  - confusion_matrix.png (visualization)")


# ============================================
# SAVE MODEL FOR LIVE DEMO
# ============================================
import pickle

print("\n" + "="*60)
print("SAVING MODEL FOR LIVE DEMO")
print("="*60)

# Save the trained model
with open('svm_model.pkl', 'wb') as f:
    pickle.dump(svm, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

print("Model saved successfully!")
print("Files created in your folder:")
print("  - svm_model.pkl")
print("  - scaler.pkl")
print("  - label_encoder.pkl")
print("="*60)
print("\nNow run live_demo.py for webcam classification.")