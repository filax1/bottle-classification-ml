"""
LIVE DEMO - SVM Bottle Classifier (AUTO DETECTION)
"""

import cv2
import numpy as np
from skimage.feature import hog
import pickle

# ============================================
# PREDICT FUNCTION
# ============================================

def predict_bottle(image, svm_model, scaler_model, encoder):
    """Predict bottle type from image with confidence"""
    
    # Resize
    img = cv2.resize(image, (224, 224))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # HOG features
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog_feat = hog(gray, orientations=9, pixels_per_cell=(8,8),
                   cells_per_block=(2,2), visualize=False)
    
    # Color features
    color_feat = []
    for channel in range(3):
        hist = cv2.calcHist([img_rgb], [channel], None, [32], [0, 256])
        hist = hist / hist.sum()
        color_feat.extend(hist.flatten())
    
    # Combine
    combined = np.concatenate([hog_feat, color_feat])
    combined = combined.reshape(1, -1)
    
    # Scale and predict
    combined_scaled = scaler_model.transform(combined)
    prediction = svm_model.predict(combined_scaled)
    
    # Get confidence
    try:
        confidence = svm_model.predict_proba(combined_scaled)
        confidence_score = max(confidence[0]) * 100
    except:
        confidence_score = 0
    
    predicted_class = encoder.inverse_transform(prediction)[0]
    
    return predicted_class, confidence_score

# ============================================
# LIVE DEMO - AUTO DETECTION
# ============================================

def live_demo():
    """Run webcam with automatic detection every 2 seconds"""
    
    print("="*50)
    print("LOADING MODEL...")
    print("="*50)
    
    # Load saved model
    try:
        with open('svm_model.pkl', 'rb') as f:
            svm = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('label_encoder.pkl', 'rb') as f:
            encoder = pickle.load(f)
        print("[OK] Model loaded successfully!")
    except FileNotFoundError:
        print("[ERROR] Model files not found!")
        print("Please run svm_train.py first to train and save the model.")
        return
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[ERROR] Camera not found!")
        return
    
    print("\n" + "="*50)
    print("LIVE SVM BOTTLE CLASSIFIER")
    print("="*50)
    print("Show a bottle to your webcam")
    print("Detection happens AUTOMATICALLY every 2 seconds")
    print("Press 'q' - Quit")
    print("="*50 + "\n")
    
    prediction_text = "Waiting for bottle..."
    last_color = (255, 255, 255)
    counter = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mirror image
        frame = cv2.flip(frame, 1)
        
        # Get frame dimensions
        h, w = frame.shape[:2]
        center_x, center_y = w//2, h//2
        box_size = 300
        
        # Draw green box in center
        cv2.rectangle(frame, 
                      (center_x - box_size//2, center_y - box_size//2),
                      (center_x + box_size//2, center_y + box_size//2),
                      (0, 255, 0), 2)
        
        # Instructions on screen
        cv2.putText(frame, "Place bottle in green box", 
                    (center_x - 100, center_y - box_size//2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.putText(frame, "Press 'q' to quit | Auto-detection every 2 seconds", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Auto detect every 2 seconds (60 frames = ~2 seconds at 30fps)
        counter += 1
        if counter % 60 == 0:
            # Capture the box region
            crop = frame[center_y - box_size//2:center_y + box_size//2,
                         center_x - box_size//2:center_x + box_size//2]
            
            if crop.shape[0] > 0 and crop.shape[1] > 0:
                try:
                    result, confidence = predict_bottle(crop, svm, scaler, encoder)
                    
                    # Set color based on result
                    if result == 'plastic':
                        color = (0, 255, 255)  # Yellow
                    elif result == 'glass':
                        color = (0, 255, 0)    # Green
                    elif result == 'metal':
                        color = (255, 0, 0)    # Blue
                    else:
                        color = (255, 255, 255) # White
                    
                    last_color = color
                    
                    if confidence > 30:
                        prediction_text = f"{result.upper()} ({confidence:.1f}%)"
                        print(f"[OK] {result.upper()} | Confidence: {confidence:.1f}%")
                    else:
                        prediction_text = "Low confidence - Try again"
                        
                except Exception as e:
                    print(f"[ERROR] {e}")
                    prediction_text = "Error!"
        
        # Show prediction on screen
        cv2.putText(frame, prediction_text, 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, last_color, 3)
        
        # Show frame
        cv2.imshow('SVM Bottle Classifier', frame)
        
        # Wait for key press
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("\n[OK] Demo ended. Thank you!")

# ============================================
# RUN THE DEMO
# ============================================

if __name__ == "__main__":
    live_demo()