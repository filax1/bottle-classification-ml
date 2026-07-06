# Bottle SVM Classifier

This project trains a Support Vector Machine (SVM) model to classify recyclable bottle images into three categories:

- Plastic
- Glass
- Metal

The classifier uses a combination of HOG features and color histograms extracted from images.

## Project Files

- [svm_train.py](svm_train.py) - Trains the SVM model, evaluates performance, and saves the model files.
- [live_demo.py](live_demo.py) - Runs a webcam-based live demo for automatic bottle classification.
- [svm_results.txt](svm_results.txt) - Contains the latest evaluation metrics.
- [confusion_matrix.png](confusion_matrix.png) - Confusion matrix visualization from training.

## Requirements

Install the required Python packages:

```bash
pip install opencv-python numpy scikit-learn scikit-image tqdm matplotlib seaborn
```

## Dataset Structure

The training script expects a dataset folder with this structure:

```text
dataset/
  train/
    plastic/
    glass/
    metal/
  val/
    plastic/
    glass/
    metal/
  test/
    plastic/
    glass/
    metal/
```

Update the BASE_PATH value in [svm_train.py](svm_train.py) to point to your dataset folder.

## Training the Model

Run:

```bash
python svm_train.py
```

This will:

- load images from the dataset
- extract features
- train the SVM classifier
- print evaluation metrics
- save model files such as svm_model.pkl, scaler.pkl, and label_encoder.pkl

## Running the Live Demo

After training, run:

```bash
python live_demo.py
```

The demo will:

- load the trained model
- open your webcam
- detect a bottle inside a green box
- display the predicted class and confidence score

Press q to quit the demo.

## Current Results

The latest evaluation metrics saved in [svm_results.txt](svm_results.txt) show:

- Accuracy: 0.7794
- Precision: 0.8031
- Recall: 0.7794
- F1-Score: 0.7835

## Notes

- The project currently uses a hardcoded dataset path on Windows.
- If your dataset is stored in a different location, update BASE_PATH in [svm_train.py](svm_train.py).
- The live demo expects the model files to be present in the same project folder.
