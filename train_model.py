import cv2
import mediapipe as mp
import numpy as np
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Setup MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

def extract_features(image_path):
    """
    Extracts 4 key angles/features from an image using MediaPipe.
    This simplifies the data for the AI to understand.
    """
    image = cv2.imread(image_path)
    if image is None: return None
    
    # Convert to RGB for MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    if not results.pose_landmarks:
        return None

    # Get key landmarks (nose, shoulder, hip, ear)
    # We use these to calculate simple posture angles
    landmarks = results.pose_landmarks.landmark
    
    # Example Feature: Nose Y position relative to Shoulder Y (Simple head slouch check)
    nose_y = landmarks[mp_pose.PoseLandmark.NOSE].y
    shoulder_y = (landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y + 
                  landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y) / 2
    
    # You can add more complex angle calculations here (Neck angle, Back angle)
    # For now, we return raw flattened coordinates for simplicity
    row = []
    for lm in landmarks:
        row.append(lm.x)
        row.append(lm.y)
        row.append(lm.z)
        row.append(lm.visibility)
        
    return np.array(row)

# 2. Load Data (Run this after you have collected your 600 images)
print("Loading images... (Make sure you have 'dataset/good' and 'dataset/bad' folders)")
data = []
labels = []

# Paths to your folders (Modify these if needed)
paths = {'good': 1, 'bad': 0} 

# NOTE: This loop assumes you have created the folders. 
# If you run this without images, it will skip to the empty check.
for label_name, label_val in paths.items():
    folder_path = os.path.join("dataset", label_name)
    if os.path.exists(folder_path):
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            features = extract_features(img_path)
            if features is not None:
                data.append(features)
                labels.append(label_val)

if len(data) == 0:
    print("WARNING: No images found! Generating DUMMY data so you can test the code.")
    # Generating fake random data just to show the code works
    data = np.random.rand(100, 132) # 33 landmarks * 4 attributes
    labels = np.random.randint(0, 2, 100)

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

# 4. Train and Compare Models (As per Proposal 1.2 & 3.4)
models = {
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "SVM": SVC(probability=True),
    "DecisionTree": DecisionTreeClassifier()
}

best_model = None
best_acc = 0

print(f"\nTraining Results:")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc*100:.2f}%")
    
    if acc > best_acc:
        best_acc = acc
        best_model = model

# 5. Save the Best Model
if best_model:
    print(f"\nSaving best model: {best_model} with {best_acc*100:.2f}% accuracy")
    joblib.dump(best_model, 'posture_model.pkl')
    print("Model saved as 'posture_model.pkl'. Ready for the App!")