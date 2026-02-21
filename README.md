# Image Classification and Object Detection for Autonomous Vehicles

## 📌 Project Overview

This project implements a perception system prototype for autonomous vehicles using deep learning.  
It consists of two main modules:

1. Vehicle Image Classification (using MobileNetV2)
2. Real-Time Vehicle Object Detection and Counting (using YOLOv8)

The system can classify vehicle types and detect multiple vehicles in real-time from a live webcam feed.

---

## 🎯 Objectives

- To classify vehicle types using Convolutional Neural Networks.
- To detect and localize vehicles in real-time.
- To count detected vehicles in a frame.
- To monitor system performance using FPS (Frames Per Second).

---

## 🧠 Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2 (Transfer Learning)
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

## 📂 Project Structure

```
vehicle-ai-project/
│
├── classification/
│   ├── train_classification.py
│   ├── predict_image.py
│   └── evaluate_model.py
│
├── detection/
│   └── detect_vehicles.py
│
├── models/
│   └── vehicle_classifier.keras
│
├── test_images/
│   └── sample.jpg
│
├── requirements.txt
└── README.md
```

---

## 📊 Module 1: Vehicle Image Classification

- Model: MobileNetV2 (Transfer Learning)
- Image Size: 128x128
- Batch Size: 16
- Optimizer: Adam
- Accuracy Achieved: ~98%

### Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## 🚗 Module 2: Real-Time Vehicle Detection

- Model: YOLOv8 (Nano version)
- Detects:
  - Car
  - Motorcycle
  - Bus
  - Truck
- Real-time bounding boxes
- Vehicle counting per frame
- FPS display for performance monitoring

---

## 📥 Dataset

Vehicle Image Classification Dataset (Kaggle)

Note: Dataset is not included due to large size.  
Please download from Kaggle and follow the folder structure described in the report.

---

## ⚙️ Installation

1. Clone or download the project.
2. Install required libraries:

```
pip install -r requirements.txt
```

---

## ▶️ How to Run

### 1️⃣ Train Classification Model

```
python classification/train_classification.py
```

### 2️⃣ Evaluate Model

```
python classification/evaluate_model.py
```

### 3️⃣ Predict Single Image

```
python classification/predict_image.py
```

### 4️⃣ Run Real-Time Vehicle Detection

```
python detection/detect_vehicles.py
```

Press **Q** to exit webcam window.

---

## 📈 Results

- Classification Accuracy: ~98%
- Real-time object detection with vehicle counting
- Smooth performance on CPU-based system
- FPS monitoring enabled

---

## 🔮 Future Improvements

- Lane detection
- Traffic sign recognition
- Distance estimation
- Traffic density analysis
- Deployment on edge devices

---

## 👨‍💻 Author

Name: Sandeep Kumar  
Course: [Your Course Name]  
Institution: [Your College Name]  
Year: [Submission Year]

---

## 📜 Conclusion

This project demonstrates a simplified perception system for autonomous vehicles by combining image classification and real-time object detection. The system achieves high accuracy and real-time performance, making it a strong prototype for intelligent transportation applications.
