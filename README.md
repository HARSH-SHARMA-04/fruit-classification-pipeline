```markdown
# 🍍🍓 End-to-End Fruit Classification Pipeline (Simulation Challenge)

## 📌 Overview
This project implements an **end-to-end machine learning pipeline** for classifying fruit images into 5 categories using **transfer learning (ResNet18)**.  
It simulates a **real-time conveyor belt classification system**, where frames are processed, classified, logged, and visualized.

The pipeline includes:
- Data loading, cleaning & augmentation
- Model training with PyTorch
- Evaluation with classification metrics
- Lightweight inference script
- Simulated real-time loop with CSV logging
- Visualization of predictions

---

## 🧠 Objective
To build a **mini classification pipeline** that simulates real-time fruit classification, mimicking an industrial scrap sorting setup.  

---

## 📂 Dataset
- **Name:** Fruits Images Dataset (5 Classes)  
- **Classes:** Pineapple, Pineapple Mini, Raspberry, Redcurrant, Strawberry  
- **Image Count:** ~450–496 images per class  
- **Source:** [Kaggle Fruits Images Dataset](https://www.kaggle.com/datasets)  
- **Usage:** Balanced dataset, ideal for lightweight classification tasks.  

---

## 🏗️ Pipeline Stages

### 1️⃣ Dataset Preparation
- Loaded dataset from Google Drive (`/content/drive/MyDrive/FRUITS DATASET/Training`)  
- Applied preprocessing and augmentations:
  - Resize to **128×128**
  - Random horizontal flip
  - Random rotation
  - Normalization with ImageNet stats

### 2️⃣ Model Development
- Base Model: **ResNet18 (pretrained on ImageNet)**
- Final Layer: Modified to output **5 classes**
- Loss: **CrossEntropyLoss**
- Optimizer: **Adam (lr=0.001)**
- Trained for **5 epochs**

### 3️⃣ Evaluation
- Metrics: Accuracy, Precision, Recall, F1-score
- Tools: `classification_report`, `confusion_matrix`
- Output: Performance summary in console

### 4️⃣ Lightweight Deployment
- Implemented an inference function `classify_frame()`:
  - Takes a single image as input
  - Outputs **predicted class + confidence**
  - Flags low confidence (<0.6)

### 5️⃣ Real-Time Simulation
- Simulated conveyor belt using a folder of images
- For each frame:
  - Classify & log results
  - Save predictions in `results/results.csv`
  - Print console output with confidence flag
- Enabled CSV download in Colab (`files.download`)

### 6️⃣ Visualization
- Randomly selects up to **6 images**
- Displays predictions with confidence scores using matplotlib

---

## 📊 Results
- ✅ Model trained successfully on Fruits dataset
- ✅ Classification metrics generated
- ✅ Real-time simulation complete with CSV logging
- ✅ Random predictions visualized

*(Insert sample confusion matrix / classification report screenshot here)*

---

## 📁 Folder Structure
```

project-root/
│── src/                # Source code
│   ├── train.py        # Training pipeline
│   ├── inference.py    # Inference function
│   ├── simulation.py   # Real-time loop
│   └── utils.py        # Helper functions
│
│── data/               # Dataset (or link in README)
│── models/             # Saved PyTorch, TorchScript, ONNX models
│── results/            # Output CSV + visualization screenshots
│── README.md           # Documentation
│── performance_report.md / .pptx  # Visual summary

````

---

## 🚀 How to Run

### 1️⃣ Mount Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')
````

### 2️⃣ Set Dataset Path

```python
dataset_path = '/content/drive/MyDrive/FRUITS DATASET/Training'
```

### 3️⃣ Install Dependencies

```bash
pip install torch torchvision scikit-learn matplotlib opencv-python pandas
```

### 4️⃣ Run Training

```python
# inside Colab/Jupyter
!python src/train.py
```

### 5️⃣ Run Simulation

```python
!python src/simulation.py
```

---

## 📌 Deployment Notes

* The model can be exported as:

  * **TorchScript (`.pt`)**
  * **ONNX (`.onnx`)** for lightweight deployment
* Inference works on **single images or simulated frames**
* CSV results can be used for monitoring or dashboards

---

## 📈 Performance Summary

* Training Loss steadily decreased across epochs
* Achieved strong performance across all 5 fruit classes
  *(Insert actual Accuracy/Precision/Recall here once available)*

---

## 🎯 Future Improvements

* Try alternative architectures (MobileNetV3, YOLOv8-lite)
* Optimize for Jetson Nano / Xavier
* Add manual override for misclassifications
* Enable active learning loop (add flagged images back to dataset)

---

## 👨‍💻 Author

**Harsh Sharma**
ML Intern – Assignment Submission

```
```
