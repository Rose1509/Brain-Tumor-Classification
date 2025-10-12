# Brain-Tumor-Classification

# 🧠 Brain Tumor Classification using Deep Learning ⚡

A deep learning project that classifies brain MRI images into Glioma, Meningioma, Pituitary, and No Tumor using Transfer Learning (ResNet50) and advanced fine-tuning techniques.

The model is trained on a Kaggle dataset of labeled MRI images and deployed with TensorFlow/Keras for prediction.

---

## 📂 Dataset

- Source: [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)
- Total Images: ~3,000 MRI scans
- Classes: Glioma, Meningioma, Pituitary, and No Tumor
- Data Split: 80% Training, 20% Testing
- Augmentation: Applied rotation, zoom, shift, and horizontal flips to reduce overfitting

Sample Distribution

| Class | Description | Approx. Samples |
| --- | --- | --- |
| Glioma Tumor | Cancerous tumor from glial cells | 926 |
| Meningioma Tumor | Tumor from meninges | 937 |
| Pituitary Tumor | Tumor from pituitary gland | 901 |
| No Tumor | Healthy MRI images | 395 |

---

## 🧩 Project Breakdown

### 1️⃣ Data Preprocessing & Cleaning 🧹

- Loaded all MRI scans and resized them to 224×224 pixels.
- Normalized pixel values to [0,1] and preprocessed with tf.keras.applications.resnet50.preprocess_input.
- Encoded class labels using LabelEncoder → one-hot vectors.
- Created data generators for efficient batch loading and augmentation.

---

### 2️⃣ Model Architecture 🧠

Built using Transfer Learning with a ResNet50 backbone:

```python
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
for layer in base_model.layers[:-40]:
    layer.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(4, activation='softmax')
])

```

Key Configurations:

- Optimizer: Adam (lr=1e-4)
- Loss: Categorical Crossentropy
- Batch Size: 32
- Epochs: 30–50
- Validation Split: 0.2

---

### 3️⃣ Training & Fine-Tuning ⚙️

Used callbacks to control overfitting and optimize learning:

- ModelCheckpoint → saves best weights
- ReduceLROnPlateau → lowers learning rate when val_loss stops improving
- EarlyStopping → halts training if no progress in val_accuracy

After initial training (frozen base), the last 40 layers of ResNet50 were unfrozen for fine-tuning, improving generalization.

---

### 4️⃣ Evaluation Results 📊

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| Glioma Tumor | 1.00 | 0.24 | 0.39 | 100 |
| Meningioma Tumor | 0.57 | 1.00 | 0.73 | 115 |
| No Tumor | 0.89 | 0.98 | 0.93 | 105 |
| Pituitary Tumor | 0.94 | 0.68 | 0.79 | 74 |
| **Overall Accuracy** |  |  | **0.74** | 394 |
| **Macro Avg** | 0.85 | 0.72 | 0.71 | 394 |
| **Weighted Avg** | 0.83 | 0.74 | 0.71 | 394 |

Insights:

- Excellent precision for Glioma and Pituitary, but recall low for Glioma → model misses some cases.
- Meningioma recall = 1.0 → detects all true cases but includes false positives.
- No Tumor class is very strong (F1 = 0.93).

---

### 5️⃣ Visualizations 🖼️

- Accuracy vs. Loss curves (Training vs Validation)
- Confusion Matrix Heatmap
- Sample Prediction Outputs
- Planned Addition: Grad-CAM heatmaps for explainability

---

### 6️⃣ Technologies Used ⚙️

| Category | Tools |
| --- | --- |
| **Language** | Python |
| **Frameworks** | TensorFlow, Keras |
| **Libraries** | OpenCV, NumPy, Pandas, Matplotlib, scikit-learn |
| **Environment** | Google Colab / Jupyter Notebook |

---

### 7️⃣ Model Comparison 🔬

| Model | Validation Accuracy | Observations |
| --- | --- | --- |
| **ResNet50 (Fine-tuned)** | 0.74 | Best performing model |
| VGG16 | 0.68 | Overfitted, slower convergence |
| InceptionV3 | 0.71 | Balanced but less stable |
| Custom CNN | 0.63 | Underperformed |

✅ Chosen Model: ResNet50 fine-tuned (best trade-off between precision & recall)

---

## 🚀 Future Improvements

- Add Grad-CAM / LIME visualizations for interpretability.
- Apply Class Weights or Focal Loss to improve Glioma recall.
- Experiment with EfficientNet or DenseNet121.
- Add Cross-validation for robustness.
- Deploy with FastAPI or Streamlit for real-time classification.

---

## 🧠 Project Structure

```
Brain-Tumor-Classification/
│
├── Brain Tumor Classification.ipynb     # Main notebook
├── best_resnet50_model.keras            # Trained model file
├── Training/                            # Training data
├── Testing/                             # Testing data
├── README.md                            # Documentation
└── requirements.txt                     # Dependencies

```
---

## ⚙️ Installation & Setup

```bash
# Clone repo
git clone https://github.com/Rose1509/Brain-Tumor-Classification.git
cd Brain-Tumor-Classification

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook "Brain Tumor Classification.ipynb"

```

---

## 📚 Key Learning Outcomes

- Learned to implement Transfer Learning & Fine-Tuning effectively.

- Understood the trade-offs between precision and recall in medical imaging.

- Applied data augmentation to reduce overfitting.

- Gained experience using callbacks for optimization control.

- Evaluated real-world issues like class imbalance and false negatives in healthcare AI.

---

## 📈 Visual Examples

| Visualization | Description |
| --- | --- |
| 📊 Accuracy/Loss Curves | Track model performance over epochs |
| 🔥 Confusion Matrix | Identify misclassified tumor types |
| 🧩 Feature Activation | Understand model focus areas (Grad-CAM planned) |

---

## ⚡ Future Deployment

This model can be wrapped in a REST API (FastAPI) for clinical decision support:

Example Input:

```json
{
  "image": "brain_mri_image.jpg"
}

```

Example Output:

```json
{
  "predicted_class": "Pituitary Tumor",
  "confidence": 0.91
}

```

---

🔗 GitHub: [Rose1509](https://github.com/Rose1509)

📧 Email: kcr3307@gmail.com

---

## ⚠️ Disclaimer

This project is for educational and research purposes only.

It should not be used for actual medical diagnosis or clinical decisions.
