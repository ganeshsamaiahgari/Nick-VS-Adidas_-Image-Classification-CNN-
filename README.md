# Deep Learning Project: Nike vs Adidas Image Classification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lagavenkateswarlu/NIKE-VS-ADIDAS/blob/main/NIKE_VS_ADIDAS.ipynb)

A Deep Learning project that uses a **Convolutional Neural Network (CNN)** built with **Keras** to classify shoe images as either **Nike** or **Adidas**.

---

## 📌 Project Overview

This project walks through an end-to-end image classification pipeline:
1. **Data Loading & Preprocessing:** Reads images from the training directory, extracts labels from filenames, converts images to grayscale, resizes them to $120 \times 120$ pixels, and shuffles the dataset.
2. **Model Architecture:** Builds a Sequential CNN with three convolutional blocks (Conv2D + MaxPooling2D), followed by Flatten, Dense, Dropout, and a Softmax output layer.
3. **Training:** Trains the model for 10 epochs using the Adam optimizer and categorical cross-entropy loss.
4. **Prediction/Testing:** Preprocesses a new test image and outputs class probabilities for Nike and Adidas.

---

## 🛠️ Technologies & Libraries Used

- **Python 3**
- **Keras / TensorFlow** (Deep Learning framework)
- **NumPy** (Numerical operations & array manipulation)
- **Pillow (PIL)** (Image loading, grayscale conversion, and LANCZOS resizing)
- **Matplotlib** (Image visualization)
- **tqdm** (Progress bar during dataset creation)

---

## 📂 Dataset Structure

The training images are loaded from `/content/TRAIN` (in Google Colab) and are expected to be named with the brand prefix followed by an underscore:

- `NIKE_*.jpg` → Label: `[1, 0]`
- `ADIDAS_*.jpg` → Label: `[0, 1]`

*Note: In the notebook run, 100 training images were processed.*

### Preprocessing Steps
- Converted to **grayscale** (`'L'` mode)
- Resized to **$120 \times 120$ pixels** using `LANCZOS` resampling
- Reshaped to `(-1, 120, 120, 1)` for CNN input

---

## 🧠 CNN Model Architecture

| Layer | Configuration |
| :--- | :--- |
| **Conv2D** | 16 filters, kernel size $3 \times 3$, ReLU activation, input shape $(120, 120, 1)$ |
| **MaxPooling2D** | Pool size $2 \times 2$ |
| **Conv2D** | 32 filters, kernel size $3 \times 3$, ReLU activation |
| **MaxPooling2D** | Pool size $2 \times 2$ |
| **Conv2D** | 64 filters, kernel size $3 \times 3$, ReLU activation |
| **MaxPooling2D** | Pool size $2 \times 2$ |
| **Flatten** | Converts 2D feature maps to 1D vector |
| **Dense** | 64 neurons, ReLU activation |
| **Dropout** | 0.2 (20% dropout rate to reduce overfitting) |
| **Dense (Output)** | 2 neurons, Softmax activation |

### Compilation Settings
- **Optimizer:** `adam`
- **Loss Function:** `categorical_crossentropy`
- **Metrics:** `accuracy`

---

## 📊 Training Results

The model was trained for **10 epochs**:

- **Epoch 1:** Accuracy: `52.00%` | Loss: `101.2180`
- **Epoch 5:** Accuracy: `71.00%` | Loss: `0.9545`
- **Epoch 7:** Accuracy: `89.00%` | Loss: `0.2371`
- **Epoch 10:** Accuracy: `98.00%` | Loss: `0.1140`

### Sample Prediction
When tested on `/content/nike.webp`:
```text
[[0.89703536 0.10296465]]
```
- **Nike (`[1, 0]`):** ~89.70% confidence
- **Adidas (`[0, 1]`):** ~10.30% confidence

---

## 🚀 How to Run

### Option 1: Google Colab (Recommended)
1. Click the **Open In Colab** badge at the top of this README.
2. Upload your `TRAIN` folder to `/content/TRAIN` and your test image to `/content/nike.webp`.
3. Run all cells sequentially.

### Option 2: Local Setup
1. Clone this repository:
   ```bash
   git clone https://github.com/lagavenkateswarlu/NIKE-VS-ADIDAS.git
   cd NIKE-VS-ADIDAS
   ```
2. Install the required packages:
   ```bash
   pip install numpy tqdm matplotlib pillow keras tensorflow
   ```
3. Update `TRAIN_DIR` and the test image path in the notebook to match your local directories, then run `Nike_VS_Adidas_.ipynb` in Jupyter Notebook.

---

## 🔮 Future Improvements

- Normalize pixel values (scale to `[0, 1]`) before training for faster and more stable convergence.
- Add a separate validation/test split to better evaluate generalization and detect overfitting.
- Expand the dataset size and apply **data augmentation** (rotation, flipping, zoom).
- Experiment with **Transfer Learning** (e.g., MobileNetV2, VGG16, or ResNet50) for higher accuracy on larger datasets.
