# Chest X-Ray Disease Classification

This project is a Python-based deep learning system that classifies chest X-ray images into 14 thoracic disease categories using a multi-label classifier. It includes model training, local inference, and a Flask + Twilio integration for WhatsApp-based image submission and results delivery.

## Tech Stack

### Core Language and ML Stack

- Python
- PyTorch for deep learning
- torchvision for pretrained models and image transforms
- scikit-learn for splitting, encoding, and evaluation metrics
- NumPy for numerical operations
- pandas for CSV and tabular data handling
- Pillow for image loading and preprocessing
- tqdm for training progress bars

### Web and Messaging Layer

- Flask for the HTTP API
- Twilio for WhatsApp webhook integration
- requests for downloading incoming media from Twilio

### Model and Dataset Assets

- `xray_model.pth` for saved trained weights
- PNG chest X-ray images stored in `images/`
- Disease explanation PDFs stored in `pdfs/`

### Not Used

- Keras and TensorFlow are not used in this project

## Project Structure

- `app.py` - Flask app, WhatsApp webhook handler, image download, prediction response
- `train.py` - model training loop and checkpoint saving
- `inference.py` - prediction wrapper used during runtime
- `model.py` - DenseNet121-based classifier definition
- `dataset.py` - dataset loading, preprocessing, split logic, and dataloaders
- `read_pdf.py` - utility script to extract text from the assignment PDF
- `requirements.txt` - Python dependencies

## Dataset And Problem Type

The project solves a **multi-label image classification** problem.

Each chest X-ray can contain:

- no disease label,
- one disease label,
- or multiple disease labels at the same time.

The 14 target classes are:

- Atelectasis
- Cardiomegaly
- Effusion
- Infiltration
- Mass
- Nodule
- Pneumonia
- Pneumothorax
- Consolidation
- Edema
- Emphysema
- Fibrosis
- Pleural_Thickening
- Hernia

## How The Deep Learning Model Is Trained

Training is implemented in `train.py` and uses a transfer-learning approach.

### 1. Data loading

- `dataset.py` reads the labels CSV.
- The `Finding Labels` column is split into label lists.
- Labels are converted into multi-hot vectors with `MultiLabelBinarizer`.
- Images are loaded from the `images/` folder.

### 2. Train/validation split

- The split is done by `Patient ID`, not by image.
- This prevents data leakage from the same patient appearing in both training and validation sets.

### 3. Preprocessing and augmentation

- Images are resized to `224 x 224`.
- Training uses augmentation:
  - random horizontal flip
  - random rotation
- Both training and validation images are normalized using ImageNet statistics.

### 4. Model architecture

- The model is based on pretrained `DenseNet121` from `torchvision`.
- The original classifier head is replaced with a custom linear layer.
- The final output size is 14 logits, one for each disease class.

### 5. Loss and optimization

- Loss function: `BCEWithLogitsLoss`
- Optimizer: `Adam`
- Class imbalance is handled with `pos_weight` values computed from the training set.

### 6. Training loop

- The model is trained for multiple epochs.
- Each batch performs:
  - forward pass
  - loss computation
  - backward pass
  - optimizer step
- Validation runs after each epoch.
- The model is saved to `xray_model.pth` whenever validation AUC improves.

### 7. Early stopping

- If validation AUC does not improve for a configured number of epochs, training stops early.

## How Prediction Works

Prediction is implemented in `inference.py` and used by `app.py`.

### Step-by-step inference flow

1. A chest X-ray image is received.
2. The image is opened with Pillow and converted to RGB.
3. The same preprocessing pipeline used in validation is applied:
   - resize to `224 x 224`
   - convert to tensor
   - normalize with ImageNet mean and standard deviation
4. The tensor is passed through the trained DenseNet121 model.
5. The model outputs logits for all 14 classes.
6. `sigmoid` converts logits into probabilities.
7. Any class above the threshold is returned as a predicted disease.
8. If nothing crosses the threshold, the top `k` highest-probability diseases are returned as fallback predictions.

### Output format

- When `return_scores=False`, the code returns disease names.
- When `return_scores=True`, it returns `(disease, probability)` pairs.

## Overall System Flow

```mermaid
flowchart TD
    A[User sends X-ray image on WhatsApp] --> B[Twilio forwards webhook to Flask /whatsapp]
    B --> C[Flask downloads image from Twilio media URL]
    C --> D[XrayPredictor loads model and preprocesses image]
    D --> E[DenseNet121 predicts logits]
    E --> F[Sigmoid converts logits to probabilities]
    F --> G[Thresholding or top-k fallback]
    G --> H[Flask formats response message]
    H --> I[Twilio sends result back to user]
```

### Internal flow in the backend

- `app.py` receives the webhook request.
- `download_image()` fetches the media file from Twilio.
- `XrayPredictor` in `inference.py` loads the trained checkpoint.
- The model returns disease predictions.
- Flask formats the response message and sends it back through Twilio.

## User Flow

```mermaid
flowchart TD
    U[User opens WhatsApp] --> V[User sends chest X-ray image]
    V --> W[Twilio receives the image]
    W --> X[Flask app processes the webhook]
    X --> Y[ML model predicts disease labels]
    Y --> Z[User receives predicted diseases in WhatsApp]
```

### What the user experiences

- The user sends an X-ray image through WhatsApp.
- The server processes the image automatically.
- The user gets a message with predicted disease labels and confidence values.

## Runtime Behavior

- If `xray_model.pth` exists, the app loads trained weights at startup.
- If the model file is missing, the app still starts but uses untrained weights.
- PDF files can be served from the `/pdfs/<filename>` route.

## Evaluation And Design Notes

- The task is multi-label, not single-label classification.
- Class imbalance is significant, so weighted loss is used.
- Patient-level splitting is important to avoid leakage.
- The model is tuned for medical imaging rather than natural images.

## How To Run

1. Install dependencies from `requirements.txt`.
2. Train the model by running `train.py`.
3. Start the Flask app with `app.py`.
4. Configure Twilio WhatsApp webhook settings to point to `/whatsapp`.

## Summary

This project combines:

- a PyTorch-based CNN classifier,
- medical image preprocessing,
- weighted multi-label training,
- Flask API serving,
- and WhatsApp delivery through Twilio.

The result is an end-to-end chest X-ray analysis system that accepts an image, runs inference, and returns disease predictions to the user.
