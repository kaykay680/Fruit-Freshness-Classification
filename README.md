# Fruit Freshness Classification

## Project Overview

This project develops a deep learning-based image classification
system to classify fruits into fresh and rotten categories
for automated visual quality inspection.

## Deep Learning Models

1. Custom Convolutional Neural Network (CNN)
2. MobileNetV2
3. EfficientNetB0

## Dataset

Fruits Fresh and Rotten for Classification:

https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification/data

The dataset contains six categories:

- Fresh Apple
- Fresh Banana
- Fresh Orange
- Rotten Apple
- Rotten Banana
- Rotten Orange

Download the dataset from Kaggle or use the Kaggle API
following the instructions in the Google Colab notebook.

## Methodology

- Image validation and exact duplicate removal
- Stratified training and validation split
- Independent testing dataset
- Image resizing to 128 x 128 pixels
- Data augmentation
- Class weighting
- Model training and validation
- Performance evaluation and model selection

## Selected Model

- Model: EfficientNetB0
- Test Accuracy: 99.81%
- Macro Precision: 0.9979
- Macro Recall: 0.9985
- Macro F1-score: 0.9982

The model was selected primarily using the validation macro F1-score.

## Trained Model Downloads

- [Custom CNN](https://github.com/kaykay680/fruit-freshness-classification/releases/download/v1.0/best_cnn.keras)
- [MobileNetV2](https://github.com/kaykay680/fruit-freshness-classification/releases/download/v1.0/best_mobilenetv2.keras)
- [EfficientNetB0](https://github.com/kaykay680/fruit-freshness-classification/releases/download/v1.0/best_efficientnetb0.keras)

## Running the Training Notebook

1. Open Fruit_Freshness_Classification.ipynb in Google Colab.
2. Enable a GPU runtime.
3. Configure your own Kaggle API credentials.
4. Run the dataset preparation cells.
5. Train all three models.
6. Execute the validation and evaluation cells.

## Running the Dashboard

Install the dependencies:

    pip install -r requirements.txt

Run the Streamlit application:

    streamlit run app.py

The application automatically downloads the selected
trained model from GitHub Releases when required.

## Live Dashboard

The Fruit Freshness Classification Dashboard is deployed
on Streamlit Community Cloud.

[Launch the Live Dashboard](https://fruit-freshness-classification-yipyuqi-231021442.streamlit.app/)

Users can upload fruit images to obtain predicted classes,
confidence scores, inference times and classification
probabilities using the selected EfficientNetB0 model.

## Technologies

- Python
- TensorFlow and Keras
- Google Colab
- NumPy and Pandas
- Scikit-learn
- Streamlit

## Limitations

The model is trained to recognise six fruit categories only.
Performance may vary for unfamiliar images and real-world conditions.
The system is not a guarantee of food safety.
