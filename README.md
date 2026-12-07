# Heart Disease Prediction Using K-Nearest Neighbors (KNN)

## Project Overview

This project uses Machine Learning to predict whether a person may have heart disease based on health-related information.

The model is trained using a Heart Disease dataset and the **K-Nearest Neighbors (KNN) Classification Algorithm**.

A simple web application is developed using Python Flask, where users can enter their health details and receive a prediction.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Machine Learning
- K-Nearest Neighbors (KNN)
- Flask
- HTML
- CSS
- Pickle
- Google Colab
- PyCharm

## Dataset Information

The dataset contains 10,000 records and 21 columns.

It includes 20 input features and 1 target column.

### Input Features

1. Age
2. Gender
3. Blood Pressure
4. Cholesterol Level
5. Exercise Habits
6. Smoking
7. Family Heart Disease
8. Diabetes
9. BMI
10. High Blood Pressure
11. Low HDL Cholesterol
12. High LDL Cholesterol
13. Alcohol Consumption
14. Stress Level
15. Sleep Hours
16. Sugar Consumption
17. Triglyceride Level
18. Fasting Blood Sugar
19. CRP Level
20. Homocysteine Level

### Target Column

- Heart Disease Status
  - 0 = No
  - 1 = Yes

## Machine Learning Algorithm

**K-Nearest Neighbors (KNN)**

KNN is a supervised machine learning algorithm used for classification.

The model predicts the class of a new input based on the nearest data points.

- Algorithm: K-Nearest Neighbors
- Number of Neighbors (K): 14
- Feature Scaling: StandardScaler
- Train-Test Split: 80% Training and 20% Testing

## Model Performance

The highest accuracy observed during the K-value testing was approximately **80.05%**.

Note: This was the observed accuracy during model selection. The model's ability to identify positive heart disease cases was limited, so accuracy alone should not be used to judge its performance.

## Project Structure

```text
Heart_Disease_Prediction/
│
├── app.py
├── heart_disease_knn.pkl
├── requirements.txt
├── Procfile
│
└── templates/
    └── index.html
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Open the Project Folder

```bash
cd Heart_Disease_Prediction
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Flask Application

```bash
python app.py
```

### 5. Open in Browser

```text
http://127.0.0.1:5000
```

Enter the required health details and click the Predict button to see the result.

## Model File

The trained KNN model and StandardScaler are saved together in:

```text
heart_disease_knn.pkl
```

The Flask application loads this file and uses it to make predictions.

## Application Features

- User-friendly web interface
- 20 health-related input features
- Machine Learning-based prediction
- KNN classification
- StandardScaler for feature scaling
- Flask backend integration

## Disclaimer

This project is developed for educational purposes only.

The predictions are not medical diagnoses. Please consult a qualified healthcare professional for medical advice.

## Author

Machine Learning Project – Heart Disease Prediction

## Conclusion

This project demonstrates how Machine Learning can be used to build a classification model and integrate it into a web application using Python Flask.

It covers data preprocessing, model training, testing, evaluation, model saving, and web application development.