
# 🎮 Roblox Sentiment Analysis App
### Machine Learning | Sentiment Classification | Final Project

## Project Overview

This project focuses on sentiment classification of Roblox application reviews using machine learning algorithms. The project compares the performance of Logistic Regression, Support Vector Machine (SVM), and Random Forest to classify user reviews into positive, neutral, and negative sentiment categories.

Text preprocessing techniques, TF-IDF feature extraction, SMOTE for class imbalance handling, and Particle Swarm Optimization (PSO) for feature selection were incorporated into the machine learning pipeline.

An interactive web application was developed using Streamlit to allow users to input Roblox reviews, perform sentiment predictions, view prediction probabilities, and explore the text preprocessing process.

The application also integrates MySQL database functionality to store review data, evaluation results, and prediction history.

## Project Details

| Category | Description |
|----------|-------------|
| **Project Name** | Roblox Sentiment Analysis App |
| **Project Type** | Final Project / Machine Learning |
| **Dataset** | Roblox application review dataset containing training and testing data |
| **Background** | User reviews provide valuable insights into application performance, user satisfaction, and potential issues. This project was developed to classify Roblox user reviews into sentiment categories using machine learning techniques. |
| **Objectives** | Classify Roblox review sentiment, compare machine learning algorithms, handle class imbalance, optimize feature selection, and develop an interactive sentiment analysis application. |
| **Tools** | Python, Streamlit, MySQL, VS Code |
| **Techniques** | Text Preprocessing, TF-IDF, SMOTE, Particle Swarm Optimization (PSO), Logistic Regression, SVM, Random Forest |
| **Deployment** | Streamlit |
| **Web Application** | [Access Roblox Sentiment Analysis App](https://taklasifikasidiyas-dpkafelslp84xdji6jhyfy.streamlit.app/) |

---

## Business Objectives

The main objectives of this project are:

1. Classify Roblox application reviews into positive, neutral, and negative sentiment categories.
2. Compare the performance of Logistic Regression, SVM, and Random Forest algorithms.
3. Apply text preprocessing techniques to improve text data quality.
4. Address class imbalance using SMOTE.
5. Optimize feature selection using Particle Swarm Optimization (PSO).
6. Evaluate model performance using classification evaluation metrics.
7. Develop an interactive web application for sentiment prediction.
8. Integrate MySQL database functionality to store reviews, evaluation results, and prediction history.

---

## Dataset Description

The dataset consists of Roblox application reviews used for machine learning model training and testing.

The dataset is divided into training and testing data to support model development and performance evaluation.

### Dataset Information

| Category | Description |
|----------|-------------|
| Dataset | Roblox application reviews |
| Data Format | CSV |
| Training Dataset | `roblox_train_data.csv` |
| Testing Dataset | `roblox_test_data.csv` |
| Text Variable | `steming_data` |
| Target Variable | `Label` |
| Sentiment Categories | Positive, Neutral, Negative |

### Dataset Variables

| Variable | Description |
|----------|-------------|
| `steming_data` | Preprocessed review text used as input for machine learning |
| `Label` | Sentiment category assigned to each review |

---

## Sentiment Classification

The application classifies Roblox reviews into three sentiment categories.

| Rating (Score) | Sentiment |
|----------------|-----------|
| 4 or 5 | Positive |
| 3 | Neutral |
| 1 or 2 | Negative |

### Sentiment Categories

- 😊 **Positive** – Reviews expressing satisfaction, appreciation, or positive experiences.
- 😐 **Neutral** – Reviews expressing neutral opinions or mixed experiences.
- 😠 **Negative** – Reviews expressing dissatisfaction, complaints, or negative experiences.

---

## Machine Learning Models

This project compares three machine learning algorithms for sentiment classification.

### 1. Logistic Regression

Logistic Regression is used as a baseline classification algorithm to predict sentiment categories based on extracted text features.

### 2. Support Vector Machine (SVM)

Support Vector Machine is applied to classify sentiment categories by identifying decision boundaries between text feature representations.

### 3. Random Forest

Random Forest is used as an ensemble classification algorithm that combines multiple decision trees to classify sentiment based on extracted text features.

### Model Selection

The machine learning models are evaluated using classification performance metrics. The model with the highest F1-score is selected as the best-performing model based on the implemented evaluation process.

---

## Dashboard & Application Features

The application consists of several main functionalities.

### 1. Model Training

Provides functionality to train and compare machine learning algorithms.

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- Automated model comparison
- Best model selection based on F1-score

### 2. Sentiment Prediction

Allows users to input Roblox reviews and receive sentiment classification results.

- Text input for Roblox reviews
- Positive, neutral, or negative sentiment prediction
- Prediction probability visualization
- Interactive sentiment result display

### 3. Text Preprocessing Visualization

Displays the text preprocessing stages applied to the review text.

- Text cleaning
- Case folding
- Text normalization
- Stopword removal
- Stemming

### 4. Model Evaluation

Provides evaluation and visualization of machine learning performance.

- Classification evaluation metrics
- Model comparison
- Evaluation visualization
- F1-score-based model selection

### 5. Database Integration

Integrates MySQL database functionality for data management.

- Review data storage
- Evaluation result storage
- Prediction history
- MySQL database integration

### Interactive Features

- Review text input
- Sentiment prediction
- Prediction probability chart
- Preprocessing visualization
- Model training interface
- Model evaluation visualization
- Prediction history storage

---

## Machine Learning Pipeline

The project follows a structured machine learning workflow.

```text
Raw Text
   │
   ▼
[1] Cleaning
    Remove URLs, emojis, symbols, and numbers
   │
   ▼
[2] Case Folding
    Convert text into lowercase
   │
   ▼
[3] Normalization
    Convert slang into standard Indonesian words
   │
   ▼
[4] Stopword Removal
    Remove common words
   │
   ▼
[5] Stemming
    Convert words into their root forms using Sastrawi
   │
   ▼
[6] TF-IDF
    Feature extraction with max 3000 features and n-gram 1-3
   │
   ▼
[7] SMOTE
    Oversampling minority classes
   │
   ▼
[8] PSO
    Feature selection using Particle Swarm Optimization
    (10 particles, 5 iterations)
   │
   ▼
[9] Model Training
    Logistic Regression / SVM / Random Forest
   │
   ▼
[10] Evaluation
     Model selection based on highest F1-score
```

---

## Key Techniques

### 1. Text Preprocessing

Text preprocessing is performed to transform raw review text into a cleaner and more standardized representation.

The preprocessing stages include:

- **Cleaning** – Removing URLs, emojis, symbols, and numbers.
- **Case Folding** – Converting all text into lowercase.
- **Normalization** – Converting informal words or slang into standard Indonesian words.
- **Stopword Removal** – Removing commonly used words that are considered less relevant.
- **Stemming** – Reducing words into their root forms using Sastrawi or a fallback stemming mechanism.

### 2. TF-IDF Feature Extraction

Term Frequency–Inverse Document Frequency (TF-IDF) is used to transform preprocessed review text into numerical feature representations.

The implemented configuration includes:

- Maximum features: 3,000
- N-gram range: 1–3

### 3. SMOTE

Synthetic Minority Over-sampling Technique (SMOTE) is applied to address class imbalance by generating synthetic samples for minority classes during the training process.

### 4. Particle Swarm Optimization (PSO)

Particle Swarm Optimization is used as a feature selection technique to identify an optimized subset of text features.

The implemented configuration includes:

- Number of particles: 10
- Number of iterations: 5

If PSO cannot be executed, the application provides a fallback mechanism using the full TF-IDF feature set, according to the implemented logic.

### 5. Model Evaluation

The machine learning models are evaluated to compare classification performance and determine the best-performing model based on the implemented F1-score evaluation process.

---

## Key Findings & Analytical Insights

The project focuses on evaluating the performance of three machine learning algorithms in classifying Roblox application reviews.

The analytical insights are intended to provide an understanding of the effectiveness of each model in identifying positive, neutral, and negative sentiment.

The main evaluation areas include:

### 1. Algorithm Performance Comparison

Compare Logistic Regression, SVM, and Random Forest to identify differences in classification performance.

### 2. Sentiment Classification Performance

Evaluate how well each algorithm classifies positive, neutral, and negative review categories.

### 3. Class Imbalance Handling

Assess the implementation of SMOTE in addressing class imbalance during the training process.

### 4. Feature Selection Optimization

Explore the application of Particle Swarm Optimization in selecting relevant text features for machine learning classification.

### 5. Best Model Selection

Determine the best-performing algorithm based on the implemented F1-score comparison.

*Actual numerical findings and model performance metrics should be added based on the final evaluation results.*

---

## Methodology

The project follows a structured machine learning workflow.

1. **Data Understanding** – Understanding the dataset structure, review text, sentiment labels, and data distribution.
2. **Data Preparation** – Preparing training and testing datasets for machine learning.
3. **Text Preprocessing** – Cleaning, case folding, normalization, stopword removal, and stemming.
4. **Feature Extraction** – Converting review text into numerical features using TF-IDF.
5. **Class Imbalance Handling** – Applying SMOTE to address minority class representation.
6. **Feature Selection** – Applying Particle Swarm Optimization to optimize feature selection.
7. **Model Training** – Training Logistic Regression, SVM, and Random Forest models.
8. **Model Evaluation** – Comparing model performance using evaluation metrics.
9. **Model Selection** – Selecting the best-performing model based on the highest F1-score.
10. **Application Development** – Developing the interactive Streamlit application.
11. **Database Integration** – Integrating MySQL for storing reviews, evaluation results, and prediction history.
12. **Deployment** – Deploying the application through Streamlit.

---

## Tools & Technical Skills

| Tool | Application |
|------|-------------|
| Python | Machine learning development and text preprocessing |
| Streamlit | Interactive web application development |
| Scikit-learn | Machine learning algorithms and evaluation |
| Imbalanced-learn | SMOTE oversampling |
| PySwarms | Particle Swarm Optimization feature selection |
| Sastrawi | Indonesian stemming |
| Plotly | Interactive data visualization |
| MySQL | Database storage and management |
| MySQL Connector | Python and MySQL integration |
| Joblib | Model and vectorizer serialization |
| VS Code | Development environment |
| XAMPP | Local MySQL database environment |

### Technical Skills Demonstrated

- Natural Language Processing (NLP)
- Text Preprocessing
- Sentiment Analysis
- Machine Learning
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- TF-IDF
- SMOTE
- Particle Swarm Optimization (PSO)
- Model Evaluation
- Data Visualization
- Streamlit Development
- Database Integration
- Python Programming

---

## Data Quality & Limitations

- Sentiment classification depends on the quality and representativeness of the dataset.
- Review text may contain slang, abbreviations, misspellings, and contextual expressions that affect classification accuracy.
- Sentiment labels are derived from rating scores, which may not always fully represent the actual sentiment expressed in review text.
- SMOTE is applied during the training process to address class imbalance.
- PSO is used for feature selection, but its optimization performance depends on the implemented configuration and objective function.
- Model performance should be interpreted based on the evaluation results obtained from the testing dataset.
- Sentiment classification represents text-based predictions and does not necessarily capture every contextual nuance of user opinions.

---

## Project Deliverable

The main deliverable of this project is an interactive Roblox Sentiment Analysis application developed using Streamlit.

The application allows users to train machine learning models, classify Roblox reviews, visualize prediction probabilities, explore text preprocessing stages, and store prediction history through MySQL database integration.

### Web Application Access

**[🎮 Click Here to Access Roblox Sentiment Analysis App](https://taklasifikasidiyas-dpkafelslp84xdji6jhyfy.streamlit.app/)**

---

## Author

**Amanda Diyas Setiyoadi**

Final Project — Sistem Inormasi

Interested in Machine Learning, Natural Language Processing, Data Analytics, and Data Visualization.

---

*Developed as a Final Project — Roblox App Review Sentiment Analysis.*
