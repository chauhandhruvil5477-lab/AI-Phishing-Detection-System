# 🛡️ AI-Based Phishing Detection System

An Artificial Intelligence and Machine Learning-based web application that detects phishing URLs and classifies them as **Phishing** or **Legitimate** using a trained Random Forest model.

## 📌 Project Overview

Phishing websites are commonly used to steal sensitive information such as passwords and banking details.

This project uses Machine Learning techniques to analyze URL characteristics and identify potentially malicious URLs.

The application provides a simple and user-friendly interface built with Streamlit.

## 🚀 Features

- Detects phishing and legitimate URLs.
- Uses a trained Random Forest classifier.
- Extracts 19 URL-based features.
- Provides instant prediction results.
- Displays prediction confidence.
- Simple Streamlit web interface.
- Works offline without visiting submitted URLs.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib

## 📂 Project Structure

```text
AI-Phishing-Detection-System/
│
├── app/
│   └── app.py
│
├── data/
│   └── PhiUSIIL_Phishing_URL_Dataset.csv
│
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
│
├── report/
│   ├── AI_Phishing_Detection_Project_Report.pdf
│   └── Evaluation Charts and Screenshots
│
├── src/
│   ├── feature_extraction.py
│   └── train_model.py
│
├── requirements.txt
└── README.md
```

## 📊 Model Performance

The Random Forest model achieved the following results on the held-out test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 99.74% |
| Precision (Phishing) | 99.89% |
| Recall (Phishing) | 99.51% |
| F1-Score (Phishing) | 99.70% |

*Note: These results are based on the selected dataset and test split. They do not guarantee the same performance on all real-world URLs.*

## ⚙️ Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/chauhandhruvil5477-lab/AI-Phishing-Detection-System.git
```

### 2. Open the Project Folder

```bash
cd AI-Phishing-Detection-System
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app/app.py
```

### 5. Open the Application

Open the local URL displayed in your terminal:

```text
http://localhost:8501
```

## 📸 Project Screenshots

Application screenshots and model evaluation results are available in the `report/` folder.

## 📄 Project Report

The complete project report, including methodology, architecture, evaluation results, limitations, and screenshots, is available in:

`report/AI_Phishing_Detection_Project_Report.pdf`

## ⚠️ Limitations

- Predictions depend on the dataset and extracted URL features.
- The application does not visit or verify the actual website.
- A prediction is not a guarantee that a website is safe or malicious.

## 🎓 Academic Project

**Project Name:** AI-Based Phishing Detection System  
**Domain:** Artificial Intelligence and Machine Learning  
**Application:** Cybersecurity  
**Interface:** Streamlit

## 🌐 Live Project Demo

Try the application online:

https://ai-phishing-detection-system-owwvqydmhf8axeotpvgswj.streamlit.app/
---

**Developed for academic learning and cybersecurity awareness.**
