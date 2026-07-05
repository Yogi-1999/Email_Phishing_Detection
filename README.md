# Email Spam and Phishing Detection

A machine-learning application that classifies emails as:

- Legitimate
- Spam / Phishing

The system combines TF-IDF text representation with 40 engineered cybersecurity features.

## Best Model

Linear Support Vector Machine

- Accuracy: 99.60%
- Precision: 99.55%
- Recall: 99.69%
- F1-score: 99.62%

## Project Structure

```text
Email_Phishing_Detection/
├── app.py
├── predictor.py
├── utils.py
├── config.py
├── requirements.txt
├── README.md
├── models/
├── reports/
├── notebooks/
├── data/
└── sample_emails/

