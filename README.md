# JOBSHIELD 🛡️
### AI-Powered Fake Job & Internship Detection System

## About the Project

JOBSHIELD is a machine learning-based project developed to identify potentially fake job and internship postings.

Nowadays, it can be difficult to differentiate between genuine job opportunities and fraudulent ones. Through this project, we aim to make that process a little easier by analyzing job descriptions and other job-related details.

The system takes the information provided by the user and predicts whether the job posting is likely genuine or potentially fraudulent.

## Live Website

https://jobshield-om7r.onrender.com

## What can JOBSHIELD do?

- Analyze job descriptions and other job details.
- Identify patterns commonly found in fraudulent job postings.
- Classify a posting as Likely Genuine or Potentially Fraudulent.
- Display the SVM decision score.
- Show some of the text features that influenced the prediction.
- Provide a simple interface for users to test job postings.

## Technologies Used

- Python
- Scikit-learn
- Pandas and NumPy
- TF-IDF
- Linear Support Vector Machine (SVM)
- Gradio
- GitHub
- Render

## Dataset and Model

We used a dataset containing 17,880 job postings, including both genuine and fraudulent postings.

The project uses TF-IDF for text processing and a Linear SVM model for classification. Along with the job description, selected structured details are also considered during prediction.

## Model Performance

The combined model achieved the following results on the test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 98.55% |
| Fraud Precision | 0.85 |
| Fraud Recall | 0.85 |
| Fraud F1-Score | 0.85 |

These results are based on our test dataset. Actual performance may vary when analyzing new job postings.

## Limitations

- The model depends on the dataset used during training.
- Fraudulent postings are fewer than genuine postings in the dataset.
- Words displayed in the model interpretation are only features that influenced the prediction. They are not proof of fraud.
- The SVM decision score should not be understood as a probability.
- The system cannot independently verify whether a company or employer is genuine.
- Predictions on new job postings may not always be accurate.

## Future Improvements

In the future, we would like to improve JOBSHIELD by adding more job posting data, improving the explanation of predictions and exploring ways to verify employers.

## Disclaimer

JOBSHIELD is developed as a student project for identifying potentially fraudulent job postings. Its predictions are intended to assist users and should not be treated as a final decision. Always verify an employer and job opportunity independently.
