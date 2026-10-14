# Author Gender Identification from Text

A Python machine-learning project that predicts a **label provided in a dataset** from writing-style features. It compares Logistic Regression, Support Vector Machine (SVM), and Random Forest.

> **Important:** This is an educational text-classification project, not a reliable way to determine a real person's gender. Writing-style patterns are imperfect and can reflect dataset bias. Use only data you have permission to use, and describe predictions as model outputs rather than facts about a person.

## Project structure

```text
author-gender-identification/
├── author_gender/
│   ├── __init__.py
│   └── features.py
├── data/
│   └── README.md
├── models/                 # Saved models are written here after training
├── train.py
├── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 1. Requirements

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 2. Prepare your dataset

Create a CSV file such as `data/dataset.csv` with two columns:

```csv
text,gender
"Example writing sample one goes here",label_a
"Another writing sample goes here",label_b
```

- `text`: the text sample.
- `gender`: the dataset's existing class label.
- Each row should contain one sample.
- Use a dataset you are allowed to use and follow its licence and documentation.
- Do not put personal identifying information in a public repository.
- Aim for enough examples in each class for a meaningful train/test split.

The example labels above are placeholders, not a real dataset. This repository does **not** include a real training dataset. Without your original dataset, the original 85.1% result cannot be reproduced or verified.

## 3. Train and compare the models

```bash
python train.py --data data/dataset.csv --text-column text --label-column gender
```

If your CSV uses different column names, change the arguments. For example:

```bash
python train.py --data data/dataset.csv --text-column writing --label-column author_gender
```

The script:
1. checks and cleans the required columns;
2. creates a stratified train/test split when possible;
3. extracts writing-style features;
4. trains Logistic Regression, SVM, and Random Forest;
5. prints accuracy, precision, recall, F1-score, and a confusion matrix;
6. saves each fitted model under `models/`.

The test metrics depend on the dataset and split. Do not report a score until you have run the experiment and recorded the result. For a stronger evaluation, use cross-validation on the training data and keep the final test set untouched until the end.

## 4. Predict a label for a new text sample

After training, use one of the saved models:

```bash
python predict.py --model models/logistic_regression.joblib --text "Your sample text goes here."
```

Other model paths:
- `models/svm.joblib`
- `models/random_forest.joblib`

Predictions are statistical outputs learned from the dataset. They should not be treated as definitive statements about a real person's gender.

## 5. Features used

The feature extractor uses writing-style statistics such as:
- character, word, and sentence counts;
- average word and sentence lengths;
- uppercase and digit ratios;
- punctuation ratios;
- frequencies of selected function words.

These are style-based features, not semantic understanding. They can be affected by text length, language, genre, author identity, and dataset construction.

## 6. How to describe this project in an interview

> “I built a text-classification pipeline using Python and Scikit-learn. I extracted writing-style features from text and compared Logistic Regression, SVM, and Random Forest. I evaluated the models on a held-out test set using accuracy, precision, recall, F1-score, and a confusion matrix. The results depend on the dataset and evaluation setup.”

Only mention the 85.1% accuracy from your resume if you can reproduce it using the original dataset and evaluation procedure. Otherwise, state the newly measured result accurately.

## 7. Push it to GitHub

Create an empty repository on GitHub, then run these commands from this project folder:

```bash
git init
git add .
git commit -m "Rebuild author gender text classification project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/author-gender-identification.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username and use the actual repository URL GitHub provides. Do not commit private datasets, credentials, or large model files unless you have checked the applicable permissions and repository policy.

## Limitations

- The project does not ship with the original dataset.
- Accuracy cannot be guaranteed and may differ from the result in a previous version.
- Dataset bias and class imbalance can make metrics misleading.
- Writing style does not reliably establish an individual's gender.
