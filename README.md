# Machine Learning Project

Machine learning on three types of data (numbers, images, text) with a simple GUI.
Capital University – Team [TEAM NUMBER] 

| Part | Problem | Dataset | Models |
|---|---|---|---|
| A | Regression (insurance charges) | Medical Insurance Cost (Kaggle) | Linear Regression, KNN Regressor |
| B | Image classification (5 flowers) | Flowers Recognition (Kaggle) | Logistic Regression, KNN, K-Means |
| C | Text classification (spam / ham) | SMS Spam Collection (UCI) | Logistic Regression, Linear SVM |
| C (bonus) | Arabic sentiment | AJGT Arabic tweets | Logistic Regression, Linear SVM, Naive Bayes, Random Forest, Voting |
| D | GUI | – | Loads all saved models |

Bonuses: ensemble models, implementation from scratch (NumPy), Arabic text.

## Project structure

```
project/
├── part_a_numerical/   01_insurance_eda.ipynb
├── part_b_images/      part_b_images.ipynb
├── part_c_text/        part_c_text.ipynb, part_c_arabic.ipynb
├── gui/                app.py
├── models/             saved models (.pkl)
├── datasets/           data (see "Datasets")
├── README.md
└── requirements.txt
```

## Installation

Python 3.12.10 is recommended.

```
pip install -r requirements.txt
```

The text notebooks use NLTK stopwords. They download them automatically
(`nltk.download("stopwords")`), so an internet connection is needed the first time.

## Datasets

Put the data in the `datasets/` folder. Use the original, raw data.

|| Part | Download link | Put it here |
|---|---|---|
| A | [Medical Insurance Cost (Kaggle)](https://www.kaggle.com/datasets/mirichoi0218/insurance) | `datasets/numerical/insurance.csv` |
| B | [Flowers Recognition (Kaggle)](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) (not uploaded, too large) | `datasets/images/flowers/` (one folder per class) |
| C | [SMS Spam Collection (UCI)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | `datasets/text/SMSSpamCollection` |
| C (Arabic) | [AJGT Arabic tweets](https://github.com/komari6/Arabic-twitter-corpus-AJGT) | `datasets/text/AJGT.xlsx` |

The flowers folder must contain one sub-folder per class: daisy, dandelion, rose, sunflower, tulip.

## How to run the notebooks

Open each notebook in Jupyter and run **Kernel → Restart & Run All** (run the cells from top to bottom).
Each notebook trains the models and saves them in `models/`.

1. `part_a_numerical/01_insurance_eda.ipynb` – Part A
2. `part_b_images/part_b_images.ipynb` – Part B
3. `part_c_text/part_c_text.ipynb` – Part C (English)
4. `part_c_text/part_c_arabic.ipynb` – Part C bonus (Arabic)

All splits and models use `random_state=42`, so the results are the same on every run.

## How to launch the GUI

The notebooks must be run first (or the `models/` folder must contain the `.pkl` files). Then, from the project root:

```
streamlit run gui/app.py
```

The GUI has 4 tabs: insurance cost, flower recognition, SMS spam filter, and Arabic sentiment.
It only loads the saved models and never retrains.

## Main results (test set)

| Part | Model | Result |
|---|---|---|
| A | Linear Regression | R² = 0.777 |
| A | KNN Regressor (k=3) | R² = 0.826 |
| B | Logistic Regression | Accuracy = 0.472 |
| B | KNN (k=23,cosine) | Accuracy = 0.460 |
| B | K-Means (30 clusters) | Accuracy = 0.324, silhouette ≈ -0.04 |
| B | Soft Voting (LR + KNN) | Accuracy = 0.522|
| C | Logistic Regression | Accuracy = 0.9858 |
| C | Linear SVM | Accuracy = 0.9871 |
| C (Arabic) | Logistic Regression / Linear SVM | Accuracy = 0.8185 |


See the project report for the full metrics, confusion matrices and discussion.

## Team

| Name | Student ID | Contribution |
|---|---|---|
| Isra Abdalla Hassan Babiker | 212401671 | Text processing (Part C) |
| Toga Mohamed Abdalla Hemt | 212401677 | Text processing (Part C) |
| Bayan Nader Abdalarazig | 212377498 | GUI (Part D) |
| Hassan Mohamed Hassan Mustafa | 212400302 | Image processing (Part B) |
| Ammar Mohamed Abdalmajeed Othman | 212377504 | Image processing (Part B) |
| Israa Naser Mustafa Abdalwahed | 212400138 | Numerical data (Part A) |
| Shahd Khaled Fathy Seid | 212400525 | Numerical data (Part A) |


