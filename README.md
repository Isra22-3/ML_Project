# Machine Learning Project

Machine learning on three types of data (numbers, images, text) with a simple GUI.
Capital University – Team [TEAM NUMBER]

| Part | Problem | Dataset | Base models | Bonus models |
|---|---|---|---|---|
| A | Regression (insurance charges) | Medical Insurance Cost (Kaggle) | Linear Regression, KNN Regressor | Voting, Gradient Boosting, Linear Regression from scratch |
| B | Image classification (5 flowers) | Flowers Recognition (Kaggle) | Logistic Regression, KNN, K-Means | Soft Voting, Random Forest, Softmax Regression from scratch |
| C | Text classification (spam / ham) | SMS Spam Collection (UCI) | Logistic Regression, Linear SVM | Naive Bayes, Voting, Random Forest, Softmax Regression from scratch |
| C (bonus) | Arabic sentiment | AJGT Arabic tweets | – | Logistic Regression, Linear SVM, Naive Bayes, Random Forest, Voting |
| D | GUI | – | – | Loads all saved models |

Bonuses: ensemble models, implementation from scratch (NumPy), Arabic text.

## Project structure

```
project/
├── part_a_numerical/   01_insurance_eda.ipynb
├── part_b_images/      part_b_images_v2.ipynb
├── part_c_text/        part_c_text.ipynb, part_c_arabic.ipynb
├── gui/                app.py
├── models/             saved models (.pkl) and metrics.json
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

| Part | Download link | Put it here |
|---|---|---|
| A | [Medical Insurance Cost (Kaggle)](https://www.kaggle.com/datasets/mirichoi0218/insurance) | `datasets/numerical/insurance.csv` |
| B | [Flowers Recognition (Kaggle)](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) (not uploaded, too large) | `datasets/images/flowers/` (one folder per class) |
| C | [SMS Spam Collection (UCI)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | `datasets/text/SMSSpamCollection` |
| C (Arabic) | [AJGT Arabic tweets](https://github.com/komari6/Arabic-twitter-corpus-AJGT) | `datasets/text/AJGT.xlsx` |

The flowers folder must contain one sub-folder per class: daisy, dandelion, rose, sunflower, tulip.

## How to run the notebooks

Open each notebook in Jupyter and run **Kernel → Restart & Run All** (run the cells from top to bottom).
Each notebook trains all its models (base and bonus) and saves them in `models/`.
The last cell of each notebook also writes the test results to `models/metrics.json`,
which the GUI shows in its "Model performance" tables.

1. `part_a_numerical/01_insurance_eda.ipynb` – Part A
2. `part_b_images/part_b_images_v2.ipynb` – Part B
3. `part_c_text/part_c_text.ipynb` – Part C (English)
4. `part_c_text/part_c_arabic.ipynb` – Part C bonus (Arabic)

All splits and models use `random_state=42`, so the results are the same on every run.

## How to launch the GUI

The notebooks must be run first (or the `models/` folder must contain the `.pkl` files). Then, from the project root:

```
streamlit run gui/app.py
```

The GUI has 4 tabs: insurance cost, flower recognition, SMS spam filter, and Arabic sentiment.
Each tab has a **Model** dropdown with every model trained for that task, bonus models included:

| Tab | Models in the dropdown |
|---|---|
| Insurance cost | Gradient Boosting, KNN Regressor, Linear Regression, Voting, Linear Regression from scratch |
| Flower recognition | Voting, Logistic Regression, KNN, Random Forest, Softmax Regression from scratch, K-Means |
| SMS spam filter | Linear SVM, Logistic Regression, Naive Bayes, Voting, Random Forest, Softmax Regression from scratch |
| Arabic sentiment | Linear SVM, Logistic Regression, Naive Bayes, Voting, Random Forest |

The GUI only loads the saved models and never retrains. If a bonus model file is missing from `models/`,
that model is left out of the dropdown and its file name is listed in the sidebar.
Restart Streamlit after the notebooks save new models, because the GUI caches them.

## Main results (test set)
### Part A: Insurance (regression)

| Model | Type | R² | MAE | RMSE |
|---|---|---:|---:|---:|
| Linear Regression | Base | 0.777 | 4,041.91 | 6,162.78 |
| KNN Regressor (k=3) | Base | 0.826 | 3,270.54 | 5,451.26 |
| Voting (Linear + KNN) | Bonus | 0.827 | 3,334.08 | 5,428.22 |
| **Gradient Boosting** | Bonus | **0.875** | **2,506.16** | **4,623.07** |
| Linear Regression from scratch | Bonus | 0.777 | 4,041.91 | 6,162.78 |

### Part B: Flowers (5 classes)

| Model | Type | Accuracy | Macro F1 |
|---|---|---:|---:|
| Logistic Regression | Base | 0.6574 | 0.6524 |
| KNN (k=10, cosine) | Base | 0.5941 | 0.5781 |
| K-Means (30 clusters) | Base | 0.4429 | 0.4203 |
| **Soft Voting (LR + KNN)** | Bonus | **0.6914** | **0.6839** |
| Random Forest | Bonus | 0.5463 | 0.5201 |
| Softmax Regression from scratch | Bonus | 0.6296 | 0.6217 |

K-Means silhouette score: −0.0453 (train), −0.0674 (test).

### Part C: SMS spam

| Model | Type | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Base | 0.9858 | 0.9888 | 0.8980 | 0.9412 |
| **Linear SVM** | Base | **0.9871** | 0.9889 | 0.9082 | **0.9468** |
| Naive Bayes (alpha=0.01) | Bonus | 0.9845 | 0.9388 | 0.9388 | 0.9388 |
| **Voting (LR + SVM + NB, hard)** | Bonus | **0.9871** | 0.9889 | 0.9082 | **0.9468** |
| Random Forest | Bonus | 0.9807 | 1.0000 | 0.8469 | 0.9171 |
| Softmax Regression from scratch | Bonus | 0.9858 | 0.9888 | 0.8980 | 0.9412 |

### Part C bonus: Arabic tweets (positive / negative)

| Model | Type | Accuracy | Positive precision | Positive recall | Positive F1 | Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Bonus | 0.8185 | 0.8909 | 0.7259 | 0.8000 | 0.8169 |
| Linear SVM | Bonus | 0.8185 | 0.8839 | 0.7333 | 0.8016 | 0.8172 |
| **Naive Bayes (alpha=0.1)** | Bonus | **0.8370** | 0.8640 | 0.8000 | 0.8308 | **0.8368** |
| Voting (LR + SVM + NB, hard) | Bonus | 0.8222 | 0.8919 | 0.7333 | 0.8049 | 0.8208 |
| Random Forest | Bonus | 0.7630 | 0.8660 | 0.6222 | 0.7241 | 0.7582 |


See the project report for the full metrics, confusion matrices and discussion.

## Team

| Name | Student ID | Contribution |
|---|---|---|
| Isra Abdalla Hassan Babiker | 212401671 | Text processing (Part C(Arabic)) |
| Toga Mohamed Abdalla Hemt | 212401677 | Text processing (Part C(English)) |
| Bayan Nader Abdalarazig | 212377498 | GUI (Part D) |
| Hassan Mohamed Hassan Mustafa | 212400302 | Image processing (Part B) |
| Ammar Mohamed Abdalmajeed Othman | 212377504 | Image processing (Part B) |
| Israa Naser Mustafa Abdalwahed | 212400138 | Numerical data (Part A) |
| Shahd Khaled Fathy Seid | 212400525 | Numerical data (Part A) |