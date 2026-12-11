# Machine Learning Project

Machine learning on three types of data (numbers, images, text) with a simple GUI.
Capital University – Team 21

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

`requirements.txt` lists the packages used by the notebooks and the GUI:
numpy, pandas, scikit-learn, matplotlib, seaborn, opencv-python, scikit-image, pillow,
joblib, nltk, openpyxl (to read the Arabic `.xlsx` file) and streamlit.
Use the same library versions for the notebooks and the GUI, because the GUI loads the models
that the notebooks saved.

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
The class folders must be directly inside `datasets/images/flowers/` (the Kaggle zip may contain
an extra nested `flowers/` folder, so move the class folders up if needed).

## How to run the notebooks

Open each notebook in Jupyter and run **Kernel → Restart & Run All** (run the cells from top to bottom).
Each notebook trains all its models (base and bonus) and saves them in `models/`.
A cell near the end of each notebook also writes the test results to `models/metrics.json`,
which the GUI shows in its "Model performance" tables.

1. `part_a_numerical/01_insurance_eda.ipynb` – Part A
2. `part_b_images/part_b_images_v2.ipynb` – Part B
3. `part_c_text/part_c_text.ipynb` – Part C (English)
4. `part_c_text/part_c_arabic.ipynb` – Part C bonus (Arabic)

All splits and models use `random_state=42`, so the results are the same on every run
on the same machine with the same library versions.

Besides the models, the notebooks also create these helper files:

| File / folder | Created by | Purpose |
|---|---|---|
| `datasets/numerical/insurance_test_rows.csv` | Part A | test rows to try in the GUI |
| `datasets/images/flowers_split/` | Part B | copy of the 648 test and 648 validation images (needs some disk space and time) |
| `datasets/text/sms_test_messages.csv` | Part C (English) | test messages to try in the GUI |
| `datasets/text/arabic_test_tweets.csv` | Part C (Arabic) | test tweets to try in the GUI |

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

Notes:

- Linear SVM, K-Means and hard Voting do not give class probabilities, so the GUI shows no confidence value for them.
- The insurance models were trained on ages 18–64 and BMI 16–53, so estimates outside these ranges are less reliable.
- The flower models use hand-made features (HOG, colour and texture), so flower predictions are a demonstration and can be wrong.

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

See "Detailed metrics" below for validation results, per-class scores and confusion matrices.

## Detailed metrics

All numbers below come from the notebook outputs. Models are tuned on the validation set and tested once on the test set.

### Data and splits

| Part | Data after cleaning | Train / Val / Test | Features |
|---|---|---|---|
| A | 1,337 rows (1 duplicate removed) | 935 / 201 / 201 (random, 70/15/15) | 8 columns, one-hot encoding, imputer + scaler |
| B | 4,317 images (daisy 764, dandelion 1,052, rose 784, sunflower 733, tulip 984) | 3,021 / 648 / 648 (stratified); train grows to 6,042 with flip augmentation | 128×128 images, 2,106 features (HOG, colour, texture, centre), scaled, PCA to 564 |
| C | 5,169 messages (403 duplicates removed; ham 4,516, spam 653) | 3,618 / 775 / 776 (stratified) | TF-IDF, 3,000 words |
| C (Arabic) | 1,800 tweets (900 positive, 900 negative) | 1,260 / 270 / 270 (stratified) | TF-IDF, 3,000 words and word pairs |

### Best settings chosen on the validation set

| Part | Model | Best setting | Validation score |
|---|---|---|---|
| A | KNN Regressor | k = 3 | RMSE 5,516.81 |
| A | Gradient Boosting | max_depth = 4, n_estimators = 50, learning rate 0.1 | RMSE 4,674.72 |
| B | Logistic Regression | C = 0.001 | accuracy 0.6312 |
| B | KNN | k = 10, cosine distance, distance weights | accuracy 0.5941 |
| B | K-Means | 30 clusters | accuracy 0.4336, silhouette (train) −0.0453 |
| B | Voting | soft (hard gave 0.625) | accuracy 0.662 |
| B | Random Forest | 300 trees, no depth limit | accuracy 0.5586 |
| B | Softmax from scratch | lr 0.5, 1,000 iterations | accuracy 0.608 (train 0.7623) |
| C | Logistic Regression | C = 100 | spam F1 0.913 |
| C | Linear SVM | C = 10 | spam F1 0.9247 |
| C | Naive Bayes | alpha = 0.01 | spam F1 0.914 |
| C | Voting (hard) | LR + SVM + NB | spam F1 0.913 |
| C | Random Forest | 300 trees, no depth limit | spam F1 0.8686 |
| C (Arabic) | Logistic Regression | C = 10 | accuracy 0.8259 |
| C (Arabic) | Linear SVM | C = 1 | accuracy 0.8259 |
| C (Arabic) | Naive Bayes | alpha = 0.1 | accuracy 0.8407 |
| C (Arabic) | Voting (hard) | LR + SVM + NB | accuracy 0.8259 |
| C (Arabic) | Random Forest | 100 trees, no depth limit | accuracy 0.7889 |

### Part A: validation results

| Model | R² | MAE | RMSE |
|---|---:|---:|---:|
| Gradient Boosting | 0.872 | 2,569.18 | 4,674.72 |
| KNN Regressor (k=3) | 0.822 | 3,403.60 | 5,516.81 |
| Voting (Linear + KNN) | 0.818 | 3,599.92 | 5,576.03 |
| Linear Regression | 0.767 | 4,321.72 | 6,316.68 |
| Linear Regression from scratch | 0.767 | 4,321.72 | 6,316.68 |

The scratch model has the same weights as scikit-learn's Linear Regression (checked in the notebook).

### Part B: per-class results (test set, 648 images)

Support: daisy 115, dandelion 158, rose 117, sunflower 110, tulip 148.

| Model | Class | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Logistic Regression | daisy | 0.636 | 0.591 | 0.613 |
| | dandelion | 0.691 | 0.766 | 0.727 |
| | rose | 0.610 | 0.615 | 0.613 |
| | sunflower | 0.667 | 0.691 | 0.679 |
| | tulip | 0.664 | 0.601 | 0.631 |
| KNN (k=10) | daisy | 0.655 | 0.478 | 0.553 |
| | dandelion | 0.592 | 0.734 | 0.655 |
| | rose | 0.590 | 0.419 | 0.490 |
| | sunflower | 0.558 | 0.527 | 0.542 |
| | tulip | 0.591 | 0.723 | 0.650 |
| K-Means (30 clusters) | daisy | 0.431 | 0.217 | 0.289 |
| | dandelion | 0.500 | 0.557 | 0.527 |
| | rose | 0.362 | 0.291 | 0.322 |
| | sunflower | 0.416 | 0.518 | 0.462 |
| | tulip | 0.454 | 0.561 | 0.502 |
| Soft Voting (LR + KNN) | daisy | 0.729 | 0.609 | 0.664 |
| | dandelion | 0.690 | 0.816 | 0.748 |
| | rose | 0.701 | 0.581 | 0.636 |
| | sunflower | 0.689 | 0.664 | 0.676 |
| | tulip | 0.667 | 0.730 | 0.697 |
| Random Forest | daisy | 0.636 | 0.304 | 0.412 |
| | dandelion | 0.474 | 0.873 | 0.615 |
| | rose | 0.672 | 0.368 | 0.475 |
| | sunflower | 0.708 | 0.418 | 0.526 |
| | tulip | 0.532 | 0.622 | 0.573 |
| Softmax from scratch | daisy | 0.628 | 0.513 | 0.565 |
| | dandelion | 0.606 | 0.797 | 0.689 |
| | rose | 0.643 | 0.538 | 0.586 |
| | sunflower | 0.702 | 0.600 | 0.647 |
| | tulip | 0.610 | 0.635 | 0.623 |

Confusion matrices (rows = true class, columns = predicted class, order: daisy, dandelion, rose, sunflower, tulip):

```
Logistic Regression        KNN (k=10)                 K-Means (30 clusters)
[[ 68  23   9   7   8]     [[ 55  30  10   9  11]     [[ 25  27  15  18  30]
 [ 10 121   6  16   5]      [ 10 116   6  12  14]      [ 17  88   9  17  27]
 [ 10   6  72   8  21]      [  6  17  49  13  32]      [  3  35  34  25  20]
 [  6  10   7  76  11]      [  8  22   5  58  17]      [  5  11  14  57  23]
 [ 13  15  24   7  89]]     [  5  11  13  12 107]]     [  8  15  22  20  83]]

Soft Voting (LR + KNN)     Random Forest              Softmax from scratch
[[ 70  25   5   7   8]     [[ 35  55   9   2  14]     [[ 59  33   7   7   9]
 [  9 129   3  11   6]      [  6 138   3   6   5]      [  7 126   6  13   6]
 [  7  10  68   8  24]      [  1  28  43   5  40]      [  9  14  63   4  27]
 [  3  14   4  73  16]      [  5  35   2  46  22]      [  8  14   4  66  18]
 [  7   9  17   7 108]]     [  8  35   7   6  92]]     [ 11  21  18   4  94]]
```

The scratch Softmax model gives the same predictions as scikit-learn's Logistic Regression on standardized features (100% agreement, accuracy 0.6296).

### Part C: SMS spam, per-class results (test set, 776 messages: 678 ham, 98 spam)

| Model | Class | Precision | Recall | F1 | Macro F1 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | ham | 0.985 | 0.999 | 0.992 | 0.967 |
| | spam | 0.989 | 0.898 | 0.941 | |
| Linear SVM | ham | 0.987 | 0.999 | 0.993 | 0.970 |
| | spam | 0.989 | 0.908 | 0.947 | |
| Naive Bayes (alpha=0.01) | ham | 0.991 | 0.991 | 0.991 | 0.965 |
| | spam | 0.939 | 0.939 | 0.939 | |
| Voting (LR + SVM + NB, hard) | ham | 0.987 | 0.999 | 0.993 | 0.970 |
| | spam | 0.989 | 0.908 | 0.947 | |
| Random Forest | ham | 0.978 | 1.000 | 0.989 | 0.953 |
| | spam | 1.000 | 0.847 | 0.917 | |
| Softmax from scratch | ham | 0.985 | 0.999 | 0.992 | 0.967 |
| | spam | 0.989 | 0.898 | 0.941 | |

Confusion matrices:

| Model | True ham, predicted ham | True ham, predicted spam | True spam, predicted ham | True spam, predicted spam |
|---|---:|---:|---:|---:|
| Logistic Regression | 677 | 1 | 10 | 88 |
| Linear SVM | 677 | 1 | 9 | 89 |
| Naive Bayes | 672 | 6 | 6 | 92 |
| Voting (hard) | 677 | 1 | 9 | 89 |
| Random Forest | 678 | 0 | 15 | 83 |
| Softmax from scratch | 677 | 1 | 10 | 88 |

The scratch Softmax model agrees with Logistic Regression on 99.74% of the test messages.

### Part C bonus: Arabic tweets, per-class results (test set, 270 tweets: 135 negative, 135 positive)

| Model | Class | Precision | Recall | F1 | Macro F1 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | negative | 0.769 | 0.911 | 0.834 | 0.8169 |
| | positive | 0.891 | 0.726 | 0.800 | |
| Linear SVM | negative | 0.772 | 0.904 | 0.833 | 0.8172 |
| | positive | 0.884 | 0.733 | 0.802 | |
| Naive Bayes (alpha=0.1) | negative | 0.814 | 0.874 | 0.843 | 0.8368 |
| | positive | 0.864 | 0.800 | 0.831 | |
| Voting (LR + SVM + NB, hard) | negative | 0.774 | 0.911 | 0.837 | 0.8208 |
| | positive | 0.892 | 0.733 | 0.805 | |
| Random Forest | negative | 0.705 | 0.904 | 0.792 | 0.7582 |
| | positive | 0.866 | 0.622 | 0.724 | |

Confusion matrices:

| Model | True neg, predicted neg | True neg, predicted pos | True pos, predicted neg | True pos, predicted pos |
|---|---:|---:|---:|---:|
| Logistic Regression | 123 | 12 | 37 | 98 |
| Linear SVM | 122 | 13 | 36 | 99 |
| Naive Bayes | 118 | 17 | 27 | 108 |
| Voting (hard) | 123 | 12 | 36 | 99 |
| Random Forest | 122 | 13 | 51 | 84 |

Logistic Regression and Linear SVM both make 49 errors on the test set, and 47 of them are the same tweets.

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