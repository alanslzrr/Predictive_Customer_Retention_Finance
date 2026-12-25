# Credit Card Customer Churn Prediction

**Identify the customers who are likely to close their credit card account.**

This project comes from the need to recognise the customers at risk before they leave, while there is still time to act. Its main value is a selection precise enough to focus a retention campaign: in the test data, the model finds 325 of the 368 customers who left, with 26 false alarms.

The task is a binary classification. The project is a single notebook, written in Spanish, that explores and cleans 10,127 customer records and compares four classifiers: LightGBM, random forest, decision tree and Gaussian naive Bayes. The selected LightGBM model reaches 97.0% accuracy on a held-out split where always predicting "no churn" gives 83.8%, and finds 325 of the 368 customers who left.

**Technologies:** Python, pandas, scikit-learn, LightGBM, imbalanced-learn, Matplotlib, seaborn, Plotly, Jupyter.

<p align="center">
  <img src="docs/images/model_comparison.png" alt="Bar chart of precision and recall for the churn class: LightGBM 92.6% and 88.3%, decision tree 80.5% and 80.7%, random forest 73.3% and 94.6%, naive Bayes 61.9% and 65.8%" width="760">
</p>

## Results

Metrics saved in the notebook for the test split of 2,276 customers. Precision, recall and F1 refer to the churn class.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| LightGBM, tuned with grid search | 97.0% | 92.6% | 88.3% | 90.4% | 0.993 |
| Decision tree | 93.7% | 80.5% | 80.7% | 80.6% | 0.885 |
| Random forest, trained on undersampled data | 93.5% | 73.3% | 94.6% | 82.6% | 0.986 |
| Gaussian naive Bayes | 87.9% | 61.9% | 65.8% | 63.8% | 0.872 |
| Majority-class baseline | 83.8% | – | 0% | – | 0.5 |

LightGBM produces 26 false alarms and misses 43 churned customers. The random forest misses fewer, but about one in four of its churn predictions is wrong. In five-fold cross-validation on the training split, LightGBM obtains a mean accuracy of 97.0% with a standard deviation of 0.25 points; these are the same folds that selected its hyperparameters.

The transaction amount, its change between quarters and the number of transactions are the three most used variables in LightGBM.

## Method

1. **Cleaning.** Categories are encoded as integers. Unknown income is replaced with the most frequent category and unknown education is kept as its own category.
2. **Outliers.** Rows outside 1.5 interquartile ranges in three variables, or with a quarterly transaction ratio above 1.75, are removed. This leaves 9,102 rows.
3. **Features.** Twelve standardised variables on account activity and credit are used. Demographic variables and card type are discarded.
4. **Training.** The data are divided 75/25. The random forest is trained on a balanced undersample. LightGBM is tuned over 81 parameter combinations with five-fold cross-validation.

A last section, unrelated to the models, assigns random US postal codes to the customers and geocodes them as an API exercise.

## Getting started

Python 3.12 or later is required.

```bash
git clone https://github.com/alanslzrr/Predictive_Customer_Retention_Finance.git
cd Predictive_Customer_Retention_Finance
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook customer_retention.ipynb
```

Run the cells up to section 7.1. The notebook downloads the data from Google Drive; `Data_Credit_Card.csv` is an identical copy. With the pinned versions and Python 3.12, a complete run up to that section reproduced the LightGBM and naive Bayes figures exactly. The random forest and the decision tree have no fixed seed and vary slightly. The run writes five model files (`*.p1`, `*.p`) to the root of the repository.

The postal code section no longer runs: `uszipcode` fails with current versions of `sqlalchemy_mate`, `folium` no longer accepts the map tiles requested, and geocoding requires an OpenCage key.

## Limitations

- **Preprocessing before the split.** Outlier limits and the scaler are computed on all rows, including the test rows. Outliers are also removed from the test split, so the metrics do not cover unusual customers. The removed rows are 10% of the data and include 169 of the 1,627 churned customers.
- **Test split used for decisions.** The four models and the number of trees in the random forest were compared on the same split that provides the reported metrics. According to a note in the notebook, outlier removal was also added after a first training, because it improved precision. There is no additional untouched test set.
- **Possible temporal leakage.** The strongest variables summarise activity over twelve months. The dataset has no dates, so it is not possible to check that this activity precedes the decision to leave.
- **Outdated comments.** Some notes in the notebook quote figures from earlier runs, and the comments on the correlations and on several box plots exchange the two classes. The saved outputs are the reference.

## Data, authorship and licence

The data are the public [Credit Card customers](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) dataset from Kaggle, published there as CC0, without its last two columns.

Developed by Alan Salazar in 2023. The code is released under the [MIT License](LICENSE), which does not cover the dataset.
