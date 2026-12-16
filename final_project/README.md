# Which Wholesale Customers Should Get the First Call?

Baseem Mokhtarzada, INST414. This analysis extends [my Module 3 post](https://medium.com/inst414-data-science-tech/what-buying-habits-can-tell-a-wholesale-business-about-its-customers-e34d6e9c1e66) and [original clustering code](https://github.com/BsmMokh/wholesale-customer-clustering) with Module 5 classification, repeated validation, spending comparisons and two spreadsheet rules. This folder is self-contained.

## Reproduce the analysis

From this folder, use Python 3.13 in a fresh environment. No credentials or network access are needed once the dependencies are installed.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
python check.py
```

On Windows use `py -3.13 -m venv .venv` and `.venv\Scripts\activate` at a Command Prompt, then the same last three commands. Run checks with assertions enabled. The analysis overwrites the generated CSVs and graphics in `results/`. The check reads the source again, verifies row alignment and group profiles, and uses a second prediction routine with the original class codes to verify the 440 held-out decisions.

## Data and rights

Margarida Cardoso (2013). [Wholesale customers](https://doi.org/10.24432/C5030X). UCI Machine Learning Repository. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive's original CSV is included unchanged as `data/wholesale.csv`. The summaries and figures are derived from those data. No real customer names appear. The new row number is a one-based position after the header.

The files come from [UCI dataset 292](https://archive.ics.uci.edu/dataset/292/wholesale%2Bcustomers). For a fresh copy from the project folder on macOS or Linux, run the following. The analysis checks the extracted CSV hash before it runs.

```sh
curl --fail --location 'https://archive.ics.uci.edu/static/public/292/wholesale%2Bcustomers.zip' --output wholesale.zip
unzip -p wholesale.zip 'Wholesale customers data.csv' > data/wholesale.csv
python analysis.py
python check.py
```

## Reading the results

1. `silhouettes.csv` and `clusters.csv` reproduce the original log1p and standardized K-means fit on all 440 records. Compare k from 2 to 8, Euclidean distance, 50 starts, seed 42. Order clusters by increasing median grocery spending. Cluster 2 contains 54 Horeca accounts and 134 retailers.
2. `confusion.csv` and `all_accounts.csv` hold five-fold out-of-fold channel predictions. Channel 1 is Horeca and 2 is retail. The logistic regression uses the six log-transformed spending amounts, a scaler fit inside each training fold, L2 regularization with C=1, and a shuffled stratified split with seed 42. No geography, row, cluster or channel enters the predictors. Balanced accuracy is (280/298 + 126/142)/2, or 91.3%. Always guessing Horeca gives 50%.
3. `review_54.csv` keeps the Horeca accounts in cluster 2. `shortlist.csv` contains the 18 with a retail score above 0.50. These are channel errors. A retail score is not an estimate of the chance a customer will accept an offer. The two ranking rules sort the 54 by the sum of grocery, milk and detergents/paper or by detergents/paper alone, keeping 18 each. They match 9 and 16 model picks, respectively.
4. `repeat_scores.csv` stores each of the 54 scores in 100 shuffled five-fold runs using seeds 0 to 99, including 42. The clustering stays fixed. The 14 accounts with 100 appearances are the suggested first review group. Four more made the seed-42 list intermittently. `thresholds.csv` holds the three cutoff checks on that split. The runs reuse data and are not independent samples.
5. `profiles.csv` compares medians in the 18 and the other 36. The bundle is the sum of the three proposed categories. Its share divides this by the sum across all six. `figures.py` builds the two plots and the complete shortlist table from the same calculations. The original UCI field name for deli spending is `Delicassen`.

No offers were sent. A test with a control group and current outcome data would be necessary to estimate additional profit.
