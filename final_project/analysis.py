"""Group customers by what they buy and pick accounts to review first."""
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from figures import make_figures

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FEATURES = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
# The proposed offer covers three of the six spending categories.
BUNDLE = ["Grocery", "Milk", "Detergents_Paper"]
SEED = 42
N_REPEATS = 100
HASH = "c3d018c643565b85cee733c4a2ac76dd76e080e857cb23f0ccfcc2e15a6c17ef"


def load_data():
    path = ROOT / "data" / "wholesale.csv"
    # Check that the CSV still matches the original file from UCI.
    if sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError("CSV has changed. See README for the original UCI file.")
    data = pd.read_csv(path)
    # Check for missing values, duplicate rows and negative spending.
    assert data.shape == (440, 8)
    assert list(data.columns) == ["Channel", "Region"] + FEATURES
    assert not data.isna().any().any() and not data.duplicated().any()
    assert (data[FEATURES] >= 0).all().all()
    assert data.Channel.value_counts().to_dict() == {1: 298, 2: 142}
    assert data.Region.value_counts().to_dict() == {1: 77, 2: 47, 3: 316}
    # Row 1 is the first customer after the CSV header.
    data.index = pd.RangeIndex(1, len(data) + 1, name="row")
    return data


def cluster(data, logged):
    # Put all six categories on the same scale before comparing customers.
    x = StandardScaler().fit_transform(logged)
    # Try 2 through 8 groups. A higher silhouette score means clearer groups.
    models = {k: KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(x)
              for k in range(2, 9)}
    quality = pd.Series({k: silhouette_score(x, m.labels_) for k, m in models.items()},
                        name="silhouette")
    quality.to_csv(OUT / "silhouettes.csv", index_label="k")
    best = quality.idxmax()
    labels = models[best].labels_
    # Call the group with the lowest median grocery spending group 1.
    order = data.groupby(labels).Grocery.median().sort_values().index
    groups = pd.Series(labels, index=data.index).map(dict(zip(order, range(1, best+1))))
    groups.name = "cluster"
    counts = pd.crosstab(groups, data.Channel).rename(columns={1: "Horeca", 2: "Retail"})
    summary = pd.concat([groups.value_counts().rename("accounts"), counts,
                         data.groupby(groups)[FEATURES].median()], axis=1).sort_index()
    summary.to_csv(OUT / "clusters.csv", index_label="cluster")
    print("Best k and silhouette:", best, quality[best])
    print(summary.to_string())
    return groups


def held_out_scores(x, retail, seed):
    # Split customers into five groups with a similar mix of business types.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = np.full(len(x), np.nan)
    folds = np.zeros(len(x), dtype=int)
    # Train on four groups and predict the fifth. Each group takes a turn.
    for fold, (train, test) in enumerate(cv.split(x, retail), start=1):
        assert not np.intersect1d(train, test).size and not folds[test].any()
        # Calculate the spending averages and scales using only the training rows.
        model = make_pipeline(StandardScaler(), LogisticRegression(
            solver="lbfgs", C=1.0, max_iter=1000))
        model.fit(x[train], retail[train])
        assert list(model.classes_) == [0, 1]
        # The second column gives the model's score for retail.
        scores[test] = model.predict_proba(x[test])[:, 1]
        folds[test] = fold
    assert (folds > 0).all() and np.isfinite(scores).all()
    return scores, folds


def main():
    OUT.mkdir(exist_ok=True)
    d = load_data()
    # Taking the log of 1 plus each amount reduces the effect of large yearly totals.
    logged = np.log1p(d[FEATURES].to_numpy(dtype=float))
    # UCI uses 2 for retail. Our model uses 1 for retail and 0 for Horeca.
    retail = (d.Channel == 2).to_numpy(dtype=int)
    d["cluster"] = cluster(d, logged)
    d["recorded"] = d.Channel.map({1: "Horeca", 2: "Retail"})
    d["retail_score"], d["test_fold"] = held_out_scores(logged, retail, SEED)
    pred = (d.retail_score > 0.5).astype(int)
    d["prediction"] = pred.map({0: "Horeca", 1: "Retail"})
    d["bundle"] = d[BUNDLE].sum(axis=1)
    d["bundle_share"] = d.bundle / d[FEATURES].sum(axis=1)
    # Start with the 54 hotels, restaurants and cafés in the grocery-heavy group.
    d["candidate"] = (d.Channel == 1) & (d.cluster == 2)
    # Keep the 18 that the model mistook for retailers.
    d["shortlist"] = d.candidate & (pred == 1)

    # Compare the model's guesses with the business types in the CSV.
    matrix = confusion_matrix(retail, pred, labels=[0, 1])
    pd.DataFrame(matrix, index=["Horeca", "Retail"], columns=["Predicted Horeca",
                 "Predicted retail"]).to_csv(OUT / "confusion.csv", index_label="Recorded")
    print("Confusion matrix (Horeca first):", matrix)
    # Give both business types equal weight. The baseline always guesses Horeca.
    print("Balanced accuracy (baseline, model):",
          balanced_accuracy_score(retail, np.zeros_like(retail)),
          balanced_accuracy_score(retail, pred))

    # Keep the same 54 candidates and change the training groups 100 times.
    repeated = np.stack([held_out_scores(logged, retail, i)[0] for i in range(N_REPEATS)])
    # Using seed 42 again should give us the original scores.
    np.testing.assert_allclose(repeated[SEED], d.retail_score)
    d["retail_calls_of_100"] = (repeated > .5).sum(axis=0)
    repeated_candidates = repeated[:, d.candidate.values]
    totals = (repeated_candidates > .5).sum(axis=1)
    repeat_df = pd.DataFrame(repeated_candidates, columns=["row_" + str(i)
                             for i in d.index[d.candidate]])
    repeat_df.insert(0, "list_size", totals)
    repeat_df.to_csv(OUT / "repeat_scores.csv", index_label="seed")

    # Compare two simple ways to pick the same number of accounts.
    # Rank by spending on all three products or just detergents and paper.
    candidates = d[d.candidate].copy()
    n = int(candidates.shortlist.sum())
    rank_methods = {"bundle": "top_bundle", "Detergents_Paper": "top_paper"}
    for key, name in rank_methods.items():
        candidates[name] = candidates.index.isin(candidates.nlargest(n, key).index)
    # Put customers who made the list most often at the top.
    short = candidates[candidates.shortlist].sort_values(
        ["retail_calls_of_100", "row"], ascending=[False, True])
    other = candidates[~candidates.shortlist]
    # Compare typical spending for the 18 picks and the other 36 customers.
    measures = FEATURES + ["bundle", "bundle_share"]
    profiles = pd.DataFrame({"shortlist": short[measures].median(),
                             "other": other[measures].median()})
    profiles.to_csv(OUT / "profiles.csv", index_label="category")
    print(profiles.to_string())
    print("Range of list sizes:", totals.min(), totals.max())
    print("Rule overlap (bundle, paper):", short[["top_bundle", "top_paper"]].sum().tolist())
    print("Rows flagged 100 times:", short.index[short.retail_calls_of_100.eq(100)].tolist())
    print("Rows that changed:", candidates.retail_calls_of_100.between(1, 99).sum())

    # See how many customers make the list if we change the retail score cutoff.
    thresholds = [.4, .5, .6]
    pd.DataFrame({"threshold": thresholds, "accounts": [
        (candidates.retail_score > t).sum() for t in thresholds]}).to_csv(
            OUT / "thresholds.csv", index=False)
    d.to_csv(OUT / "all_accounts.csv")
    candidates.to_csv(OUT / "review_54.csv")
    short[["recorded", "prediction", *BUNDLE, "bundle", "retail_score",
           "retail_calls_of_100", "top_bundle", "top_paper"]].to_csv(OUT / "shortlist.csv")
    make_figures(OUT, profiles, short, candidates)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
