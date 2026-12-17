"""Check the report's numbers against the original data and saved results."""
import csv
from pathlib import Path
from collections import Counter
from statistics import median
from math import isclose
import numpy as np
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

root = Path(__file__).resolve().parent


def read(name):
    with (root / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


# Each assert stops the script if a result doesn't match what we expect.
source = read("data/wholesale.csv")
rows = read("results/all_accounts.csv")
candidates = read("results/review_54.csv")
short = read("results/shortlist.csv")

# Make sure all 440 customers are still here and the group sizes match the report.
assert len(rows) == len(source) == 440
assert Counter((r["cluster"],r["recorded"]) for r in rows) == {
    ("1","Horeca"):244, ("1","Retail"):8, ("2","Horeca"):54, ("2","Retail"):134}

# Match each saved row to the original and add up the three categories again.
for i, (raw, result) in enumerate(zip(source, rows), 1):
    assert i == int(result["row"]) and all(result[k] == v for k,v in raw.items())
    assert result["recorded"] == {"1":"Horeca", "2":"Retail"}[raw["Channel"]]
    assert int(result["bundle"]) == sum(int(raw[k]) for k in ("Grocery","Milk","Detergents_Paper"))

# Check the two customers in the opening chart. Python starts counting at 0,
# so row 421 in the report is at position 420 in the list.
assert [rows[i-1]["bundle"] for i in (421,254)] == ["25311","25290"]
assert [source[i-1]["Detergents_Paper"] for i in (421,254)] == ["6818","363"]

# Skip Channel and Region so the model sees only the six spending amounts.
X = np.log1p(np.array([list(r.values())[2:] for r in source], dtype=int))
# Keep the original codes here. UCI uses 1 for Horeca and 2 for retail.
y = np.array([r["Channel"] for r in source], dtype=int)
# Let scikit-learn handle the five splits and compare each prediction with analysis.py.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pred = cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)), X, y, cv=cv)
assert np.array_equal(pred, [1 if r["prediction"]=="Horeca" else 2 for r in rows])
# Each pair is (actual business type, predicted business type).
assert Counter(zip(y,pred)) == {(1,1):280,(1,2):18,(2,1):16,(2,2):126}
# Balanced accuracy is the average of the two groups' correct prediction rates.
assert round(100*(280/298+126/142)/2,1) == 91.3

# The shortlist should contain exactly the Horeca accounts predicted as retail.
ids = {int(r["row"]) for r in short}
assert ids == set(np.where((y==1)&(pred==2))[0]+1)
assert (len(candidates),len(ids)) == (54,18)
# Lowering the cutoff should add accounts. Raising it should remove some.
assert [sum(float(r["retail_score"])>t for r in candidates) for t in (.4,.5,.6)] == [27,18,16]

# Count how many times each account made the list across all 100 runs.
reps = read("results/repeat_scores.csv")
assert len(reps)==100
assert min(int(r["list_size"]) for r in reps)==17 and max(int(r["list_size"]) for r in reps)==24
for c in candidates:
    assert int(c["retail_calls_of_100"]) == sum(float(r["row_"+c["row"]])>.5 for r in reps)

# Of the 54 accounts, 14 always made the list, 15 sometimes did and 25 never did.
always = {int(r["row"]) for r in candidates if int(r["retail_calls_of_100"])==100}
assert len(always)==14 and always.issubset(ids)
assert sum(0<int(r["retail_calls_of_100"])<100 for r in candidates)==15
assert sum(int(r["retail_calls_of_100"])==0 for r in candidates)==25

# Check how many of the model's 18 picks each spending rule also picked.
for k, n in [("bundle",9),("Detergents_Paper",16)]:
    top = {int(r["row"]) for r in sorted(candidates,key=lambda r:-int(r[k]))[:18]}
    assert len(top & ids)==n
    if k=="Detergents_Paper":
        # This rule found all 14 regular picks and swapped two other accounts.
        assert always <= top and top-ids=={67,209} and ids-top=={31,435}

# Recalculate each group's median spending and compare it with the saved table.
for p in read("results/profiles.csv"):
    for grp,flag in [("shortlist",True), ("other",False)]:
        vals=[float(r[p["category"]]) for r in candidates if (int(r["row"]) in ids)==flag]
        assert isclose(median(vals),float(p[grp]))
print("Verified input alignment, example totals, 440 predictions, group counts, medians, thresholds, list stability and ranking comparisons.")
