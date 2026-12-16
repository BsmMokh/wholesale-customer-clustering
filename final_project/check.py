"""Independent cross-check of the saved results, using the source rows and a second CV API."""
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

source = read("data/wholesale.csv")
rows = read("results/all_accounts.csv")
candidates = read("results/review_54.csv")
short = read("results/shortlist.csv")
assert len(rows) == len(source) == 440
assert Counter((r["cluster"],r["recorded"]) for r in rows) == {
    ("1","Horeca"):244, ("1","Retail"):8, ("2","Horeca"):54, ("2","Retail"):134}
for i, (raw, result) in enumerate(zip(source, rows), 1):
    assert i == int(result["row"]) and all(result[k] == v for k,v in raw.items())
    assert result["recorded"] == {"1":"Horeca", "2":"Retail"}[raw["Channel"]]
    assert int(result["bundle"]) == sum(int(raw[k]) for k in ("Grocery","Milk","Detergents_Paper"))
assert [rows[i-1]["bundle"] for i in (421,254)] == ["25311","25290"]
assert [source[i-1]["Detergents_Paper"] for i in (421,254)] == ["6818","363"]

# Independently predict labels using UCI's original 1/2 coding and sklearn's cross_val_predict.
X = np.log1p(np.array([list(r.values())[2:] for r in source], dtype=int))
y = np.array([r["Channel"] for r in source], dtype=int)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pred = cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)), X, y, cv=cv)
assert np.array_equal(pred, [1 if r["prediction"]=="Horeca" else 2 for r in rows])
assert Counter(zip(y,pred)) == {(1,1):280,(1,2):18,(2,1):16,(2,2):126}
assert round(100*(280/298+126/142)/2,1) == 91.3
ids = {int(r["row"]) for r in short}
assert ids == set(np.where((y==1)&(pred==2))[0]+1)
assert (len(candidates),len(ids)) == (54,18)
assert [sum(float(r["retail_score"])>t for r in candidates) for t in (.4,.5,.6)] == [27,18,16]
reps = read("results/repeat_scores.csv")
assert len(reps)==100
assert min(int(r["list_size"]) for r in reps)==17 and max(int(r["list_size"]) for r in reps)==24
for c in candidates:
    assert int(c["retail_calls_of_100"]) == sum(float(r["row_"+c["row"]])>.5 for r in reps)
always = {int(r["row"]) for r in candidates if int(r["retail_calls_of_100"])==100}
assert len(always)==14 and always.issubset(ids)
assert sum(0<int(r["retail_calls_of_100"])<100 for r in candidates)==15
assert sum(int(r["retail_calls_of_100"])==0 for r in candidates)==25
for k, n in [("bundle",9),("Detergents_Paper",16)]:
    top = {int(r["row"]) for r in sorted(candidates,key=lambda r:-int(r[k]))[:18]}
    assert len(top & ids)==n
    if k=="Detergents_Paper":
        assert always <= top and top-ids=={67,209} and ids-top=={31,435}
for p in read("results/profiles.csv"):
    for grp,flag in [("shortlist",True), ("other",False)]:
        vals=[float(r[p["category"]]) for r in candidates if (int(r["row"]) in ids)==flag]
        assert isclose(median(vals),float(p[grp]))
print("Verified input alignment, example totals, 440 predictions, group counts, medians, thresholds, list stability and ranking comparisons.")
