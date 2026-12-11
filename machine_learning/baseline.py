import time
import pandas as pd
from sklearn.metrics import roc_auc_score
from config import ARTIFACTS_DIR, SECTIONS, TRAINING_PARQUET, connect, p

#Baseline script that will first split the data 80/20, using the 80% to train the
#baseline and the 20% to test to compare the actual results with predictions.
#Purpose is to predict the chance a car will fail on a category (brakes, suspension, etc.)
#from historial failure rates and similar cars. We try to lookup the failure rate of a car
#with the same make, model, age and mileage (level 1), and if there isn't enough examples (50),
#we try use a less detailed group with more examples like that are the same make,
#model and age (level 2), particularly helpful for rare cars. Age and mileage of cars are
#specific integers so they're separated into bands with age in increments of 2 years
#(band 0 is 0-2 years, band 5 is 10-12 years) and mileage is incremented in 20,000 miles
#(band 8 is 160,000 to 180,000 miles)
#After the baseline is trained and tested, an AUC ROC curve is used to evaluate the predictions
#and the fail rate tables are remade with 100% of the data for a user to lookup a car.

#Run this with venv activated in root folder -> python machine_learning\baseline.py

MIN_GROUP = 50          # a group needs at least this many tests to be trusted
EVALU_ROWS = 1000000   # test-set rows to score on (plenty for a stable AUC)

#The baseline needs a certain amount of data to make a good prediction so if there are
#not enough specific records of a car that its failures are being predicted for, a less detailed
#level will be used.
LEVELS = [
    ("l1", ["make", "model", "age_band", "mile_band"]),
    ("l2", ["make", "model", "age_band"]),
    ("l3", ["make", "age_band"]),
    ("l4", ["age_band"]),
]

con = connect()
t0 = time.time()

#Saved SQL query to select all cars in the training table and groups their mileage
#and age in increments of every 2 years and 20,000 miles. So a 13 year old car with 184k miles
#is in an age group/band of 6 and mileage group/band of 9. After the data is split with 20%
#put aside to be used as testing prediction results and the remainding 80% used for training.
con.execute(f"""
    CREATE TEMP VIEW banded AS
    SELECT *,
    LEAST(FLOOR(age_years / 2), 15)::INTEGER  AS age_band,
    LEAST(FLOOR(mileage / 20000), 10)::INTEGER AS mile_band,
    (test_id % 5 = 0) AS is_test
    FROM '{p(TRAINING_PARQUET)}'
""")

#Every group/band of cars have their columns with failures averaged
rate_cols = ", ".join(f"AVG(fail_{n}) AS r_{n}" for n in SECTIONS.values())

#Creating a table for each level with rate of failures of each category (11)
#Grouping all rows (cars) of matching level columns seen in the levels list
#into one row and showing the average failure rate of each category and number
#of cars that have been grouped to the new single row
def build_levels(where: str) -> None:
    for name, keys in LEVELS:
        k = ", ".join(keys)
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE rates_{name} AS
            SELECT {k}, COUNT(*) AS n, {rate_cols}
            FROM banded WHERE {where}
            GROUP BY {k}
        """)


#Running the build_levels function using 80% of the split training data
#and shows the amount of groups each level table has and the 5 largest groups
build_levels("NOT is_test")
for name, _ in LEVELS:
    print(f"\n{name}: {con.execute(f'SELECT COUNT(*) FROM rates_{name}').fetchone()[0]:,} groups")
    print(con.execute(f"""
        SELECT * FROM rates_{name}
        ORDER BY n DESC LIMIT 5
    """).df().T.to_string(header=False))
print(f"Level tables built in {time.time() - t0:.0f}s")

#SQL for the prediction query
#Joining each car row to its respective band/group in the 4 level tables
joins = "\n".join(
    f"LEFT JOIN rates_{name} {name} ON "
    + " AND ".join(f"{name}.{k} = t.{k}" for k in keys)
    for name, keys in LEVELS
)
#Deciding which levels fail rate to use for predicting each category
#At least 50 cars in a group to decide to pick, prioritisig l1 to l4
preds = ",\n".join(
    f"""CASE WHEN l1.n >= {MIN_GROUP} THEN l1.r_{n}
    WHEN l2.n >= {MIN_GROUP} THEN l2.r_{n}
    WHEN l3.n >= {MIN_GROUP} THEN l3.r_{n}
    ELSE l4.r_{n} END AS pred_{n}"""
    for n in SECTIONS.values()
)
#Results of actual failures in eevery category from each car
actuals = ", ".join(f"t.fail_{n}" for n in SECTIONS.values())

#Million random cars are taken from the test data (20%), matched into its respective
#group row among all 4 level tables and decides which levels average failure rate
#to use for predicting each category whilst returning the cars actual fail result
#for each category and which level was used
con.execute("CREATE TEMP VIEW test_only AS SELECT * FROM banded WHERE is_test")
df = con.execute(f"""
    SELECT {actuals}, {preds},
    CASE WHEN l1.n >= {MIN_GROUP} THEN 'l1'
    WHEN l2.n >= {MIN_GROUP} THEN 'l2'
    WHEN l3.n >= {MIN_GROUP} THEN 'l3'
    ELSE 'l4' END AS level_used
    FROM (SELECT * FROM test_only USING SAMPLE reservoir({EVALU_ROWS} ROWS) REPEATABLE (42)) t
    {joins}
""").df()
print(f"Scored {len(df):,} test cars in {time.time() - t0:.0f}s\n")

print("Which level the prediction came from (%):")
print((df.level_used.value_counts(normalize=True) * 100).round(1).to_string(), "\n")

#Using AUC ROC curve from scikit to evaluate the predictions per category.
#We score how often a car that failed had a higher predicted fail rate than
#a car that didn't fail for every car in each category
#0.5 = guessing, 1.0 = perfect ranking in baseline_auc
rows = []
for n in SECTIONS.values():
    auc = roc_auc_score(df[f"fail_{n}"], df[f"pred_{n}"])
    rows.append((n, round(auc, 3),
    round(df[f"fail_{n}"].mean() * 100, 2),
    round(df[f"pred_{n}"].mean() * 100, 2)))

scores = pd.DataFrame(rows, columns=["category", "baseline_auc", "actual_pct", "predicted_pct"])
scores = scores.sort_values("baseline_auc", ascending=False)
print(scores.to_string(index=False))
scores.to_csv(ARTIFACTS_DIR / "baseline_scores.csv", index=False)

#Redo the fail rates tables of each level to include all data this time
#for actual use
build_levels("TRUE")
for name, _ in LEVELS:
    con.execute(f"COPY rates_{name} TO '{p(ARTIFACTS_DIR / f'baseline_{name}.parquet')}' (FORMAT parquet)")
print(f"\nSaved baseline tables to {ARTIFACTS_DIR}")

#Example prediction test for a 10 year old ford focus with 80k miles
make, model, age, miles = "FORD", "FOCUS", 10, 80_000
ex =con.execute(f"""
    WITH t AS (
    SELECT '{make}' AS make, '{model}' AS model,
    LEAST(FLOOR({age} / 2), 15)::INTEGER AS age_band,
    LEAST(FLOOR({miles} / 20000), 10)::INTEGER AS mile_band
    )
    SELECT {preds},
    CASE WHEN l1.n >= {MIN_GROUP} THEN 'l1'
    WHEN l2.n >= {MIN_GROUP} THEN 'l2'
    WHEN l3.n >= {MIN_GROUP} THEN 'l3'
    ELSE 'l4' END AS level_used
    FROM t
{joins}
""").df()
level_used = ex.pop("level_used")[0]
ex = ex.T
ex.columns = ["fail_chance"]
ex["fail_chance"] = (ex["fail_chance"] * 100).round(1).astype(str) + "%"
ex.index = [i.replace("pred_", "") for i in ex.index]
print(f"\nExample: {age}-year-old {make} {model}, {miles:,} miles (level used: {level_used})")
print(ex.sort_values("fail_chance", key=lambda s: s.str.rstrip('%').astype(float), ascending=False).to_string())

#Example prediction test for a 20 year old BMW 520 with 160k miles
make, model, age, miles = "BMW", "520", 20, 160_000
ex =con.execute(f"""
    WITH t AS (
    SELECT '{make}' AS make, '{model}' AS model,
    LEAST(FLOOR({age} / 2), 15)::INTEGER AS age_band,
    LEAST(FLOOR({miles} / 20000), 10)::INTEGER AS mile_band
    )
    SELECT {preds},
    CASE WHEN l1.n >= {MIN_GROUP} THEN 'l1'
    WHEN l2.n >= {MIN_GROUP} THEN 'l2'
    WHEN l3.n >= {MIN_GROUP} THEN 'l3'
    ELSE 'l4' END AS level_used
    FROM t
{joins}
""").df()
level_used = ex.pop("level_used")[0]
ex = ex.T
ex.columns = ["fail_chance"]
ex["fail_chance"] = (ex["fail_chance"] * 100).round(1).astype(str) + "%"
ex.index = [i.replace("pred_", "") for i in ex.index]
print(f"\nExample: {age}-year-old {make} {model}, {miles:,} miles (level used: {level_used})")
print(ex.sort_values("fail_chance", key=lambda s: s.str.rstrip('%').astype(float), ascending=False).to_string())

#Example prediction test for a 27 year old Mazda RX7 with 45k miles
make, model, age, miles = "MAZDA", "RX-7", 27, 45_000
ex =con.execute(f"""
    WITH t AS (
    SELECT '{make}' AS make, '{model}' AS model,
    LEAST(FLOOR({age} / 2), 15)::INTEGER AS age_band,
    LEAST(FLOOR({miles} / 20000), 10)::INTEGER AS mile_band
    )
    SELECT {preds},
    CASE WHEN l1.n >= {MIN_GROUP} THEN 'l1'
    WHEN l2.n >= {MIN_GROUP} THEN 'l2'
    WHEN l3.n >= {MIN_GROUP} THEN 'l3'
    ELSE 'l4' END AS level_used
    FROM t
{joins}
""").df()
level_used = ex.pop("level_used")[0]
ex = ex.T
ex.columns = ["fail_chance"]
ex["fail_chance"] = (ex["fail_chance"] * 100).round(1).astype(str) + "%"
ex.index = [i.replace("pred_", "") for i in ex.index]
print(f"\nExample: {age}-year-old {make} {model}, {miles:,} miles (level used: {level_used})")
print(ex.sort_values("fail_chance", key=lambda s: s.str.rstrip('%').astype(float), ascending=False).to_string())