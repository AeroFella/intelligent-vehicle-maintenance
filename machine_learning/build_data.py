import time
from config import (ITEMS_PARQUET, LOOKUP_DIR, RESULTS_PARQUET, SECTIONS, TRAINING_PARQUET, connect, p)

#Building the training table to parquets with one row per MOT test, but only
#targetting class 4 vehicles (cars) with relevant information:
#make, model, fuel, engine cc, mileage, age and the month the car was tested
#After running convert_data.py, run this in terminal with (.venv) in root folder ->
#  python machine_learning/build_data.py

con = connect()
t = time.time()

#Table to link each failure item to its respective category like grouping every
#brake fault under brakes. Only class 4 vehicle (cars) defects are kept
section_ids = ", ".join(str(s) for s in SECTIONS)
con.execute(f"""
    CREATE TEMP TABLE rfr_section AS
    SELECT CAST(d.rfr_id AS INTEGER) AS rfr_id,
    CAST(d.test_item_set_section_id AS INTEGER) AS section_id
    FROM read_csv('{p(LOOKUP_DIR)}/item_detail.csv', delim = '|',
    header = true, all_varchar = true) d
    WHERE d.test_class_id = '4'
    AND CAST(d.test_item_set_section_id AS INTEGER) IN ({section_ids})
""")

#Usable tests for training data, re-tests and aborted tests excluded
#Merging rows with different fuel type names but are actually the same together,
#ELECTRIC and EL are both used but they're the same
#Electric cars have no engine so engine size set as 0.
#Only using rows with first_use_date (when a car was registered/first used)
#over 3 years since cars under 3 years old don't require an mot, cars over
#40 years old don't require an MOT
#Only using rows with mileage between 1 and 900,000 miles
con.execute(f"""
CREATE TEMP TABLE tests AS
    SELECT test_id, UPPER(TRIM(make)) AS make, UPPER(TRIM(model)) AS model,
    CASE fuel_type
    WHEN 'ELECTRIC' THEN 'EL'
    WHEN 'HYBRID ELECTRIC (CLEAN)' THEN 'HY'
    ELSE fuel_type END AS fuel_type,
    CASE WHEN fuel_type IN ('EL', 'ELECTRIC', 'FC') THEN 0
    ELSE cylinder_capacity END AS engine_cc,
    test_mileage AS mileage,
    DATE_DIFF('day', first_use_date, test_date) / 365.25 AS age_years,
    MONTH(test_date) AS test_month, test_result FROM '{p(RESULTS_PARQUET)}'
    WHERE test_class_id = 4 AND test_type = 'NT'
    AND test_result IN ('P', 'F', 'PRS') AND first_use_date IS NOT NULL
    AND test_mileage BETWEEN 1 AND 900000
    AND DATE_DIFF('day', first_use_date, test_date) BETWEEN 365 * 3 - 31 AND 365 * 40
    AND make IS NOT NULL AND model IS NOT NULL
""")

#Labels for each test, a failure column for every category (1 if car had at least 1
#failure item in that category, 0 if not).
label_cols = ",\n       ".join(
    f"MAX(CASE WHEN s.section_id = {sid} THEN 1 ELSE 0 END) AS fail_{name}"
    for sid, name in SECTIONS.items()
)
con.execute(f"""
    CREATE TEMP TABLE labels AS
    SELECT i.test_id,
    {label_cols}
    FROM '{p(ITEMS_PARQUET)}' i
    JOIN rfr_section s USING (rfr_id)
    WHERE i.rfr_type_code IN ('F', 'P')
    GROUP BY i.test_id
""")

#Tests + labels. A test with no fail items gets 0 everywhere.
filled = ",\n       ".join(f"COALESCE(l.fail_{n}, 0)::TINYINT AS fail_{n}" for n in SECTIONS.values())
con.execute(f"""
COPY (
    SELECT t.*,
    {filled}
    FROM tests t
    LEFT JOIN labels l USING (test_id)
    ) TO '{p(TRAINING_PARQUET)}' (FORMAT parquet, COMPRESSION zstd)
""")
print(f"Built training table in {time.time() - t:.0f}s\n")

#Checks printed
tr = f"'{p(TRAINING_PARQUET)}'"
any_fail = " + ".join(f"fail_{n}" for n in SECTIONS.values())
print(con.execute(f"""
    SELECT COUNT(*) AS tests,
    ROUND(AVG(CASE WHEN test_result IN ('F','PRS') THEN 1 ELSE 0 END) * 100, 1) AS pct_failed,
    COUNT(*) FILTER (WHERE test_result IN ('F','PRS') AND ({any_fail}) = 0) AS failed_but_no_section
    FROM {tr}
""").df().to_string(index=False))

print("\nFail rate by section (%):")
rates = " UNION ALL ".join(
    f"SELECT '{n}' AS section, ROUND(AVG(fail_{n}) * 100, 2) AS pct FROM {tr}"
    for n in SECTIONS.values()
)
print(con.execute(f"{rates} ORDER BY pct DESC").df().to_string(index=False))

print("\nSample rows:")
print(con.execute(f"SELECT * FROM {tr} USING SAMPLE 5 ROWS").df().T.to_string(header=False))

print("\nMerge check for null cc rows with different fuel types")
print(con.execute(f"""
    SELECT fuel_type, COUNT(*) AS tests,
    COUNT(*) FILTER (WHERE engine_cc IS NULL) AS null_cc
    FROM '{p(TRAINING_PARQUET)}'
    GROUP BY fuel_type ORDER BY tests DESC
""").df().T.to_string(header=False))