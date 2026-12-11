import time
from config import ITEMS_DIR, ITEMS_PARQUET, RESULTS_DIR, RESULTS_PARQUET, connect, p

#This converts the the 12 files with individual car details for a test and the
#12 files that show what that individual car failed on for that test (total 24 files)
#into two parquet files
#Run this in terminal with (.venv) in root folder ->
#  python machine_learning/convert_data.py

con = connect()
t = time.time()

#Read as test then TRY_CAST to auto format the rows with their respected
#data values, also converts unfinished rows to null so no crashing occurs.
print("Converting results (test results + vehicles) ->")
con.execute(f"""
    COPY (
        SELECT
        TRY_CAST(test_id AS BIGINT) AS test_id,
        TRY_CAST(vehicle_id AS BIGINT) AS vehicle_id,
        TRY_CAST(test_date AS DATE) AS test_date,
        TRY_CAST(test_class_id AS INTEGER) AS test_class_id,
        test_type, test_result,
        TRY_CAST(test_mileage AS INTEGER) AS test_mileage,
        postcode_area, make, model, colour, fuel_type,
        TRY_CAST(cylinder_capacity AS INTEGER) AS cylinder_capacity,
        TRY_CAST(first_use_date AS DATE)     AS first_use_date
        FROM read_csv('{p(RESULTS_DIR)}/**/*.csv',
        header = true, all_varchar = true,
        union_by_name = true, ignore_errors = true)
    ) TO '{p(RESULTS_PARQUET)}' (FORMAT parquet, COMPRESSION zstd)
""")
n = con.execute(f"SELECT COUNT(*) FROM '{p(RESULTS_PARQUET)}'").fetchone()[0]
print(f"  {n:,} tests in {time.time() - t:.0f}s")

#Converting the fail/defect items for each test with TRY_CAST again
t = time.time()
print("Converting items (fails/defect items per test) ->")
con.execute(f"""
COPY (
    SELECT
    TRY_CAST(test_id AS BIGINT) AS test_id,
    TRY_CAST(rfr_id AS INTEGER) AS rfr_id,
    rfr_type_code,
    TRY_CAST(mot_test_rfr_location_type_id AS INTEGER) AS location_id,
    dangerous_mark
    FROM read_csv('{p(ITEMS_DIR)}/**/*.csv',
    header = true, all_varchar = true,
    union_by_name = true, ignore_errors = true)
) TO '{p(ITEMS_PARQUET)}' (FORMAT parquet, COMPRESSION zstd)
""")
n = con.execute(f"SELECT COUNT(*) FROM '{p(ITEMS_PARQUET)}'").fetchone()[0]
print(f"  {n:,} defect rows in {time.time() - t:.0f}s")

#Shows the first and last test among the 12 monthly csv files
#Checks for any null values from columns of significant info
print("\nQuick checks:")
print(con.execute(f"""
    SELECT MIN(test_date) AS first_test, MAX(test_date) AS last_test,
    COUNT(*) FILTER (WHERE test_date IS NULL) AS null_dates,
    COUNT(*) FILTER (WHERE first_use_date IS NULL) AS null_date_of_register,
    COUNT(*) FILTER (WHERE test_mileage IS NULL) AS null_mileage,
    COUNT(*) FILTER (WHERE cylinder_capacity IS NULL) as null_cc,
    COUNT(*) FILTER (WHERE cylinder_capacity = 0) as zero_cc,
    COUNT(*) FILTER (WHERE make IS NULL) as null_make,
    COUNT(*) FILTER (WHERE model IS NULL) as null_model
    FROM '{p(RESULTS_PARQUET)}'
""").df().T.to_string(header=False))

#Electric vehicle check
print("\nMissing engine size by fuel type:")
print(con.execute(f"""
    SELECT fuel_type, COUNT(*) AS tests FROM '{p(RESULTS_PARQUET)}'
    WHERE cylinder_capacity IS NULL OR cylinder_capacity = 0
    GROUP BY fuel_type ORDER BY tests DESC
""").df().to_string(index=False))