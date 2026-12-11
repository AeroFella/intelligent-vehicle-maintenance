import duckdb
from config import RESULTS_PARQUET, p

#The DVSA MOT use inconsistent naming of car models, this is to help find all model names used
#for example, a mazda rx7 is inputted as either "rx-7" or "rx7"
#BMW is even worse as there are submodels of a model, names of a 5 series can include
#"520D M SPORT MHEV AUTO", "530D XDRIVE M SPORT MHEV AUTO", "520", "525", "530", "535", "545", "M5" "5 SERIES", etc.
print(duckdb.sql(f"""
    SELECT model, COUNT(*) AS tests
    FROM '{p(RESULTS_PARQUET)}'
    WHERE UPPER(TRIM(make)) = 'MAZDA'
    AND test_class_id = 4
    AND REPLACE(UPPER(model), '-', '') LIKE '%RX7%'
    GROUP BY model
    ORDER BY tests DESC
""").df().to_string(index=False))

