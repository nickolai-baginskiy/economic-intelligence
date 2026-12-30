CREATE OR REPLACE VIEW errors AS
SELECT date, target, lo, hi, actual,
       round((lo+hi)/2, 3) AS midpoint,
       round(abs(actual - (lo+hi)/2), 3) AS abs_error_pp,
       actual BETWEEN lo AND hi AS covered, f.url
FROM forecasts f JOIN actuals USING(target)
WHERE metric = 'cpi_dec' AND target = CAST(left(date,4) AS INTEGER);

CREATE OR REPLACE VIEW signals AS
WITH pairs AS (
    SELECT date, guidance, lead(date) OVER w AS next_date,
           lead(change_bp) OVER w AS next_bp
    FROM decisions WINDOW w AS (ORDER BY date)
)
SELECT *, CASE WHEN guidance <> 0 THEN (guidance = sign(next_bp))::INT END AS hit
FROM pairs WHERE next_bp IS NOT NULL;
