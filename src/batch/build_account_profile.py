from pathlib import Path
import duckdb

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = str(
    BASE_DIR / "data" / "processed" /
    "paysim_split" / "*.parquet"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "account_profile"
)

OUTPUT_FILE = OUTPUT_DIR / "part-00000.parquet"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

# ==========================================
# 2. DETERMINE HISTORICAL CUTOFF
# ==========================================

cutoff = con.execute("""
    SELECT CAST(
        quantile_cont(step, 0.8) AS INTEGER
    )
    FROM read_parquet(?)
""", [INPUT_PATH]).fetchone()[0]

print("Historical cutoff step:", cutoff)

# ==========================================
# 3. BUILD ACCOUNT PROFILE
# ==========================================

query = """
WITH transactions AS (
    SELECT *
    FROM read_parquet(?)
    WHERE step <= ?
),

account_events AS (

    -- Account as sender
    SELECT
        nameOrig AS account_id,
        step,
        amount,
        type,
        'ORIGIN' AS account_role
    FROM transactions

    UNION ALL

    -- Account as receiver
    SELECT
        nameDest AS account_id,
        step,
        amount,
        type,
        'DESTINATION' AS account_role
    FROM transactions
),

account_profile AS (
    SELECT
        account_id,

        COUNT(*) AS total_transactions,

        COUNT(*) FILTER (
            WHERE account_role = 'ORIGIN'
        ) AS sent_transactions,

        COUNT(*) FILTER (
            WHERE account_role = 'DESTINATION'
        ) AS received_transactions,

        COALESCE(SUM(amount) FILTER (
            WHERE account_role = 'ORIGIN'
        ), 0) AS total_sent_amount,

        COALESCE(SUM(amount) FILTER (
            WHERE account_role = 'DESTINATION'
        ), 0) AS total_received_amount,

        AVG(amount) FILTER (
            WHERE account_role = 'ORIGIN'
        ) AS avg_sent_amount,

        COUNT(*) FILTER (
            WHERE account_role = 'ORIGIN'
            AND type = 'CASH_OUT'
        ) AS cash_out_count,

        COUNT(*) FILTER (
            WHERE account_role = 'ORIGIN'
            AND type = 'TRANSFER'
        ) AS transfer_count,

        COUNT(*) FILTER (
            WHERE account_role = 'ORIGIN'
            AND type = 'PAYMENT'
        ) AS payment_count,

        COUNT(*) FILTER (
            WHERE account_role = 'ORIGIN'
            AND type = 'CASH_IN'
        ) AS cash_in_count,

        COUNT(*) FILTER (
            WHERE account_role = 'ORIGIN'
            AND type = 'DEBIT'
        ) AS debit_count,

        MAX(step) AS last_seen_step

    FROM account_events
    WHERE account_id IS NOT NULL
    GROUP BY account_id
)

SELECT
    *,
    CAST(? AS INTEGER) AS profile_cutoff_step
FROM account_profile
"""

con.execute(
    "COPY (" + query + ") TO ? "
    "(FORMAT PARQUET, COMPRESSION SNAPPY)",
    [INPUT_PATH, cutoff, cutoff, str(OUTPUT_FILE)]
)

# ==========================================
# 4. VERIFY OUTPUT
# ==========================================

result = con.execute("""
    SELECT
        COUNT(*) AS total_accounts,
        MIN(last_seen_step),
        MAX(last_seen_step)
    FROM read_parquet(?)
""", [str(OUTPUT_FILE)]).fetchone()

print("\n=== ACCOUNT PROFILE SUMMARY ===")
print("Total Accounts:", result[0])
print("Minimum Last Seen:", result[1])
print("Maximum Last Seen:", result[2])
print("Profile Cutoff:", cutoff)
print("Output:", OUTPUT_FILE)

print("\nACCOUNT PROFILE COMPLETED.")

con.close()
