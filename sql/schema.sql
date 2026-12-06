-- ==============================================================================
-- DataPulse AI - PostgreSQL Database Schema
-- ==============================================================================
-- This script creates all tables required for DataPulse AI:
--   1. etl_runs                  : Tracks every ETL execution and prevents duplicate loads
--   2. raw_retail_transactions   : Preserves original raw uploaded retail rows
--   3. cleaned_retail_transactions: Stores cleaned & validated retail records
--   4. rejected_retail_records   : Stores invalid/quarantined rows with reasons
--   5. custom_dataset_registry   : Tracks non-retail uploaded datasets
--   6. sales_forecasts           : Stores ML forecasting outputs and model metrics
-- ==============================================================================

-- 1. ETL Execution Audit Table
CREATE TABLE IF NOT EXISTS etl_runs (
    run_id              SERIAL PRIMARY KEY,
    dataset_name        VARCHAR(255) NOT NULL,
    file_hash           VARCHAR(64)  NOT NULL,
    dataset_type        VARCHAR(50)  NOT NULL DEFAULT 'retail', -- 'retail' or 'generic'
    records_extracted   INTEGER      NOT NULL DEFAULT 0,
    records_cleaned     INTEGER      NOT NULL DEFAULT 0,
    records_rejected    INTEGER      NOT NULL DEFAULT 0,
    records_loaded      INTEGER      NOT NULL DEFAULT 0,
    duration_seconds    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status              VARCHAR(30)  NOT NULL DEFAULT 'pending', -- 'pending', 'success', 'skipped_duplicate', 'failed'
    error_message       TEXT,
    cleaning_summary    JSONB,
    created_at          TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_etl_runs_file_hash ON etl_runs (file_hash);
CREATE INDEX IF NOT EXISTS idx_etl_runs_status ON etl_runs (status);

-- 2. Raw Retail Transactions (Untransformed Source Preservation)
CREATE TABLE IF NOT EXISTS raw_retail_transactions (
    id                  BIGSERIAL PRIMARY KEY,
    run_id              INTEGER NOT NULL REFERENCES etl_runs(run_id) ON DELETE CASCADE,
    raw_row_number      INTEGER NOT NULL,
    invoice_no          TEXT,
    stock_code          TEXT,
    description         TEXT,
    quantity            TEXT,
    invoice_date        TEXT,
    unit_price          TEXT,
    customer_id         TEXT,
    country             TEXT,
    loaded_at           TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_raw_retail_run_id ON raw_retail_transactions (run_id);

-- 3. Cleaned Retail Transactions (Analytics-Ready Table)
CREATE TABLE IF NOT EXISTS cleaned_retail_transactions (
    id                  BIGSERIAL PRIMARY KEY,
    run_id              INTEGER NOT NULL REFERENCES etl_runs(run_id) ON DELETE CASCADE,
    invoice_no          VARCHAR(32)  NOT NULL,
    stock_code          VARCHAR(64)  NOT NULL,
    description         TEXT         NOT NULL DEFAULT 'Unknown Product',
    quantity            INTEGER      NOT NULL,
    invoice_date        TIMESTAMP    NOT NULL,
    unit_price          NUMERIC(12, 4) NOT NULL,
    revenue             NUMERIC(14, 4) NOT NULL,
    customer_id         VARCHAR(32),
    has_customer_id     BOOLEAN      NOT NULL DEFAULT FALSE,
    country             VARCHAR(100) NOT NULL DEFAULT 'Unknown',
    is_cancelled        BOOLEAN      NOT NULL DEFAULT FALSE,
    is_return           BOOLEAN      NOT NULL DEFAULT FALSE,
    transaction_type    VARCHAR(20)  NOT NULL DEFAULT 'sale', -- 'sale', 'cancellation', 'return'
    loaded_at           TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_cleaned_retail_run_id ON cleaned_retail_transactions (run_id);
CREATE INDEX IF NOT EXISTS idx_cleaned_retail_invoice_date ON cleaned_retail_transactions (invoice_date);
CREATE INDEX IF NOT EXISTS idx_cleaned_retail_country ON cleaned_retail_transactions (country);
CREATE INDEX IF NOT EXISTS idx_cleaned_retail_stock_code ON cleaned_retail_transactions (stock_code);
CREATE INDEX IF NOT EXISTS idx_cleaned_retail_customer_id ON cleaned_retail_transactions (customer_id);
CREATE INDEX IF NOT EXISTS idx_cleaned_retail_tx_type ON cleaned_retail_transactions (transaction_type);

-- 4. Rejected / Quarantined Retail Records
CREATE TABLE IF NOT EXISTS rejected_retail_records (
    id                  BIGSERIAL PRIMARY KEY,
    run_id              INTEGER NOT NULL REFERENCES etl_runs(run_id) ON DELETE CASCADE,
    raw_row_number      INTEGER NOT NULL,
    rejection_reason    VARCHAR(255) NOT NULL,
    raw_payload         JSONB,
    created_at          TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_rejected_retail_run_id ON rejected_retail_records (run_id);

-- 5. Registry for Generic (Non-Retail) Uploaded Datasets
CREATE TABLE IF NOT EXISTS custom_dataset_registry (
    dataset_id          SERIAL PRIMARY KEY,
    run_id              INTEGER NOT NULL REFERENCES etl_runs(run_id) ON DELETE CASCADE,
    dataset_name        VARCHAR(255) NOT NULL,
    table_name          VARCHAR(128) NOT NULL UNIQUE,
    row_count           INTEGER NOT NULL,
    column_count        INTEGER NOT NULL,
    columns_info        JSONB,
    created_at          TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 6. ML Sales Forecasts Table
CREATE TABLE IF NOT EXISTS sales_forecasts (
    forecast_id         SERIAL PRIMARY KEY,
    forecast_batch_id   VARCHAR(64) NOT NULL,
    model_name          VARCHAR(100) NOT NULL,
    horizon_days        INTEGER NOT NULL,
    frequency           VARCHAR(20) NOT NULL DEFAULT 'D',
    forecast_date       DATE NOT NULL,
    predicted_revenue   DOUBLE PRECISION NOT NULL,
    lower_bound         DOUBLE PRECISION,
    upper_bound         DOUBLE PRECISION,
    mae                 DOUBLE PRECISION,
    rmse                DOUBLE PRECISION,
    baseline_mae        DOUBLE PRECISION,
    baseline_rmse       DOUBLE PRECISION,
    training_rows       INTEGER,
    is_estimate         BOOLEAN NOT NULL DEFAULT TRUE,
    notes               TEXT,
    created_at          TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_sales_forecasts_batch ON sales_forecasts (forecast_batch_id);
CREATE INDEX IF NOT EXISTS idx_sales_forecasts_date ON sales_forecasts (forecast_date);

-- ==============================================================================
-- OPTIONAL SECURITY SETUP: Read-Only Role for Gemini AI SQL Assistant
-- Run these commands as a PostgreSQL superuser (e.g., postgres) to restrict
-- the AI assistant to SELECT queries only on approved analytics tables:
--
--   CREATE USER datapulse_readonly WITH PASSWORD 'change_me_strong_password';
--   GRANT CONNECT ON DATABASE datapulse_ai TO datapulse_readonly;
--   GRANT USAGE ON SCHEMA public TO datapulse_readonly;
--   GRANT SELECT ON
--       cleaned_retail_transactions,
--       etl_runs,
--       sales_forecasts,
--       rejected_retail_records,
--       custom_dataset_registry
--   TO datapulse_readonly;
--
-- Then set READONLY_DATABASE_URL in your .env file.
-- ==============================================================================
