# DataPulse AI – Intelligent Data Engineering, Analytics & Predictive Intelligence Platform

**DataPulse AI** is an end-to-end Data Engineering, SQL Analytics, AI Natural-Language Querying, and Machine Learning Sales Forecasting platform built with **Python, Pandas, PostgreSQL, SQLAlchemy, SQLGlot, Scikit-learn, Plotly, Streamlit, and the Google Gemini API**.

---

## 1. Real-World Problem Statement

Modern organizations collect transactional data across spreadsheets and exports, yet struggle with:
- Scattered CSV/Excel data sources without a centralized database.
- Duplicate transactions, missing customer identifiers, cancelled invoices, and inconsistent formats.
- Manual, error-prone ETL workflows.
- Slow business reporting and heavy dependence on technical SQL skills.
- Difficulty spotting revenue drivers, anomalies, and forecasting future sales performance.

---

## 2. Proposed Solution

**DataPulse AI** automates the entire workflow in one modular platform:
1. **Data Ingestion & Profiling** (`src/ingestion/`): Accepts CSV/Excel uploads (or downloads the UCI Online Retail dataset) and generates schema, dtype, missing-value, and duplicate profiles.
2. **Modular ETL Pipeline** (`src/pipeline/`, `src/transformation/`, `src/validation/`): Extracts, cleans, validates, and loads raw and cleaned data separately into PostgreSQL while logging every run and preventing duplicate loads via SHA-256 file hashes.
3. **SQL Analytics Engine** (`src/analytics/`): Computes consistent KPIs (gross revenue, net revenue, returns/cancellations, AOV, monthly trends, top products, top customers, country breakdown).
4. **Gemini-Powered AI SQL Assistant** (`src/ai/`): Converts plain-English questions into SQLGlot-validated, read-only PostgreSQL `SELECT` queries and explains actual query results without ever letting Gemini connect directly to the database.
5. **AI Business Insights** (`src/ai/`): Summarizes verified SQL metrics into executive insights.
6. **ML Sales Forecasting** (`src/forecasting/`): Uses Scikit-learn (`RandomForestRegressor`) with chronological train/test splits and a 7-day seasonal naive baseline to estimate 7, 30, or 90-day revenue.
7. **Interactive 8-Page Streamlit Dashboard** (`app/`): Clean, beginner-friendly UI powered by Streamlit and Plotly.

---

## 3. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Programming** | Python 3.12 |
| **Data Engineering** | Pandas, NumPy, OpenPyXL, SQLAlchemy |
| **Database** | PostgreSQL (Primary & Only Database, `psycopg2-binary`) |
| **AI Integration** | Official Google Gen AI SDK (`google-genai`) |
| **SQL Security Validation** | SQLGlot (PostgreSQL AST parsing) |
| **Machine Learning** | Scikit-learn (`RandomForestRegressor`, MAE/RMSE evaluation) |
| **Frontend & Charts** | Streamlit, Plotly |
| **Testing** | Pytest |

---

## 4. System Architecture

```text
Data Sources (CSV / Excel / UCI Online Retail)
        │
        ▼
Data Ingestion & Profiling (src/ingestion/)
        │
        ▼
Python ETL Pipeline (src/pipeline/etl.py)
        │
        ▼
Cleaning & Validation (src/transformation/ + src/validation/)
   • Preserves raw rows separately from cleaned rows
   • Quarantines invalid records into rejected_retail_records
   • Applies retail rules ONLY when retail schema is detected
        │
        ▼
PostgreSQL Database (sql/schema.sql)
        │
        ▼
SQL Analytics Engine (src/analytics/queries.py)
        │
        ├──────────────────────────┬──────────────────────────┐
        ▼                          ▼                          ▼
  Gemini AI Assistant       ML Forecasting Engine      Streamlit Dashboard
  (SQLGlot Read-Only)       (Chronological Split)       (8 Interactive Pages)
        │                          │                          │
        └──────────────────────────┴──────────────────────────┘
                                   │
                                   ▼
                     Grounded Business Insights
```

---

## 5. Project Folder Structure

```text
DataPulse-AI/
├── .streamlit/
│   └── config.toml                   # Dark-navy SaaS theme & custom sidebar config
├── app/
│   ├── streamlit_app.py              # Main Streamlit entrypoint (Dashboard)
│   ├── dashboard_view.py             # Shared Dashboard telemetry & charts view
│   ├── ui_helpers.py                 # SaaS styling, KPI cards, sidebar nav & Arrow safety
│   └── pages/
│       ├── 1_Overview.py             # Executive KPIs & overview charts
│       ├── 2_Data_Upload.py          # CSV/Excel drag-and-drop upload & profiling
│       ├── 3_ETL_Pipeline.py         # Run ETL, manage/delete runs & view audit history
│       ├── 4_Data_Quality.py         # Quality score, missing IDs & quarantined rows
│       ├── 5_Analytics.py            # Filtered SQL analytics & custom dataset explorer
│       ├── 6_AI_Assistant.py         # Gemini NL-to-SQL chat + dynamic prompts
│       ├── 7_AI_Insights.py          # Grounded AI executive summaries & anomalies
│       ├── 8_Forecasting.py          # ML sales forecasting (7/30/90 days)
│       ├── 9_Data_Cleaning.py        # Before-vs-after cleaning preview & validation
│       ├── 10_Reports.py             # Downloadable CSV & PDF executive reports
│       └── 11_Settings.py            # DB/AI diagnostics & data management
├── src/
│   ├── config.py                     # Environment & settings loader
│   ├── ingestion/
│   │   ├── loader.py                 # CSV/Excel ingestion, hashing & profiling
│   │   └── dataset_downloader.py     # UCI Online Retail automated downloader
│   ├── transformation/
│   │   └── cleaner.py                # Retail & generic dataset cleaning rules
│   ├── validation/
│   │   └── validator.py              # Post-cleaning validation checks
│   ├── database/
│   │   └── db.py                     # PostgreSQL manager, COPY loader & cleanup helpers
│   ├── analytics/
│   │   └── queries.py                # Parameterized SQL business analytics queries
│   ├── ai/
│   │   ├── sql_validator.py          # SQLGlot AST read-only query validator
│   │   └── gemini_assistant.py       # Gemini NL-to-SQL + fallback + dynamic prompts
│   ├── forecasting/
│   │   └── forecaster.py             # Scikit-learn lag/calendar forecaster
│   ├── reports/
│   │   └── pdf_generator.py          # fpdf2 executive PDF report generator
│   └── pipeline/
│       └── etl.py                    # End-to-end ETL orchestrator
├── sql/
│   └── schema.sql                    # PostgreSQL DDL & read-only role instructions
├── data/
│   ├── raw/                          # Original untouched datasets (gitignored)
│   └── processed/                    # Cleaned CSV snapshots (gitignored)
├── tests/                            # Pytest suite covering all modules
├── .env.example                      # Safe configuration template
├── .gitignore                        # Excludes .env, .venv, raw/processed data
├── requirements.txt                  # Python dependencies
├── run.py                            # Application launcher
└── README.md
```

---

## 6. Installation Instructions (Windows Step-by-Step)

### Step 1: Clone or Open the Project
Open PowerShell inside the project folder (`DataPluse AI`).

### Step 2: Create and Activate a Python Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or invoke `.\.venv\Scripts\python.exe` directly.)*

### Step 3: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Create Your `.env` File
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Edit `.env` with your PostgreSQL password and Gemini API key (see Sections 7 and 8 below).

---

## 7. PostgreSQL Configuration

1. Install **PostgreSQL** on Windows (e.g., PostgreSQL 16/17/18 from https://www.postgresql.org/download/windows/) and ensure the PostgreSQL service is running.
2. Create the `datapulse_ai` database using `psql` or pgAdmin:
   ```sql
   CREATE DATABASE datapulse_ai;
   ```
3. Run `sql/schema.sql` against `datapulse_ai` (or let the ETL Pipeline initialize tables automatically on first run):
   ```powershell
   psql -U postgres -d datapulse_ai -f sql\schema.sql
   ```
4. **(Recommended Security Best Practice)** Create a read-only PostgreSQL role for the AI Assistant:
   ```sql
   CREATE USER datapulse_readonly WITH PASSWORD 'strong_readonly_password';
   GRANT CONNECT ON DATABASE datapulse_ai TO datapulse_readonly;
   GRANT USAGE ON SCHEMA public TO datapulse_readonly;
   GRANT SELECT ON cleaned_retail_transactions, etl_runs, sales_forecasts, rejected_retail_records, custom_dataset_registry TO datapulse_readonly;
   ```
   Then set `READONLY_DATABASE_URL` in your `.env`:
   ```env
   READONLY_DATABASE_URL=postgresql://datapulse_readonly:strong_readonly_password@localhost:5432/datapulse_ai
   ```

---

## 8. Gemini API Configuration & Free-Tier Model Selection

1. Visit **Google AI Studio**: https://aistudio.google.com/ and create a free-tier API key.
2. Add it to `.env`:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   GEMINI_MODEL=gemini-4-hydrogen
   GEMINI_FALLBACK_MODELS=gemini-3.8-flash,gemini-3.6-flash,gemini-2.5-flash,gemini-3.5-flash,gemini-3.5-flash-lite
   ```
3. **Why `gemini-4-hydrogen` + Automatic Fallback?**
   - Per official Google Gemini API documentation (`ai.google.dev`), `gemini-4-hydrogen` is Google's latest fast frontier model available on the **free tier** (1M-token context window, strong SQL reasoning, no billing account required).
   - The model name is **never hardcoded** into logic — you can switch it anytime via `GEMINI_MODEL` in `.env`, and if a model experiences temporary `503 UNAVAILABLE` / `429` capacity spikes, DataPulse AI automatically fails over across `GEMINI_FALLBACK_MODELS`.
4. **Demo Mode & Quota Handling:**
   - If `GEMINI_API_KEY` is omitted, the AI Assistant automatically runs in **Demo Mode** using predefined safe SQL queries against PostgreSQL.
   - If all configured models hit transient limits, the app catches the error gracefully and never invents fake AI outputs.

---

## 9. Dataset Download Instructions (UCI Online Retail)

- **Source:** [UCI Machine Learning Repository – Online Retail (ID 352)](https://archive.ics.uci.edu/dataset/352/online+retail) (~541,909 rows).
- **Automated Download (CLI Command):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.ingestion.dataset_downloader
  ```
  This downloads and extracts the untouched source file to `data/raw/online_retail.xlsx`, which you can then drag-and-drop into the **Data Upload** page.
- **Manual Alternative:** Download from the UCI link above and place `Online Retail.xlsx` in `data/raw/`.

---

## 10. How to Run the Application & ETL Pipeline

1. **Start Streamlit:**
   ```powershell
   .\.venv\Scripts\python.exe run.py
   ```
   *(Or `.\.venv\Scripts\streamlit.exe run app\streamlit_app.py`)*
2. Open the local URL shown in your terminal (typically `http://localhost:8501`).
3. Go to **Data Upload** (`2_Data_Upload`) to inspect the dataset profile.
4. Go to **ETL Pipeline** (`3_ETL_Pipeline`) and click **Run ETL Pipeline**:
   - **Extract:** Reads CSV/Excel and computes SHA-256 hash to prevent duplicate reloads.
   - **Transform:** Standardizes column names, cleans data types, classifies `'C'` cancellations and negative returns, preserves missing `CustomerID` guest checkouts (`has_customer_id = FALSE`), removes exact duplicates, and computes `revenue = quantity * unit_price`.
   - **Validate:** Verifies post-cleaning invariants before loading.
   - **Load:** Bulk-loads `raw_retail_transactions`, `cleaned_retail_transactions`, and `rejected_retail_records` into PostgreSQL using fast PostgreSQL `COPY`.

---

## 11. How the AI SQL Workflow Works (Security Architecture)

1. User enters an English question in **AI Data Assistant**.
2. Python inspects **only approved tables and columns** in PostgreSQL (`cleaned_retail_transactions`, `etl_runs`, `sales_forecasts`, `rejected_retail_records`, `custom_dataset_registry`).
3. Python sends the schema + business rules + question to Gemini.
4. Gemini returns a candidate SQL query (never raw DB access).
5. **SQLGlot** parses the AST and blocks anything that is not a single `SELECT` statement (blocking `DELETE`, `UPDATE`, `INSERT`, `DROP`, `ALTER`, `SELECT ... INTO`, `pg_sleep`, multi-statements, and unapproved tables/columns) and caps `LIMIT`.
6. Python executes the validated SQL on a read-only PostgreSQL transaction with a `statement_timeout`.
7. Python sends up to 50 actual result rows back to Gemini to write a grounded explanation.

---

## 12. Forecasting Methodology

- Retrieves chronological daily sales revenue (`transaction_type = 'sale'`) from PostgreSQL.
- Reindexes calendar days cleanly and builds lagged & calendar features (`day_of_week`, `is_weekend`, `day_of_month`, `month`, `lag_1`, `lag_7`, `lag_14`, `rolling_mean_7`, `rolling_mean_14`) shifted by `>= 1` day to prevent data leakage.
- Splits data **chronologically** (80% train / 20% holdout test).
- Evaluates `RandomForestRegressor` recursively on the holdout window and compares **MAE** and **RMSE** against a **7-day seasonal naive baseline**.
- Retrains on 100% of available history to forecast **7, 30, or 90 days** ahead, saves estimates to `sales_forecasts`, and clearly labels all outputs as statistical estimates with documented limitations.

---

## 13. Running Automated Tests

Run the full Pytest suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Tests cover:
- CSV/Excel ingestion, empty/corrupt/unsupported files, schema detection (`tests/test_ingestion.py`)
- Retail cleaning rules, cancellation/return separation, generic dataset isolation, validation (`tests/test_cleaning_validation.py`)
- SQLGlot security validation against SQL injection, DML/DDL, multi-statements, unapproved tables/columns (`tests/test_sql_validator.py`)
- ETL orchestration, duplicate hash skipping, and DB connection error handling (`tests/test_etl_database.py`)
- Gemini AI integration, Demo Mode, 429 quota error handling, grounded insights (`tests/test_ai_assistant.py`)
- Chronological ML forecasting, baseline metrics, and insufficient-data guards (`tests/test_forecasting.py`)

---

## 14. Capturing Screenshots for Your Mentor Demo

After loading the UCI Online Retail dataset and running the ETL pipeline:
1. Capture **Overview Dashboard** showing KPI cards and Monthly Revenue trend.
2. Capture **ETL Pipeline** showing Extracted / Cleaned / Rejected / Loaded counts and duration.
3. Capture **Data Quality Report** showing Sales vs. Cancellations vs. Returns and rejection reasons.
4. Capture **AI Data Assistant** showing a question, the validated SQL query, result table, and Gemini explanation.
5. Capture **Sales Forecasting** showing Actual vs. Predicted holdout validation, MAE/RMSE vs. baseline, and the 30-day forecast band.

---

## 15. Future Enhancements

- User authentication and role-based workspace isolation.
- Automated scheduled incremental ingestion (e.g., daily S3/webhook sync).
- Customer segmentation (RFM clustering) and churn prediction.
- Multi-currency normalization for international transactions.
