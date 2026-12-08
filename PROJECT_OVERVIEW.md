# Customer Risk Intelligence (`Customer_Risk`) — Project Overview

## 1. Executive Summary

**Customer Risk Intelligence** (packaged as `CustomerRiskPrediction` / `customer-risk` v0.1.0) is an end-to-end credit risk scorecard modeling pipeline and web/API inference platform built on the **Statlog (German Credit Data)** dataset (`data/raw/german.data`, 1,000 loan applications). It translates applicant financial and demographic attributes into **calibrated Probabilities of Default (PD)**, **points-based credit scores**, **additive per-feature XAI explanations**, **underwriting decisions** (`APPROVE`, `MANUAL REVIEW`, `REJECT`), and **PostgreSQL audit records**.

The system spans two decoupled workflows sharing serialized artifacts and PostgreSQL:

1. **Offline Training & Evaluation Pipeline** (`main.py`, `src/CustomerRiskPrediction/`):
   - Idempotently ingests raw space-delimited credit records into PostgreSQL (`raw.german_credit` via `if_exists="replace"`) and local CSV (`artifacts/data_ingestion/data.csv`).
   - Splits data into stratified train/validation/test sets (`700 / 150 / 150`), discretizes `age`, `duration`, and `credit_amount` with open-ended outer bounds (`-inf` to `+inf`), computes **Weight of Evidence (WOE)** and **Information Value (IV)** on training data (`src/woe_iv.py`), and filters features with `IV >= 0.02` (retaining 15 features, with configurable fair-lending exclusion of protected attributes via `exclude_protected_attributes`).
   - Prunes multicollinear features via **Variance Inflation Factor (`VIF <= 5.0`)**, wraps `SMOTE` strictly inside an `imblearn.pipeline.Pipeline` across 5-fold stratified CV during 50-trial **Optuna** optimization of ElasticNet `LogisticRegression(solver="saga")`, applies **analytical Bayes prior-odds intercept recalibration** ($\pi_{\text{true}}=0.30$ vs $\pi_{\text{smote}}=0.50$), tunes the **F2-score** threshold on `val.csv` (`0.10`), and evaluates holdout test metrics (`artifacts/model_evaluation/metrics.json`).
2. **Online Scoring Dashboard & REST API** (`dashboard/app.py`):
   - Loads `artifacts/model_trainer/model.joblib`, `artifacts/data_transformation/woe_rules.csv`, and `artifacts/model_trainer/lr_threshold.json` into `ScorecardExplainer` (`src/CustomerRiskPrediction/components/scorecard.py`).
   - Exposes every active model feature dynamically in the dark-mode Flask/Jinja2 web UI (`/`, `/model-info`), validates numeric bounds and category codes on both `POST /` and `POST /api/v1/predict`, scales calibrated log-odds to a `base_score=600` / `base_odds=50:1` / `pdo=20` scorecard, decomposes feature point contributions, aligns decisions with the calibrated PD threshold, and logs full feature payloads (`features_json`) to PostgreSQL (`prediction_audit`).

---

## 2. Tech Stack & Dependencies — What We Used and Why

> **Rationale Attribution:** Rationales stated in repository docs/templates/comments are marked **Documented**; rationales deduced from code usage are marked **Inferred**.

| Category | Tool / Library (Version) | Where It Is Used | Why It Is Used & Rationale |
| :--- | :--- | :--- | :--- |
| **Language** | Python `3.12` (`3.12-slim` in `Dockerfile`, `'3.12'` in CI, `>=3.12` in `pyproject.toml`, `3.12` in `.python-version`) | Entire codebase | Unified runtime across local dev, CI, and production Docker containers (**Inferred**). |
| **Data Manipulation** | `pandas` (`3.0.5` local), `numpy` (`2.5.2` local) | `src/woe_iv.py`, `components/*.py`, `research/` | Tabular ingestion, open-ended numerical binning (`pd.cut`, `pd.qcut`), WOE/IV aggregation, and vectorized log-odds/scorecard math (**Inferred**). |
| **ML & Metrics** | `scikit-learn` (`1.9.0` local) | `data_transformation.py`, `model_trainer.py`, `model_evaluation.py` | Stratified splits, ElasticNet `LogisticRegression(solver='saga')`, 5-fold `StratifiedKFold` CV, and evaluation metrics (**Documented** in `model_info.html` for linear interpretability on WOE features). |
| **Imbalance Handling** | `imbalanced-learn` (`0.14.2` local; `SMOTE`, `ImbPipeline`) | `model_trainer.py`, `requirements.txt` | Wraps `SMOTE` inside CV folds to balance training classes without leaking synthetic samples into validation folds (**Documented** in `model_trainer.py` & `model_info.html`). |
| **Hyperparameter Tuning** | `optuna` (`4.9.0` local) | `model_trainer.py`, `requirements.txt` | Deterministic 50-trial `TPESampler` search over `C` and `l1_ratio` maximizing 5-fold CV `roc_auc` (**Inferred**). |
| **Multicollinearity Check** | `statsmodels` (`0.14.6` local) | `model_trainer.py`, `research/02_preprocessing_eda.ipynb`, `requirements.txt` | Iterative `variance_inflation_factor` pruning (`VIF <= 5.0`) to stabilize linear scorecard weights (**Documented** in `model_trainer.py`). |
| **Serialization** | `joblib` (`1.5.3` local) | `utils/common.py`, `model_trainer.py`, `model_evaluation.py`, `scorecard.py` | Persists and loads `model.joblib` (**Inferred**). |
| **Web Framework & WSGI** | `Flask` (`3.1.3`), `Jinja2` (`3.1.6`), `gunicorn` | `dashboard/app.py`, `dashboard/templates/*.html`, `Dockerfile` | Serves the dynamic UI (`/`, `/model-info`) and `POST /api/v1/predict` JSON microservice via Gunicorn (**Documented** in `Dockerfile` & `README.md`). |
| **Database & ORM** | PostgreSQL (`postgres:15-alpine`), `SQLAlchemy` (`2.0.51`), `Flask-SQLAlchemy` (`3.1.1`), `psycopg2-binary` (`2.9.12`) | `docker-compose.yml`, `data_ingestion.py`, `dashboard/app.py` | Stores ingested source data (`raw.german_credit`) and per-request inference audit records (`prediction_audit`) using `postgresql+psycopg2://` (**Documented** in `README.md` & `app.py`). |
| **Config & Validation** | `PyYAML`, `python-box==6.0.2`, `ensure==1.0.2`, `python-dotenv` | `utils/common.py`, `configuration.py`, `data_ingestion.py`, `dashboard/app.py` | YAML parsing with `ConfigBox`, runtime type checks (`@ensure_annotations`), and `.env` loading (**Inferred**). |
| **Pipeline & Versioning** | `dvc` (`3.67.1` local) | `dvc.yaml`, `dvc.lock`, `.dvc/` | Defines the 4-stage ML DAG and dependency/parameter lineage (**Inferred**). |
| **Frontend Styling & Assets** | HTML5, Vanilla CSS3, inline SVG, Google Fonts (`Inter`) | `dashboard/templates/*.html`, `dashboard/static/css/style.css`, `assets/hero-radar.svg` | "Midnight Tech" dark-mode UI with animated SVG credit score gauge and zero-build frontend (**Documented** in `style.css`). |
| **Testing & Linting** | `pytest`, `flake8` | `tests/*.py`, `pyproject.toml`, `.github/workflows/main.yml` | Automated unit/API regression tests (19 tests) and CI syntax/complexity checks (**Inferred**). |
| **Containerization & CI/CD** | Docker, Docker Compose, GitHub Actions (`appleboy/ssh-action`), AWS EC2 | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.github/workflows/main.yml` | Automated lint, `pytest`, Docker build, and SSH deployment to AWS EC2 (`t2.micro`, Ubuntu) with image pruning and 512 MB swap (**Documented** in `main.yml` & `README.md`). |

---

## 3. Capabilities & Scope — What It Does vs. What It Does NOT Do

### What It Does (Implemented & Verified)

- **Idempotent Data Ingestion (`DataIngestion.download_data`)**: Reads `data/raw/german.data` (1,000 rows, 21 columns), remaps target `credit_risk` (`1 -> 0` Good, `2 -> 1` Bad), creates schema `raw` if absent, replaces `raw.german_credit` via `if_exists="replace"`, and writes `artifacts/data_ingestion/data.csv`.
- **Open-Ended Numerical Binning & WOE/IV Screening (`DataTransformation`, `src/woe_iv.py`)**:
  - Performs stratified 70/15/15 split (`700 / 150 / 150`, `random_state=42`).
  - Bins `age` (`[-np.inf, 25, 35, 45, 55, np.inf]` -> `<=25`, `26-35`, `36-45`, `46-55`, `56+`) and quantile-bins `duration` and `credit_amount` on training data with outer bounds forced to `-inf` and `+inf`.
  - Computes WOE/IV with $\epsilon = 10^{-6}$ smoothing and keeps features with `IV >= 0.02` (retaining 15 features across 67 bin rules in `woe_rules.csv`; `telephone` is dropped with `IV = 0.0029`).
  - Supports configurable fair-lending exclusion via `LogisticRegression.exclude_protected_attributes` in `params.yaml` (`personal_status_sex`, `foreign_worker`).
- **Leakage-Free Model Training & Prior-Odds Calibration (`ModelTrainer.train`)**:
  - Prunes features with `VIF > 5.0` (all 15 pass).
  - Runs 50 deterministic Optuna trials (`TPESampler(seed=random_state)`) using `ImbPipeline([("smote", SMOTE(...)), ("clf", LogisticRegression(...))])` inside 5-fold `StratifiedKFold` CV (`solver`, `max_iter`, `random_state`, `n_trials` read from `params.yaml`; `class_weight=None`).
  - Fits the final SMOTE + ElasticNet model on `train.csv` and applies the exact Bayes prior-odds intercept correction ($\Delta = -0.8473$, shifting intercept from SMOTE's 50% prior back to the 30% training default rate).
  - Tunes the F2-score optimal threshold (`0.10`, `val_f2_score = 0.7239`) on `val.csv` using calibrated probabilities and saves `artifacts/model_trainer/lr_threshold.json`.
- **Holdout Evaluation & Fairness Ablation (`ModelEvaluation.save_results`)**: Evaluates `test.csv` (150 rows) at the `val.csv`-tuned threshold and exports `metrics.json` (`ROC_AUC: 0.8095`, `Gini: 0.6190`, `PR_AUC: 0.6313`, `Recall: 0.9111`, `Precision: 0.3905`, `F1_Score: 0.5467`, `F2_Score: 0.7193`, `Brier_Score: 0.1565`, `Log_Loss: 0.4786`, `TN: 41, FP: 64, FN: 4, TP: 41`). Fairness ablation comparing `exclude_protected_attributes: false` vs `true` is recorded in `artifacts/model_evaluation/fairness_ablation.json`.
- **Calibrated Scorecard & Additive XAI (`ScorecardExplainer`)**: Scales calibrated log-odds (`Base 600`, `50:1` odds, `PDO 20`), parses open-ended intervals cleanly (`(-inf, ...]`, `(..., inf]`, `<=25`, `56+`), attributes additive per-feature score contributions, assigns 5 monotonic risk tiers aligned with calibrated PD, and derives underwriting decisions directly from `lr_threshold.json` (`PD < 0.10` -> `APPROVE`, `0.10 <= PD < 0.50` -> `MANUAL REVIEW`, `PD >= 0.50` -> `REJECT`).
- **Dynamic Full-Feature UI, Strict Input Validation & Audit Logging (`dashboard/app.py`)**:
  - Dynamically renders all 15 active model features (including `credit_amount` and all 10 `purpose` codes `A40`–`A410`) in `dashboard/templates/index.html`.
  - Validates numeric ranges (`age >= 18`, `duration > 0`, `credit_amount > 0`, finite) and valid category codes on both `POST /` (returns HTTP `400` with inline error list) and `POST /api/v1/predict` (returns HTTP `400` structured JSON error).
  - Uses `create_app()` factory with safe `init_db()` (with PostgreSQL `ALTER TABLE ... ADD COLUMN IF NOT EXISTS features_json TEXT` upgrade) so importing `dashboard.app` does not crash if PostgreSQL is offline.
  - Logs `timestamp` (UTC timezone-aware), `age`, `credit_amount`, `duration`, `credit_score`, `prob_default`, `decision`, `risk_grade`, and `features_json` to `prediction_audit`.
- **Automated Test Suite & CI/CD (`tests/`, `.github/workflows/main.yml`)**: 19 `pytest` tests covering WOE/IV/open-ended binning, prior-odds/scorecard math & `credit_amount` sensitivity, and Flask UI/API validation + SQLite audit persistence; CI runs `flake8`, `pytest -v`, `docker build`, and EC2 SSH deployment.

### What It Does NOT Do (Explicit Boundaries & Non-Goals)

- **No Authentication, Authorization, or Rate Limiting**: `/` and `/api/v1/predict` are unauthenticated with no API keys, RBAC, CSRF tokens, or request throttling.
- **No Audit Query UI or Outcome Feedback Loop**: `prediction_audit` is write-only from the application; there is no UI/API to browse past decisions, record actual loan defaults, or trigger retraining.
- **Four Raw Numerical Columns Remain Unused**: `installment_rate`, `residence_since`, `existing_credits`, and `dependents` from `german.data` are not binned into `candidate_features`, so they are not used by the model or exposed in the UI/API.
- **No Remote DVC Storage / Git-Tracked Artifacts**: `.dvc/config` is empty (0 bytes), and `artifacts/*` are tracked in Git so EC2 `git pull` receives model artifacts without `dvc pull`. Consequently, `dvc repro` errors on `artifacts/data_ingestion/data.csv` being Git-tracked; `python main.py` is used to regenerate artifacts.
- **No Challenger Models in Active Pipeline**: Only ElasticNet Logistic Regression (`model.joblib`) is trained and served; legacy `xgb`/`cb`/`stack` entries remain only in `artifacts/model_trainer/.gitignore` and historical log entries in `logs/running_logs.log`.

---

## 4. System Architecture & Data/Execution Flow

The repository combines a **configuration-driven 4-stage batch ML pipeline** (`main.py` / `src/CustomerRiskPrediction/`) with a **Flask application-factory web & API monolith** (`dashboard/app.py` via `create_app()`), sharing serialized artifacts in `artifacts/` and persistence in PostgreSQL 15.

### System Architecture Diagram

```mermaid
flowchart TB
    subgraph Offline["Offline ML Pipeline (python main.py)"]
        RAW["data/raw/german.data"] --> S1["Stage 1: DataIngestion (if_exists='replace')"]
        CFG["config/config.yaml & params.yaml"] --> CM["ConfigurationManager"]
        CM --> S1
        S1 -->|"artifacts/data_ingestion/data.csv"| S2["Stage 2: DataTransformation + src/woe_iv.py"]
        S2 -->|"train.csv, val.csv, test.csv, woe_rules.csv"| S3["Stage 3: ModelTrainer (VIF + ImbPipeline SMOTE CV + Optuna + Bayes Calibration)"]
        S2 -->|"val.csv (F2 tuning)"| S3
        S3 -->|"model.joblib, lr_threshold.json"| S4["Stage 4: ModelEvaluation"]
        S2 -->|"test.csv"| S4
        S4 -->|"metrics.json & fairness_ablation.json"| METRICS["Evaluation Artifacts"]
    end

    subgraph Runtime["Online Serving Stack (Docker Compose / Local)"]
        CLIENT["Browser / API Client"] -->|"HTTP :5000 (/, /model-info, /api/v1/predict)"| WEB["Gunicorn + Flask create_app() (dashboard/app.py)"]
        WEB -->|"Validate inputs"| EXP["ScorecardExplainer (scorecard.py)"]
        S3 -.->|"model.joblib & lr_threshold.json"| EXP
        S2 -.->|"woe_rules.csv"| EXP
        METRICS -.->|"Read by /model-info"| WEB
        S1 -->|"SQLAlchemy raw.german_credit"| PG[("PostgreSQL 15 (credit_risk_db)")]
        WEB -->|"Flask-SQLAlchemy prediction_audit"| PG
    end
```

### Core Execution / Data Flow Diagram

```mermaid
sequenceDiagram
    actor User as Loan Officer / API Client
    participant Flask as Flask App (dashboard/app.py)
    participant Exp as ScorecardExplainer
    participant DB as PostgreSQL (prediction_audit)

    Note over Flask,Exp: create_app(): load model.joblib, woe_rules.csv, lr_threshold.json; init_db()

    User->>Flask: POST / (HTML form) or POST /api/v1/predict (JSON)
    Flask->>Flask: _validate_and_extract() against FEATURE_SCHEMA & woe_rules
    alt Validation fails
        Flask-->>User: HTTP 400 (inline error alert or JSON errors list)
    else Valid payload
        Flask->>Exp: explain_customer(customer_data)
        loop For each of 15 features in model.feature_names_in_
            Exp->>Exp: map_to_woe(base_feature, val) [handles -inf..inf bounds]
            Exp->>Exp: log_odds += coef * woe_val; score += -factor * coef * woe_val
        end
        Exp->>Exp: PD = 1 / (1 + exp(-calibrated_log_odds))
        Exp->>Exp: assign_risk_grade(PD) & assign_decision(PD) [anchored to lr_threshold]
        Exp-->>Flask: score, PD, risk_grade, decision, top 5 Risk/Positive Drivers
        Flask->>DB: INSERT PredictionAudit(..., features_json=json.dumps(customer_data))
        DB-->>Flask: db_status ("success" or graceful rollback error string)
        Flask-->>User: Render index.html (200) or return JSON response (200)
    end
```

### Execution Lifecycle Walkthrough

1. **Training Lifecycle (`python main.py`)**:
   - `main.py` runs stages 01–04 sequentially via `DataIngestionTrainingPipeline`, `DataTransformationTrainingPipeline`, `ModelTrainerTrainingPipeline`, and `ModelEvaluationTrainingPipeline`.
   - `ConfigurationManager` reads `config/config.yaml` and `params.yaml` into frozen dataclasses (`config_entity.py`) and invokes each component (`download_data()`, `perform_transformation()`, `train()`, `save_results()`).
2. **Inference Lifecycle (`gunicorn --bind 0.0.0.0:5000 dashboard.app:app` or `python dashboard/app.py`)**:
   - `create_app()` loads `.env`, configures SQLAlchemy (`DATABASE_URL` override or `postgresql+psycopg2://...`), constructs `ScorecardExplainer` with `model.joblib`, `woe_rules.csv`, and `lr_threshold.json`, builds active UI fields from `woe_rules.csv`, and calls `init_db(flask_app)` safely.
   - `POST /` strictly requires and validates all 15 active fields; `POST /api/v1/predict` validates provided fields (applying defaults only for omitted optional keys) and returns `400` on invalid types, out-of-range numbers, or unknown category codes. Valid requests are scored via `explainer.explain_customer()`, logged to `prediction_audit` with `features_json`, and returned as HTML or JSON.

---

## 5. Complete Project Structure

### Directory Tree

*(Excludes `.git/`, `.venv/`, `.pytest_cache/`, `__pycache__/`, `.dvc/cache/`, and `.dvc/tmp/`.)*

```text
Customer_Risk/
├── .dvc/
│   ├── .gitignore                         # DVC-generated ignores for local cache/tmp
│   └── config                             # Empty DVC config (no remote configured)
├── .github/
│   └── workflows/
│       ├── .gitkeep                       # Initial workflow directory marker
│       └── main.yml                       # CI (flake8, pytest, docker build) & CD (EC2 SSH deploy)
├── artifacts/
│   ├── data_ingestion/
│   │   ├── .gitignore                     # DVC marker ignoring /data.csv
│   │   └── data.csv                       # Ingested 1,000-row dataset with mapped binary target
│   ├── data_transformation/
│   │   ├── .gitignore                     # DVC marker ignoring split & rule CSVs
│   │   ├── test.csv                       # 150-row holdout test split with 15 WOE columns
│   │   ├── train.csv                      # 700-row training split with 15 WOE columns
│   │   ├── val.csv                        # 150-row validation split used for F2 threshold tuning
│   │   └── woe_rules.csv                  # 67 WOE/IV bin rules across 15 retained features
│   ├── model_evaluation/
│   │   ├── .gitignore                     # DVC marker ignoring /metrics.json
│   │   ├── fairness_ablation.json         # Holdout comparison for exclude_protected_attributes false vs true
│   │   └── metrics.json                   # Holdout test evaluation metrics & confusion matrix
│   └── model_trainer/
│       ├── .gitignore                     # DVC marker ignoring model artifacts & legacy model names
│       ├── lr_threshold.json              # Val-tuned F2 threshold (0.10) + prior-odds metadata
│       └── model.joblib                   # Calibrated ElasticNet LogisticRegression (15 features)
├── assets/
│   └── hero-radar.svg                     # Animated SVG radar graphic embedded in README.md
├── config/
│   └── config.yaml                        # Artifact paths, raw source path, and DB table name
├── dashboard/
│   ├── static/
│   │   └── css/
│   │       └── style.css                  # "Midnight Tech" dark-mode theme & gauge/bar styles
│   ├── templates/
│   │   ├── index.html                     # Dynamic 15-feature form, validation errors, SVG gauge & XAI drivers
│   │   └── model_info.html                # Holdout metrics, confusion matrix & calibrated methodology page
│   └── app.py                             # Flask app factory, validation, REST API & PredictionAudit ORM
├── data/
│   └── raw/
│       └── german.data                    # Raw Statlog German Credit dataset (1,000 rows, space-delimited)
├── logs/
│   └── running_logs.log                   # Persistent pipeline execution logs
├── research/
│   └── 02_preprocessing_eda.ipynb         # EDA, train/val/test split, WOE/IV & VIF exploration notebook
├── src/
│   ├── CustomerRiskPrediction/
│   │   ├── __init__.py                    # Package marker
│   │   ├── exception.py                   # CustomException formatting script filename & line number
│   │   ├── logger.py                      # Shared file + stdout logger ("CustomerRiskPredictionLogger")
│   │   ├── components/
│   │   │   ├── __init__.py                # Package marker
│   │   │   ├── data_ingestion.py          # Stage 1: raw parse, Postgres replace load, CSV export
│   │   │   ├── data_transformation.py     # Stage 2: stratified split, open-ended binning, WOE/IV
│   │   │   ├── model_evaluation.py        # Stage 4: test-set scoring & metrics.json generation
│   │   │   ├── model_trainer.py           # Stage 3: VIF, SMOTE-in-CV Optuna LR, Bayes recalibration, val F2
│   │   │   └── scorecard.py               # ScorecardExplainer: scaling, PD-aligned decisions & XAI
│   │   ├── config/
│   │   │   ├── __init__.py                # Package marker
│   │   │   └── configuration.py           # ConfigurationManager mapping YAML to config dataclasses
│   │   ├── constants/
│   │   │   └── __init__.py                # CONFIG_FILE_PATH & PARAMS_FILE_PATH constants
│   │   ├── entity/
│   │   │   ├── __init__.py                # Package marker
│   │   │   └── config_entity.py           # Frozen dataclasses for pipeline stage configs
│   │   ├── pipeline/
│   │   │   ├── __init__.py                # Package marker
│   │   │   ├── stage_01_data_ingestion.py # Entrypoint for Stage 1
│   │   │   ├── stage_02_data_transformation.py # Entrypoint for Stage 2
│   │   │   ├── stage_03_model_trainer.py  # Entrypoint for Stage 3
│   │   │   └── stage_04_model_evaluation.py # Entrypoint for Stage 4
│   │   └── utils/
│   │       ├── __init__.py                # Package marker
│   │       └── common.py                  # YAML/JSON/Joblib I/O and directory helpers
│   ├── customer_risk.egg-info/            # Editable install metadata generated by setuptools
│   └── woe_iv.py                          # calculate_woe_iv() and transform_to_woe() helpers
├── tests/
│   ├── test_api.py                        # Flask UI/API & SQLite PredictionAudit integration tests (10 cases)
│   ├── test_scorecard.py                  # Prior-odds, scorecard math, XAI & credit_amount tests (5 tests)
│   └── test_woe_iv.py                     # WOE/IV, smoothing & open-ended binning tests (4 tests)
├── .dockerignore                          # Excludes venvs, .git, .dvc, data/, logs/, research/, tests/, .env
├── .dvcignore                             # Empty DVC ignore file
├── .env                                   # Local untracked PostgreSQL credentials (gitignored)
├── .env.example                           # Placeholder environment template committed to Git
├── .gitignore                             # Ignores Python build caches, .venv, .env, cv_bullet_points.md
├── .python-version                        # Specifies Python 3.12
├── Customer Risk.gif                      # Demo screen recording embedded in README.md (~21 MB)
├── PROJECT_OVERVIEW.md                    # Comprehensive ground-truth architecture & codebase reference
├── cv_bullet_points.md                    # Portfolio/resume bullet points (gitignored locally)
├── docker-compose.yml                     # Multi-container orchestration (postgres:15-alpine + Flask web)
├── Dockerfile                             # python:3.12-slim image (binary wheels + editable local package)
├── dvc.lock                               # Historical DVC lockfile
├── dvc.yaml                               # 4-stage DVC pipeline definition
├── main.py                                # Sequential Python runner for all 4 ML pipeline stages
├── params.yaml                            # Hyperparameter, trial count, and fairness config
├── pyproject.toml                         # PEP 621 metadata + pytest pythonpath/testpaths config
├── README.md                              # Project documentation, live demo badges & setup guide
├── requirements.prod.txt                  # Lean runtime dependencies for Docker container
├── requirements.txt                       # Full development, ML, and test dependencies (includes -e .)
├── setup.py                               # Setuptools build script exposing src/CustomerRiskPrediction
└── template.py                            # Initial project scaffolding script
```

---

## 6. Deep Dive into Core Modules & Logic

### 6.1 Stage 1 — Data Ingestion (`data_ingestion.py`)
`DataIngestion.download_data()` loads DB credentials via `load_dotenv()`, URL-encodes the password, parses `data/raw/german.data` into 21 columns, maps `credit_risk` (`1 -> 0`, `2 -> 1`), creates schema `raw` if needed, writes rows to `raw.german_credit` using `if_exists="replace"` (preventing duplicate rows across runs), and exports `artifacts/data_ingestion/data.csv`.

### 6.2 Stage 2 — WOE/IV & Open-Ended Binning (`src/woe_iv.py`, `data_transformation.py`)
1. **Stratified Split**: 70% train (`700`), 15% validation (`150`), 15% test (`150`) with `random_state=42`.
2. **Open-Ended Numerical Binning**:
   - `age`: `bins=[-np.inf, 25, 35, 45, 55, np.inf]`, labels `['<=25', '26-35', '36-45', '46-55', '56+']`.
   - `duration` and `credit_amount`: `_qcut_open_ended()` fits 5-quantile `pd.qcut` edges on `train`, sets `bin_edges[0] = -np.inf` and `bin_edges[-1] = np.inf`, and applies `pd.cut` across all three splits.
   - Four remaining numeric columns (`installment_rate`, `residence_since`, `existing_credits`, `dependents`) are retained in the CSVs but excluded from `candidate_features`.
3. **WOE / IV & Protected Attribute Toggle**:
   - If `exclude_protected_attributes` is `true`, `personal_status_sex` and `foreign_worker` are removed before screening.
   - `calculate_woe_iv` applies $\epsilon = 10^{-6}$ smoothing for zero-count bins and retains features with $\text{IV} \ge 0.02$. Under default `exclude_protected_attributes: false`, 15 of 16 candidates pass (`telephone` is removed with `IV = 0.0029`), producing 67 bin rules in `woe_rules.csv`.

### 6.3 Stage 3 — Leakage-Free Model Training & Bayes Recalibration (`model_trainer.py`)
1. **VIF Pruning**: Iteratively drops features with `VIF > 5.0`; all 15 WOE features pass.
2. **Leakage-Free SMOTE CV + Optuna**: Uses `params.yaml` (`solver='saga'`, `max_iter=1000`, `random_state=42`, `n_trials=50`). Each Optuna trial evaluates `ImbPipeline([("smote", SMOTE(random_state=42)), ("clf", LogisticRegression(..., class_weight=None))])` via 5-fold `StratifiedKFold` CV maximizing `roc_auc`, using `TPESampler(seed=42)`.
3. **Final Fit & Bayes Prior-Odds Intercept Recalibration**: Fits SMOTE + `LogisticRegression` on full `train.csv` (`700 -> 980` rows), then shifts `lr.intercept_` by:
   $$\Delta = \ln\!\left(\frac{\pi_{\text{true}}}{1 - \pi_{\text{true}}}\right) - \ln\!\left(\frac{\pi_{\text{smote}}}{1 - \pi_{\text{smote}}}\right) = \ln\!\left(\frac{0.3}{0.7}\right) - \ln(1) = -0.8473$$
   Persisted `model.joblib` has `C=0.191071`, `l1_ratio=0.009637`, `class_weight=None`, and calibrated `intercept_=[-0.895607]`.
4. **Validation F2 Threshold Tuning**: Sweeps `np.linspace(0.10, 0.90, 81)` on `val.csv` (`X_val`, `y_val`) using calibrated probabilities to maximize `fbeta_score(..., beta=2.0)`, saving `lr_threshold = 0.10` (`val_f2_score = 0.7239`) to `artifacts/model_trainer/lr_threshold.json`.

### 6.4 Stage 4 — Holdout Evaluation & Fairness Ablation (`model_evaluation.py`)
Holdout metrics (`artifacts/model_evaluation/metrics.json`) and ablation comparison (`artifacts/model_evaluation/fairness_ablation.json`) on `test.csv` (150 rows: 105 Good, 45 Bad):

| Metric | `exclude_protected_attributes: false` (Default) | `exclude_protected_attributes: true` |
| :--- | :---: | :---: |
| **ROC_AUC / Gini** | `0.8095` / `0.6190` | `0.8030` / `0.6059` |
| **PR_AUC** | `0.6313` | `0.6352` |
| **Recall / Precision** | `0.9111` / `0.3905` | `0.8222` / `0.5139` |
| **F1_Score / F2_Score** | `0.5467` / `0.7193` | `0.6325` / `0.7341` |
| **Brier_Score / Log_Loss** | `0.1565` / `0.4786` | `0.1579` / `0.4835` |
| **Threshold (`val.csv` F2)** | `0.10` | `0.24` |
| **Confusion Matrix** | `TN: 41, FP: 64, FN: 4, TP: 41` | `TN: 70, FP: 35, FN: 8, TP: 37` |

`exclude_protected_attributes: false` is retained as the default in `params.yaml` because excluding protected attributes reduced holdout Recall below `0.88` (`0.8222`).

### 6.5 Scorecard Scaling, PD-Aligned Decisions & XAI (`scorecard.py`)
`ScorecardExplainer` uses `base_score=600`, `base_odds=50`, `pdo=20` (`factor = 28.8539`, `offset = 487.1229`) and reads `lr_threshold` (`0.10`):
- **Score & PD**: $\text{Score} = \text{round}(\text{offset} - \text{factor} \cdot \beta_0^{\text{cal}} + \sum_j (-\text{factor} \cdot \beta_j \cdot \text{WOE}_j))$, matching `model.predict_proba` via $\text{PD} = 1 / (1 + e^{-\text{log\_odds}})$.
- **Interval Parsing (`_match_interval`)**: Parses `<=25`, `56+`, `(-inf, ...]`, `(..., inf]`, and closed/half-open brackets for any `*_binned` feature.
- **Calibrated Underwriting Decisions & 5-Tier Risk Grades**:
  - `approve_pd_max = lr_threshold` (`0.10`, `approve_score_min = 551`) and `reject_pd_min = min(0.85, max(0.50, round(lr_threshold * 2.0, 4)))` (`0.50`, `reject_score_max = 487`).
  - `APPROVE`: `PD < 0.10` (`Very Low Risk` < 5%, `Low Risk` 5%–<10%).
  - `MANUAL REVIEW`: `0.10 <= PD < 0.50` (`Moderate Risk` 10%–<30%, `High Risk` 30%–<50%).
  - `REJECT`: `PD >= 0.50` (`Very High Risk`).

### 6.6 Web Dashboard, Validation & Audit Schema (`dashboard/app.py`)
- **App Factory & Safe DB Init**: `create_app(config_overrides=None)` initializes `db` (`SQLAlchemy`) and `ScorecardExplainer`, builds `active_fields` dynamically from `FEATURE_SCHEMA` + `explainer.get_active_base_features()`, and runs `init_db()` gracefully in non-testing mode (including `ALTER TABLE prediction_audit ADD COLUMN IF NOT EXISTS features_json TEXT` on PostgreSQL).
- **ORM Schema (`PredictionAudit` -> `prediction_audit`)**: `id` (PK), `timestamp` (UTC timezone-aware), `age`, `credit_amount`, `duration`, `credit_score`, `prob_default`, `decision`, `risk_grade`, and `features_json` (`Text`).
- **Endpoints**:
  - `GET /`, `POST /`: Renders all 15 active fields (`age`, `duration`, `credit_amount`, and all active categorical features with all 10 `purpose` codes `A40`–`A410`); returns `400` with inline error list on invalid inputs.
  - `GET /model-info`: Displays `metrics.json` metrics, confusion matrix, and calibrated methodology.
  - `POST /api/v1/predict`: Validates JSON inputs (applying defaults only for omitted optional keys), returns `400` JSON on invalid/empty inputs, logs `PredictionAudit`, and returns `200` JSON with `credit_score`, `probability_of_default`, `risk_grade`, `decision`, `decision_thresholds`, `features_used`, `status`, and `db_status`.

---

## 7. Configuration, Environment & External Integrations

### Environment Variables

| Variable | Default in `dashboard/app.py` | `.env.example` | `docker-compose.yml` | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `DB_HOST` | `localhost` | `localhost` | `db` (`web` service) | PostgreSQL hostname |
| `DB_PORT` | `5432` | `5432` | `5432` (`web` service) | PostgreSQL port |
| `DB_NAME` | `credit_risk` | `credit_risk` | `${DB_NAME:-credit_risk}` | Database name |
| `DB_USER` | `postgres` | `postgres` | `${DB_USER:-postgres}` | PostgreSQL username |
| `DB_PASSWORD` | `postgres` | `change_me_db_password` | `${DB_PASSWORD:?Set DB_PASSWORD in .env}` | PostgreSQL password (required by `docker-compose.yml` & `data_ingestion.py`) |
| `DATABASE_URL` | *(unset)* | *(unset)* | *(unset)* | Optional full SQLAlchemy URI override (used in `tests/test_api.py` for SQLite) |
| `FLASK_DEBUG` | `false` | `false` | *(unset)* | Enables Flask debug mode only when `"true"` |
| `FLASK_APP` / `FLASK_ENV` | — | — | `dashboard/app.py` / `production` (in `Dockerfile`) | Container WSGI metadata |

GitHub Actions CD requires `EC2_HOST`, `EC2_USERNAME`, and `EC2_SSH_KEY` secrets. `.env` is untracked and gitignored locally; `.github/workflows/main.yml` backs up and restores `.env` on EC2 across `git pull`.

### Static Configuration Files

- **`config/config.yaml`**: Configures `artifacts_root`, raw/processed paths for all 4 stages (`val_data_path` wired to `model_trainer`), and `table_name: raw.german_credit`.
- **`params.yaml`**: Configures `LogisticRegression` (`max_iter: 1000`, `random_state: 42`, `solver: 'saga'`, `n_trials: 50`, `exclude_protected_attributes: false`).

### External Datasets & Services

- **Statlog German Credit Dataset (`data/raw/german.data`)**: Bundled locally (1,000 rows).
- **PostgreSQL 15 (`credit_risk_db`)**: Stores `raw.german_credit` and `prediction_audit`.
- **Google Fonts CDN**: Loads `Inter` stylesheet in `index.html` and `model_info.html`.
- **AWS EC2 (Ubuntu)**: Deployment target in `.github/workflows/main.yml`, stopping old `credit_risk_web`, pruning images, ensuring 512 MB swap, and running `sudo docker-compose up --build -d` under `set -e`.

---

## 8. Setup, Usage & Testing

### Prerequisites

- **Dockerized Runtime**: Docker & Docker Compose (`python:3.12-slim` + `postgres:15-alpine`) and a populated `.env` file (copied from `.env.example`).
- **Local Python Dev / Pipeline**: Python `3.12+` and PostgreSQL running on `DB_HOST:DB_PORT`.

### Running via Docker Compose

```bash
cp .env.example .env
# Edit .env with your PostgreSQL password
docker-compose up --build -d
```

- Web Dashboard: `http://localhost:5000`
- Model Metrics Page: `http://localhost:5000/model-info`
- REST API: `POST http://localhost:5000/api/v1/predict`

### Local Development & ML Pipeline Execution

1. **Install development, ML, and test dependencies**:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Run the 4-stage ML training & evaluation pipeline**:
   ```bash
   python main.py
   ```
3. **Run the Flask app locally**:
   ```bash
   python dashboard/app.py
   ```
4. **Run standalone scorecard smoke test**:
   ```bash
   python src/CustomerRiskPrediction/components/scorecard.py
   ```

### Automated Tests & CI Linting

- **Run pytest suite (19 tests across `tests/test_woe_iv.py`, `tests/test_scorecard.py`, `tests/test_api.py`)**:
  ```bash
  pytest -v
  ```
- **Run flake8 checks (matching `.github/workflows/main.yml`)**:
  ```bash
  flake8 . --exclude=.venv --count --select=E9,F63,F7,F82 --show-source --statistics
  flake8 . --exclude=.venv --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
  ```

---

## 9. Known Limitations, Technical Debt & Potential Improvements

1. **No Authentication, CSRF, or Rate Limiting**: `/` and `/api/v1/predict` remain open without API key auth, user sessions, CSRF tokens, or request throttling.
2. **DVC Tracking Conflict with Git-Tracked Artifacts**: `artifacts/*` remain tracked in Git so EC2 `git pull` has model files without `dvc pull` (`.dvc/config` is empty). As a result, `dvc repro` fails on `data_ingestion` due to `artifacts/data_ingestion/data.csv` being Git-tracked, and `dvc.lock` reflects the pre-refactor pipeline; `python main.py` is the active pipeline runner. Configuring a remote DVC store (e.g. S3) and untracking `artifacts/*` from Git would resolve this.
3. **Unused Raw Numerical Columns**: `installment_rate`, `residence_since`, `existing_credits`, and `dependents` are ingested into `data.csv` and `raw.german_credit` but are not binned or consumed by the model/UI.
4. **No Audit Log Retrieval or Monitoring Loop**: `prediction_audit` has no read/export endpoints, and there is no data/score drift monitoring or ground-truth outcome feedback job.
5. **Minor Code Hygiene & Packaging Rough Edges**:
   - `src/CustomerRiskPrediction/components/data_transformation.py` still appends `src/` to `sys.path` to import `src/woe_iv.py` instead of placing `woe_iv.py` inside `src/CustomerRiskPrediction/`.
   - `src/CustomerRiskPrediction/exception.py` (`CustomException`) is unused across pipeline components.
   - Non-blocking `flake8` complexity/style warnings (`--exit-zero`, e.g., `_validate_and_extract` / `create_app` McCabe complexity in `dashboard/app.py`) remain.
   - `requirements.prod.txt` and `requirements.txt` leave ML library versions unpinned (`scikit-learn`, `pandas`, `numpy`), which causes a `scikit-learn` `InconsistentVersionWarning` if `model.joblib` is trained on a different patch version than the container runtime.
