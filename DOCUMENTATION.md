# Finance AI — AI Financial Decision System

## Complete Project Documentation

---

### **Project Title:** Finance AI — An AI-Powered Financial Decision System
### **Author:** Gunashekar
### **Date:** April 2026
### **Version:** 1.0.0

---

## Abstract

Finance AI is a production-grade, full-stack web application that leverages multiple Machine Learning and Deep Learning models — including TensorFlow Neural Networks, Isolation Forest, Autoencoders, XGBoost, and Facebook Prophet — to provide intelligent financial risk assessment, anomaly detection, spending forecasting, budget optimization, investment advisory, and goal planning. The system is augmented with Google Gemini (LLM) for conversational financial advisory and CrewAI multi-agent orchestration for real-time stock market analysis via yFinance.

The backend is built on **FastAPI** (Python), the frontend on **React.js** (Vite), with **SQLite** as the database and **JWT** for authentication. The project is designed for academic demonstration and real-world deployment.

---

# Table of Contents

1. [Introduction](#1-introduction)
2. [Background Concepts](#2-background-concepts)
3. [System Architecture](#3-system-architecture)
4. [Project Setup](#4-project-setup)
5. [Folder Structure Explanation](#5-folder-structure-explanation)
6. [Core Implementation — Backend](#6-core-implementation--backend)
7. [Core Implementation — Frontend](#7-core-implementation--frontend)
8. [Deep Dive into Important Code](#8-deep-dive-into-important-code)
9. [Data Flow](#9-data-flow)
10. [Features](#10-features)
11. [Challenges Faced](#11-challenges-faced)
12. [Optimization & Improvements](#12-optimization--improvements)
13. [Testing](#13-testing)
14. [Deployment](#14-deployment)
15. [Conclusion](#15-conclusion)

---

# 1. Introduction

## 1.1 Problem Statement

Individuals without financial expertise often make poor decisions regarding spending, saving, investing, and debt management. Traditional banking tools offer limited personalization. There is no single platform that combines ML-driven risk prediction, anomaly detection, spending forecasting, and AI chatbot advisory into one unified interface.

## 1.2 Motivation

- Over 76% of Indian millennials lack formal financial literacy (RBI Survey, 2023).
- Existing fintech apps focus on payments, not intelligent advisory.
- Advances in ML/DL (TensorFlow, XGBoost, Prophet) and LLMs (Google Gemini) now make it feasible to build truly intelligent financial systems.

## 1.3 Objectives

1. Build a TensorFlow Neural Network to predict financial risk scores from 8 profile features.
2. Deploy Isolation Forest + Autoencoder dual-model pipeline for real-time transaction anomaly detection.
3. Use XGBoost + Prophet for spending behavior forecasting.
4. Integrate Google Gemini LLM as a finance-specialized AI chatbot with query classification.
5. Use CrewAI multi-agent framework + yFinance for real-time stock market analysis.
6. Deliver a premium, dark-mode, glassmorphic React UI connecting all engines seamlessly.

## 1.4 Real-World Use Cases

| Use Case | AI Engine Used |
|---|---|
| "Am I at risk of loan default?" | TensorFlow Risk Predictor |
| "Is this ₹1,45,000 purchase suspicious?" | Isolation Forest + Autoencoder |
| "How much will I spend next month?" | Prophet Time-Series + XGBoost |
| "How should I restructure my budget?" | Budget Optimizer (50/30/20 Rule) |
| "Can I safely invest ₹30,000/month?" | Investment Calculator |
| "Should I buy AAPL stock?" | CrewAI + yFinance Agent |
| "What's a good SIP strategy for me?" | Gemini LLM Chatbot |
| "Can I save ₹8,00,000 for a car in 2 years?" | Goal Planner Engine |

---

# 2. Background Concepts

## 2.1 Machine Learning Concepts

### 2.1.1 TensorFlow Neural Network (ReLU-based)
A feedforward neural network with ReLU (Rectified Linear Unit) activation functions. ReLU introduces non-linearity by outputting `max(0, x)`. The network architecture used:
- Input Layer: 8 neurons (one per financial feature)
- Hidden Layer 1: 64 neurons, ReLU, 30% Dropout
- Hidden Layer 2: 32 neurons, ReLU, 20% Dropout
- Output Layer: 1 neuron, Sigmoid (binary classification: high-risk vs low-risk)
- Loss: Binary Crossentropy
- Optimizer: Adam

### 2.1.2 Isolation Forest
An unsupervised anomaly detection algorithm that works by randomly selecting a feature and then randomly selecting a split value. Anomalies (outliers) are isolated in fewer partitions/splits than normal data points. A `contamination` parameter of 0.05 means the model expects ~5% of data points to be anomalies.

### 2.1.3 Autoencoder
A neural network trained to reconstruct its own input. Architecture: `input → encoder (compress) → decoder (reconstruct) → output`. If the reconstruction error for a data point is high (above threshold 0.5), it means the data is unusual/anomalous.

### 2.1.4 XGBoost (Extreme Gradient Boosting)
An ensemble learning method using gradient-boosted decision trees. Used here to predict `Budget_Utilized` from `Amount` and `Credit_Score`. It excels at structured/tabular data with high accuracy.

### 2.1.5 Facebook Prophet
A time-series forecasting model developed by Meta. It decomposes time-series into: trend + seasonality + holidays. Used to predict daily spending patterns for the next 30 days.

### 2.1.6 CrewAI
A multi-agent orchestration framework. Each "Agent" has a role, goal, and backstory. "Tasks" are assigned to agents. A "Crew" coordinates the execution. Used here to create autonomous stock market analyst agents.

## 2.2 Technologies Used

| Technology | Role | Why Chosen |
|---|---|---|
| **FastAPI** | Backend REST API | Async support, auto-documentation, Pydantic validation |
| **React.js (Vite)** | Frontend SPA | Component-based, fast HMR, large ecosystem |
| **SQLAlchemy** | ORM | Pythonic DB access, supports SQLite/PostgreSQL |
| **SQLite** | Database | Zero-config, file-based, perfect for prototyping |
| **TensorFlow 2.16** | Neural Networks | Industry standard, Keras API, GPU support |
| **scikit-learn** | Isolation Forest, StandardScaler | Best-in-class ML utilities |
| **XGBoost** | Gradient Boosting | State-of-the-art for tabular data |
| **Prophet** | Time-series forecasting | Handles seasonality automatically |
| **Google Gemini** | LLM Chatbot | Advanced reasoning, free tier available |
| **CrewAI** | Multi-agent AI | Autonomous agent orchestration |
| **yFinance** | Stock data API | Free real-time Yahoo Finance data |
| **JWT (python-jose)** | Authentication | Stateless, scalable token-based auth |
| **bcrypt (passlib)** | Password hashing | Industry-standard secure hashing |
| **Axios** | HTTP client (frontend) | Promise-based, interceptor support |
| **Recharts** | Data visualization | React-native charting library |

---

# 3. System Architecture

## 3.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        FRONTEND (React + Vite)                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────┐ │
│  │Dashboard │ │ Ledger   │ │ AI Chat  │ │ Stocks   │ │ Goals │ │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └───────┘ │
│            ↕ Axios HTTP (JWT Bearer Token)                      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                      BACKEND (FastAPI)                           │
│  ┌────────┐  ┌─────────────┐  ┌──────────────┐  ┌───────────┐  │
│  │ Auth   │  │ Transactions│  │   Analysis   │  │  Profile  │  │
│  │ Route  │  │   Route     │  │    Route     │  │   Route   │  │
│  └────────┘  └─────────────┘  └──────────────┘  └───────────┘  │
│  ┌────────┐  ┌─────────────┐  ┌──────────────┐                 │
│  │ Query  │  │   Stocks    │  │    Goals     │                 │
│  │ Route  │  │   Route     │  │    Route     │                 │
│  └────────┘  └─────────────┘  └──────────────┘                 │
│                         ↕                                       │
│  ┌──────────────── AI ENGINE LAYER ──────────────────────────┐  │
│  │ Risk Predictor    │ Anomaly Detector   │ Spending Forecast│  │
│  │ (TensorFlow)      │ (IsoForest+AE)     │ (XGBoost+Prophet)│  │
│  │ Budget Optimizer  │ Investment Calc     │ Goal Planner     │  │
│  │ Query Classifier  │ Gemini Chat (LLM)  │ Stock Agent      │  │
│  │                   │                    │ (CrewAI+yFinance)│  │
│  └───────────────────┴────────────────────┴──────────────────┘  │
│                         ↕                                       │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                    SQLite Database                           ││
│  │  users │ financial_profiles │ transactions │ goals          ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

## 3.2 Component Breakdown

| Layer | Components | Purpose |
|---|---|---|
| **Presentation** | React Pages (6), Navbar, AuthContext | User interface & state management |
| **API Gateway** | FastAPI Routes (7) | REST endpoints, request validation |
| **Business Logic** | AI Engines (8) | ML inference, calculations, LLM calls |
| **Data Access** | SQLAlchemy Models (4) | ORM-based database operations |
| **Storage** | SQLite (`finance.db`) | Persistent data storage |
| **ML Artifacts** | `ml_models/` directory | Pre-trained model files (.h5, .pkl, .json) |

---

# 4. Project Setup

## 4.1 Prerequisites

- Python 3.10+
- Node.js 18+
- Git

## 4.2 Backend Setup

```bash
# Clone the repository
git clone <repository-url>
cd project-at

# Create Python virtual environment
cd backend
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 4.3 Environment Configuration

Create a `.env` file inside `backend/`:

```env
SECRET_KEY=your-secret-key-here
DATABASE_URL=sqlite:///./finance.db
GEMINI_API_KEY=your-google-gemini-api-key
```

## 4.4 Dataset Generation & Model Training

```bash
# Step 1: Generate the synthetic dataset (110,000+ profiles)
python app/engine/generate_dataset.py

# Step 2: Train Risk Prediction Model (TensorFlow)
python ml_models/train_risk_model.py

# Step 3: Train Anomaly Detection Models (Isolation Forest + Autoencoder)
python ml_models/train_anomaly_model.py

# Step 4: Train Spending Forecaster (XGBoost + Prophet)
python ml_models/train_spending_model.py
```

## 4.5 Database Seeding

```bash
python scripts/seed_db.py
# Output: Test Credentials -> Username: testuser | Password: password123
```

## 4.6 Running the Backend

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 4.7 Frontend Setup

```bash
cd ../frontend
npm install
npm run dev
# Runs on http://localhost:5173
```

---

# 5. Folder Structure Explanation

```
project-at/
├── backend/
│   ├── .env                        # Environment variables (secrets, API keys)
│   ├── requirements.txt            # Python dependencies
│   ├── finance.db                  # SQLite database file (auto-generated)
│   ├── app/
│   │   ├── __init__.py             # Makes 'app' a Python package
│   │   ├── main.py                 # FastAPI application entry point
│   │   ├── config.py               # Centralized configuration (Settings class)
│   │   ├── database.py             # SQLAlchemy engine, session, and init
│   │   ├── auth.py                 # JWT utilities (hash, verify, create token)
│   │   ├── models/                 # SQLAlchemy ORM Models
│   │   │   ├── user.py             # User table (username, password, age)
│   │   │   ├── profile.py          # FinancialProfile table (income, expenses, etc.)
│   │   │   ├── transaction.py      # Transaction table (date, amount, type)
│   │   │   └── goal.py             # Goal table (name, target, current amount)
│   │   ├── schemas/                # Pydantic validation schemas
│   │   │   ├── user.py             # UserCreate, UserLogin, Token schemas
│   │   │   ├── profile.py          # ProfileCreate, ProfileResponse schemas
│   │   │   └── transaction.py      # TransactionCreate, TransactionResponse
│   │   ├── routes/                 # FastAPI API route handlers
│   │   │   ├── auth.py             # /api/auth/* (register, login, me)
│   │   │   ├── profile.py          # /api/profile (create/update, get)
│   │   │   ├── transactions.py     # /api/transactions (CRUD + anomaly)
│   │   │   ├── analysis.py         # /api/analysis/dashboard (main dashboard)
│   │   │   ├── goals.py            # /api/goals (CRUD + AI plan)
│   │   │   ├── query.py            # /api/query/ (Gemini chatbot)
│   │   │   └── stocks.py           # /api/stocks/* (yFinance + CrewAI)
│   │   └── engine/                 # AI/ML Engine Layer
│   │       ├── risk_predictor.py       # TensorFlow risk score prediction
│   │       ├── anomaly_detector.py     # Isolation Forest + Autoencoder
│   │       ├── spending_forecaster.py  # XGBoost + Prophet forecasting
│   │       ├── budget_optimizer.py     # 50/30/20 rule optimizer
│   │       ├── investment_calculator.py# Investment capacity analysis
│   │       ├── goal_planner.py         # AI-driven savings timeline
│   │       ├── query_classifier.py     # Finance-domain query filter
│   │       ├── gemini_chat.py          # Google Gemini LLM integration
│   │       ├── stock_agent.py          # CrewAI + yFinance stock analysis
│   │       └── generate_dataset.py     # Synthetic dataset generator
│   ├── ml_models/                  # Trained ML model artifacts
│   │   ├── risk_model.h5           # TensorFlow risk neural network
│   │   ├── risk_scaler.pkl         # StandardScaler for risk model
│   │   ├── isolation_forest.pkl    # Scikit-learn Isolation Forest
│   │   ├── autoencoder.h5          # TensorFlow Autoencoder
│   │   ├── anomaly_scaler.pkl      # StandardScaler for anomaly models
│   │   ├── spending_xgboost.pkl    # XGBoost spending predictor
│   │   ├── spending_prophet.json   # Prophet time-series model (JSON serialized)
│   │   ├── train_risk_model.py     # Training script: Risk Model
│   │   ├── train_anomaly_model.py  # Training script: Anomaly Models
│   │   └── train_spending_model.py # Training script: Spending Models
│   ├── data/
│   │   ├── raw/                    # Raw source datasets (.csv)
│   │   └── processed/              # Generated datasets (financial_profiles.csv)
│   └── scripts/
│       └── seed_db.py              # Database seeder (test user + data)
│
├── frontend/
│   ├── package.json                # Node.js dependencies
│   ├── vite.config.js              # Vite bundler configuration
│   ├── index.html                  # HTML entry point
│   └── src/
│       ├── main.jsx                # React DOM render entry
│       ├── App.jsx                 # Root component with routing
│       ├── index.css               # Global CSS (dark theme, glassmorphism)
│       ├── App.css                 # Additional component styles
│       ├── context/
│       │   └── AuthContext.jsx     # JWT auth state management
│       ├── services/
│       │   └── api.js              # Axios instance with interceptors
│       ├── components/
│       │   └── Navbar.jsx          # Navigation sidebar
│       └── pages/
│           ├── Login.jsx           # Authentication page
│           ├── Dashboard.jsx       # Executive overview + profile init
│           ├── AddDetails.jsx      # Ledger (transaction CRUD)
│           ├── AIAssistant.jsx     # Gemini chatbot interface
│           ├── StockAnalysis.jsx   # yFinance + CrewAI stock page
│           └── Goals.jsx           # Financial goals + AI planner
```

---

# 6. Core Implementation — Backend

## 6.1 Application Entry Point (`main.py`)

The FastAPI application is initialized with CORS middleware to allow the React frontend (running on port 5173) to communicate with the backend (port 8000). All 7 route modules are registered as routers. The `on_startup` event triggers `init_db()` which creates all SQLite tables if they don't exist.

```python
app = FastAPI(title="Finance AI", version="1.0.0")

app.add_middleware(CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

app.include_router(auth.router)       # /api/auth
app.include_router(profile.router)    # /api/profile
app.include_router(transactions.router) # /api/transactions
app.include_router(analysis.router)   # /api/analysis
app.include_router(query.router)      # /api/query
app.include_router(goals.router)      # /api/goals
app.include_router(stocks.router)     # /api/stocks
```

## 6.2 Configuration (`config.py`)

Centralized `Settings` class loads environment variables from `.env` using `python-dotenv`. Contains:
- **JWT settings**: `SECRET_KEY`, `ALGORITHM` (HS256), token expiry (24 hours)
- **Database**: SQLite connection URL
- **Gemini API Key**: For LLM chatbot
- **ML Model Paths**: Relative paths to all 7 model artifacts

## 6.3 Database Layer (`database.py`)

Uses SQLAlchemy's `create_engine` with SQLite-specific `check_same_thread=False`. The `get_db()` generator is a FastAPI dependency that yields a session and auto-closes it. `init_db()` imports all models and calls `Base.metadata.create_all()` to create tables.

## 6.4 Authentication (`auth.py`)

| Function | Purpose |
|---|---|
| `hash_password()` | bcrypt hash via passlib |
| `verify_password()` | bcrypt verification |
| `create_access_token()` | JWT creation with `datetime.utcnow()` expiry |
| `get_current_user()` | FastAPI dependency: extracts `sub` (user ID) from JWT, queries DB |

The JWT payload contains `{"sub": "<user_id>", "exp": <timestamp>}`. The token is signed with HS256.

## 6.5 Database Models (ORM)

### User (`models/user.py`)
| Column | Type | Purpose |
|---|---|---|
| id | Integer (PK) | Auto-increment primary key |
| username | String(50) | Unique login identifier |
| hashed_password | String(255) | bcrypt-hashed password |
| currency | String(3) | "INR" or "USD" |
| age | Integer | Used by Risk Predictor neural network |

**Relationships:** One-to-One with `FinancialProfile`, One-to-Many with `Transaction` and `Goal`.

### FinancialProfile (`models/profile.py`)
| Column | Type | Purpose |
|---|---|---|
| monthly_income | Float | Base income for all calculations |
| monthly_expenses | Float | Recurring expenditure |
| total_savings | Float | Liquid savings (emergency fund check) |
| loan_amount | Float | Outstanding loan balance |
| monthly_emi | Float | Equated Monthly Installment |
| credit_score | Integer | 300-900 (drives Risk and Investment engines) |
| credit_card_usage | Float | 0.0-1.0 (percentage as decimal) |

### Transaction (`models/transaction.py`)
| Column | Type | Purpose |
|---|---|---|
| date | Date | Transaction date |
| category | String | Food, Rent, Salary, etc. |
| description | String | Vendor/note |
| type | String | "income" or "expense" |
| amount | Float | Transaction value |

### Goal (`models/goal.py`)
| Column | Type | Purpose |
|---|---|---|
| name | String | Goal description |
| target_amount | Float | Financial target |
| current_amount | Float | Amount saved so far |
| target_date | Date | Deadline |
| status | String | "active", "completed", "cancelled" |

## 6.6 API Routes

### 6.6.1 Authentication (`routes/auth.py`)

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/api/auth/register` | POST | No | Create new user account |
| `/api/auth/login` | POST | No | OAuth2 form login → returns JWT |
| `/api/auth/me` | GET | Yes | Get current user info |

The login endpoint uses `OAuth2PasswordRequestForm` to accept `application/x-www-form-urlencoded` data (standard OAuth2 flow).

### 6.6.2 Profile (`routes/profile.py`)

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/api/profile` | POST | Yes | Create or update financial profile |
| `/api/profile` | GET | Yes | Get current profile + risk prediction |

On profile creation, the `risk_predictor` engine is invoked to include a real-time AI risk score in the response.

### 6.6.3 Transactions (`routes/transactions.py`)

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/api/transactions` | POST | Yes | Add transaction + anomaly scan |
| `/api/transactions` | GET | Yes | List all transactions + anomaly flags |
| `/api/transactions/{id}` | DELETE | Yes | Delete a transaction |

Every transaction is passed through the `anomaly_detector` engine upon creation and retrieval. The `anomaly_analysis` object is attached to each transaction response.

### 6.6.4 Analysis Dashboard (`routes/analysis.py`)

The most important endpoint. `GET /api/analysis/dashboard` orchestrates **all 5 core AI engines** in a single response:

1. **Risk Predictor** → `risk_assessment` (score, label, default probability)
2. **Budget Optimizer** → `budget_optimization` (ratios, recommendations)
3. **Investment Calculator** → `investment_capacity` (disposable, safe investment, risk tolerance)
4. **Spending Forecaster** → `spending_forecast` (30-day prediction array)
5. **Anomaly Detector** → `recent_anomalies` (flagged transactions)

Additionally, it computes `current_month_spending` by summing all current-month expense transactions, and subtracts this from `disposable_income` and `safe_monthly_investment` to make the dashboard reflect live ledger operations.

### 6.6.5 Goals (`routes/goals.py`)

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/api/goals` | POST | Yes | Create a new financial goal |
| `/api/goals` | GET | Yes | List all goals |
| `/api/goals/{id}/plan` | POST | Yes | Generate AI savings plan |

The AI plan route invokes the `goal_planner` engine which calculates contribution rates, timelines, and milestones.

### 6.6.6 AI Query (`routes/query.py`)

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/api/query/` | POST | Yes | Send question to Gemini chatbot |

Internally calls `gemini_chat.chat()` which first classifies the query, then either responds with finance advice or rejects non-finance queries.

### 6.6.7 Stocks (`routes/stocks.py`)

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/api/stocks/analyze/{ticker}` | GET | Yes | Full stock analysis + CrewAI insights |
| `/api/stocks/chat` | POST | Yes | Follow-up question about a stock |

## 6.7 AI Engine Layer

### 6.7.1 Risk Predictor (`engine/risk_predictor.py`)

**Model:** TensorFlow Keras Sequential (loaded from `risk_model.h5`)
**Scaler:** StandardScaler (loaded from `risk_scaler.pkl`)

**Input:** 8 features → `[age, monthly_income, monthly_expenses, total_savings, loan_amount, monthly_emi, credit_score, credit_card_usage]`

**Process:**
1. Features are scaled using the pre-fitted StandardScaler.
2. The scaled features are fed into the neural network.
3. The sigmoid output produces a probability (0.0 to 1.0).
4. This probability is mapped to labels: `≥0.7` → "High Risk", `≥0.4` → "Medium Risk", `<0.4` → "Low Risk".
5. The risk score is `probability × 100` (percentage).

**Output:** `{risk_score, risk_label, details: {default_probability, credit_score_input, debt_to_income}}`

### 6.7.2 Anomaly Detector (`engine/anomaly_detector.py`)

**Models:** Isolation Forest (`isolation_forest.pkl`) + TensorFlow Autoencoder (`autoencoder.h5`)
**Scaler:** StandardScaler (`anomaly_scaler.pkl`)

**Input:** `[amount, balance]` for each transaction.

**Process:**
1. Features are scaled.
2. **Isolation Forest:** Predicts `-1` (anomaly) or `1` (normal).
3. **Autoencoder:** Reconstructs the input. If reconstruction error > 0.5 → anomaly.
4. **Final verdict:** If either model flags it → `is_anomaly = True`.
5. **Severity:** Both flagged = "High", one flagged = "Medium", none = "Low".

**Output:** `{is_anomaly, isolation_forest: {prediction, raw_score}, autoencoder: {prediction, reconstruction_error}, severity}`

### 6.7.3 Spending Forecaster (`engine/spending_forecaster.py`)

**Models:** XGBoost (`spending_xgboost.pkl`) + Prophet (`spending_prophet.json`)

**Two modes:**
1. **`predict_budget(amount, credit_score)`** — Uses XGBoost to predict expected budget utilization. Used as fallback when no transactions exist.
2. **`forecast_spending(days=30)`** — Uses Prophet to generate a 30-day daily spending forecast. Returns array of `{date, predicted_spend, lower_bound, upper_bound}`. If Prophet fails to load, a sinusoidal fallback generator is used.

### 6.7.4 Budget Optimizer (`engine/budget_optimizer.py`)

**Algorithm:** Adapted 50/30/20 Rule

**Ratios computed:**
- **Expense Ratio:** `expenses / income` — Threshold: >70% triggers warning.
- **Savings Rate:** `(income - expenses - emi) / income` — Threshold: <10% triggers warning.
- **Debt Burden:** `(emi + cc_usage × income × 0.2) / income` — Threshold: >40% triggers warning.
- **Credit Card Check:** If `cc_usage > 50%`, credit score warning.

**Output:** `{current_snapshot, ideal_budget: {needs, wants, savings_investment}, recommendations[], budget_health}`

### 6.7.5 Investment Calculator (`engine/investment_calculator.py`)

**Process:**
1. `Disposable = Income - Expenses - EMI`
2. `Emergency Fund Target = Expenses × 6 months`
3. If savings < emergency fund target → monthly contribution = gap / 12
4. `Safe Investment = Disposable - Emergency Contribution`
5. **Risk Tolerance Classification:**
   - Credit Score ≥ 750 AND Debt Ratio < 20% → **Aggressive** (70% equity, 20% debt, 10% gold)
   - Credit Score ≥ 600 AND Debt Ratio < 40% → **Moderate** (50/35/15)
   - Otherwise → **Conservative** (20/50/30)

**Output:** `{disposable_income, emergency_fund, safe_monthly_investment, risk_tolerance, suggested_allocation, recommendations}`

### 6.7.6 Goal Planner (`engine/goal_planner.py`)

**Input:** Goal data (name, target, saved, priority) + Profile data (income, expenses, EMI)

**Process:**
1. Calculate remaining amount: `target - current_saved`
2. Calculate disposable income: `income - expenses - EMI`
3. Apply contribution percentage based on priority: High=50%, Medium=30%, Low=15%
4. Calculate months needed: `remaining / monthly_contribution`
5. Generate milestones at 25%, 50%, 75%, 100% progress points.

**Output:** `{goal_name, feasible, monthly_contribution, months_needed, timeline, milestones[]}`

### 6.7.7 Query Classifier (`engine/query_classifier.py`)

**Purpose:** Gate-keeps the Gemini chatbot, ensuring only finance-related queries are processed.

**Algorithm:**
1. Check query against `NON_FINANCE_INDICATORS` list (weather, recipe, movie, etc.) → Reject.
2. Check against `FINANCE_KEYWORDS` list (67 keywords: money, bank, loan, stock, etc.) → Accept.
3. Short queries (≤3 words) → Accept by default.
4. Everything else → Reject.

### 6.7.8 Gemini Chat (`engine/gemini_chat.py`)

**Process:**
1. Classify query using `QueryClassifier`.
2. If non-finance → return rejection message without calling API.
3. If finance → send to Google Gemini `gemini-2.0-flash` model with a system prompt constraining responses to financial advisory.
4. **Error handling:** If 429 Quota Exceeded → return friendly quota message instead of crashing.

### 6.7.9 Stock Agent (`engine/stock_agent.py`)

**Components:** yFinance (data) + CrewAI (analysis)

**`get_stock_data(ticker)`:**
- Fetches real-time data from Yahoo Finance: price, market cap, P/E ratio, 52-week range, sector, 1-month price history.
- **Fallback:** If yFinance fails (network block), returns simulated data so the UI doesn't crash.

**`analyze_stock(ticker)`:**
- Fetches stock data → Creates a CrewAI `Agent` (role: "Financial Stock Analyst") → Assigns an analysis `Task` → Runs the `Crew` → Returns AI-generated buy/hold/sell recommendation.

**`stock_chat(ticker, question)`:**
- Same pattern but with a conversational "Stock Chat Assistant" agent for follow-up questions.

## 6.8 Dataset Generation (`engine/generate_dataset.py`)

Generates **110,000+ synthetic financial profiles** from a real credit risk dataset:

1. Load `credit_risk_dataset.csv` (source: Kaggle)
2. Sample 110,000 records with replacement
3. Add controlled noise (±5%) to preserve statistical relationships
4. Derive additional features: `monthly_expenses`, `total_savings`, `EMI` (using actual EMI formula), `credit_score`, `credit_card_usage`
5. Compute target variables: `savings_ratio`, `debt_ratio`, `budget_stability`, `risk_level`
6. Save to `data/processed/financial_profiles.csv`

## 6.9 ML Model Training Scripts

### `train_risk_model.py`
- Loads `financial_profiles.csv`
- Features: 8 financial metrics → Target: `risk_level` (binary)
- Train/Test split: 80/20
- StandardScaler → fit on train, transform both
- TensorFlow Sequential: `Dense(64,relu) → Dropout(0.3) → Dense(32,relu) → Dropout(0.2) → Dense(1,sigmoid)`
- Trained for 20 epochs, batch size 32
- Saves: `risk_model.h5` + `risk_scaler.pkl`

### `train_anomaly_model.py`
- Loads `financial_hci_dataset.csv` (transaction data)
- Features: `[Amount, Balance_After_Transaction]`
- **Isolation Forest:** contamination=0.05 → saves `isolation_forest.pkl`
- **Autoencoder:** `Dense(8,relu) → Dense(4,relu) → Dense(8,relu) → Dense(input_dim,linear)` → MSE loss → 20 epochs → saves `autoencoder.h5`
- **Scaler:** saves `anomaly_scaler.pkl`

### `train_spending_model.py`
- **XGBoost:** Features `[Amount, Credit_Score]` → Target `Budget_Utilized` → 100 trees, lr=0.1 → saves `spending_xgboost.pkl`
- **Prophet:** Groups transactions by date → aggregates daily spending → fits Prophet with yearly+weekly seasonality → saves `spending_prophet.json`

---

# 7. Core Implementation — Frontend

## 7.1 App Architecture (`App.jsx`)

The root component wraps everything in `BrowserRouter` and `AuthProvider`. It defines:
- **ProtectedRoute:** Checks `AuthContext` for authenticated user. If not authenticated, redirects to `/login`. Renders `Navbar` + main content for authenticated users.
- **PublicRoute:** If user is already authenticated, redirects to `/dashboard`.

**Routes:**

| Path | Component | Access |
|---|---|---|
| `/login` | Login | Public |
| `/dashboard` | Dashboard | Protected |
| `/add-details` | AddDetails (Ledger) | Protected |
| `/assistant` | AIAssistant | Protected |
| `/stocks` | StockAnalysis | Protected |
| `/goals` | Goals | Protected |

## 7.2 Auth Context (`context/AuthContext.jsx`)

Manages the entire authentication lifecycle:
- **`checkAuth()`:** On mount, reads JWT from `localStorage`, decodes it with `jwt-decode`, checks expiration, and fetches fresh user data via `GET /api/auth/me`.
- **`login()`:** Sends credentials as `URLSearchParams` (OAuth2 form-encoded) to `POST /api/auth/login`. Stores JWT in `localStorage`.
- **`register()`:** Posts JSON to `POST /api/auth/register`, then auto-logs in.
- **`logout()`:** Clears `localStorage`, sets user to null, navigates to `/login`.

## 7.3 API Service (`services/api.js`)

An Axios instance configured with:
- **Base URL:** `http://localhost:8000/api`
- **Request Interceptor:** Attaches `Authorization: Bearer <token>` header to every request.
- **Response Interceptor:** On 401 responses, auto-clears token and redirects to login page.

## 7.4 Pages

### Login (`pages/Login.jsx`)
Dual-mode form (Sign In / Sign Up). Sign Up includes an `age` field. Uses glassmorphic card styling with the BrainCircuit icon branding.

### Dashboard (`pages/Dashboard.jsx`)
The central intelligence hub. Two states:
1. **No Profile:** Renders an "Initialize AI Financial Profile" form with fields for income, expenses, savings, and credit score. On submit → `POST /api/profile` → re-fetches dashboard.
2. **Profile Exists:** Renders the full Executive Overview:
   - 3 Metric Cards (Disposable Income, Safe Investment, Risk Tolerance)
   - AI Risk Gauge (semi-circular animated gauge)
   - Prophet Spending Forecast (Recharts line chart)
   - Budget Optimization recommendations
   - Isolation Forest Anomaly Alerts (dynamic list from backend)

### Ledger (`pages/AddDetails.jsx`)
Split layout:
- **Left Panel:** Transaction entry form (Income/Expense toggle, Date, Amount, Category, Description)
- **Right Panel:** "History Archive" showing all transactions with anomaly indicators (orange left-border for flagged items)

### AI Assistant (`pages/AIAssistant.jsx`)
Chat interface with:
- AI messages styled with violet gradient avatar
- User messages styled with gray background
- Non-finance query rejections shown with red styling + classification reason
- Loading state: "Computing response..."

### Stock Analysis (`pages/StockAnalysis.jsx`)
Split into two panels after search:
- **Left (60%):** Stock data card (ticker, name, sector, price, market cap), Recharts price history chart, P/E ratio, 52-week range, and CrewAI fundamental analysis text.
- **Right (40%):** Live chat with the CrewAI analyst agent for follow-up questions.

### Goals (`pages/Goals.jsx`)
- **Left Panel:** Goal creation form (Name, Target Amount, Current Saved, Target Date)
- **Right Panel:** Goal cards with progress bars, completion percentage, and "Engage AI Timeline Computation" button that generates a detailed AI plan with milestones.

---

# 8. Deep Dive into Important Code

## 8.1 Risk Predictor — Neural Network Inference

```python
def predict(self, profile: dict) -> dict:
    # 1. Extract exactly 8 features in the trained order
    features = np.array([[
        profile["age"], profile["monthly_income"],
        profile["monthly_expenses"], profile["total_savings"],
        profile["loan_amount"], profile["monthly_emi"],
        profile["credit_score"], profile["credit_card_usage"]
    ]])
    # 2. Scale using the SAME scaler used during training
    scaled = self.scaler.transform(features)
    # 3. Predict — sigmoid output gives probability of default
    prob = float(self.model.predict(scaled, verbose=0)[0][0])
    # 4. Map to human-readable risk label
    if prob >= 0.7: label = "High Risk"
    elif prob >= 0.4: label = "Medium Risk"
    else: label = "Low Risk"
```

**Key insight:** The scaler MUST be the same one fitted during training. Using a different scaler would produce completely wrong predictions because the neural network learned patterns on standardized data.

## 8.2 Anomaly Detection — Dual Model Consensus

```python
# Isolation Forest: -1 = anomaly, 1 = normal
iso_pred = int(self.iso_forest.predict(scaled)[0])
iso_anomaly = iso_pred == -1

# Autoencoder: high reconstruction error = anomaly
reconstructed = self.autoencoder.predict(scaled, verbose=0)
reconstruction_error = float(np.mean(np.abs(scaled - reconstructed)))
ae_anomaly = reconstruction_error > 0.5

# Final: OR logic — either model can flag
is_anomaly = iso_anomaly or ae_anomaly
```

**Why two models?** Isolation Forest uses statistical isolation (tree-based), while the Autoencoder uses representation learning (neural network). Together they catch a broader range of anomalies with different mathematical foundations.

## 8.3 Dashboard Analytics Pipeline

The `/analysis/dashboard` route orchestrates 5 engines in sequence. The key innovation is the **live ledger deduction**:

```python
current_month_spending = 0
for t in transactions:
    if t.type == "expense" and t.date.month == now.month and t.date.year == now.year:
        current_month_spending += t.amount
    # Simultaneously scan for anomalies
    analysis = anomaly_detector.detect(amount=t.amount, balance=t.amount)
    if analysis["is_anomaly"]:
        recent_anomalies.append({...})

# Deduct real spending from AI predictions
investments["disposable_income"] = max(0, investments["disposable_income"] - current_month_spending)
investments["safe_monthly_investment"] = max(0, investments["safe_monthly_investment"] - current_month_spending)
```

This ensures the Dashboard instantly reflects new ledger entries without waiting for model retraining.

## 8.4 JWT Authentication Flow

```python
# Creation: uses UTC to avoid timezone-aware datetime bugs
expire = datetime.utcnow() + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
to_encode.update({"exp": expire})
encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm="HS256")

# Validation: extracts user_id from "sub" claim, casts to int
payload = jwt.decode(token, settings.SECRET_KEY, algorithms=["HS256"])
user_id_str = payload.get("sub")
user = db.query(User).filter(User.id == int(user_id_str)).first()
```

**Critical fix applied:** Using `datetime.utcnow()` instead of `datetime.now()` prevents timezone-aware datetime objects from causing JWT validation failures.

---

# 9. Data Flow

## 9.1 User Registration & Login Flow

```
User (Browser) → POST /api/auth/register {username, password, age}
    → auth.py: hash_password(password) → bcrypt hash
    → models/user.py: INSERT into users table
    → Response: {id, username}

User (Browser) → POST /api/auth/login (form-encoded: username, password)
    → auth.py: verify_password(password, hashed)
    → auth.py: create_access_token({sub: user_id})
    → Response: {access_token, token_type: "bearer"}
    → Frontend stores token in localStorage
```

## 9.2 Dashboard Data Flow

```
React Dashboard mount → GET /api/analysis/dashboard
    → auth.py: get_current_user (JWT extraction)
    → Query FinancialProfile from DB
    → Run: risk_predictor.predict(profile)        → TensorFlow inference
    → Run: budget_optimizer.optimize(profile)      → 50/30/20 analysis
    → Run: investment_calculator.calculate(profile) → Capacity analysis
    → Query: All user transactions from DB
    → For each transaction: anomaly_detector.detect(amount, balance)
    → Run: spending_forecaster.forecast_spending(30) → Prophet forecast
    → Deduct current_month spending from investment capacity
    → Response: {risk_assessment, budget_optimization, investment_capacity,
                 spending_forecast, transactions_count, recent_anomalies}
    → React renders all panels with the received data
```

## 9.3 Transaction + Anomaly Flow

```
User submits expense → POST /api/transactions {date, amount, category, type}
    → INSERT into transactions table
    → anomaly_detector.detect(amount, amount)
        → Isolation Forest prediction
        → Autoencoder reconstruction error
    → Response: {transaction_data, anomaly_analysis}
    → Frontend displays in History Archive with anomaly indicator
```

## 9.4 AI Chatbot Flow

```
User types question → POST /api/query/ {query: "what is SIP?"}
    → query_classifier.is_finance_related("what is SIP?")
        → Scans FINANCE_KEYWORDS → matches "sip" → is_finance: True
    → gemini_chat: Sends to Google Gemini API with finance system prompt
    → Response: {response: "A SIP is...", is_finance: true}
    → Frontend displays in chat bubble with violet styling
```

---

# 10. Features

| # | Feature | Engine | Frontend Page |
|---|---|---|---|
| 1 | User Registration & Login | JWT + bcrypt | Login |
| 2 | Financial Profile Setup | SQLAlchemy CRUD | Dashboard (init form) |
| 3 | AI Risk Assessment | TensorFlow Neural Network | Dashboard (gauge) |
| 4 | Spending Forecast (30-day) | Prophet Time-Series | Dashboard (line chart) |
| 5 | Budget Optimization | 50/30/20 Rule Engine | Dashboard (recommendations) |
| 6 | Investment Capacity Analysis | Investment Calculator | Dashboard (metric cards) |
| 7 | Transaction CRUD | SQLAlchemy + anomaly scan | Ledger |
| 8 | Real-time Anomaly Detection | Isolation Forest + Autoencoder | Ledger + Dashboard |
| 9 | AI Financial Chatbot | Google Gemini (LLM) | AI Assistant |
| 10 | Query Classification | Keyword-based classifier | AI Assistant (rejection UI) |
| 11 | Real-time Stock Analysis | yFinance + CrewAI | Stock Analysis |
| 12 | Stock Chat Agent | CrewAI multi-agent | Stock Analysis (right panel) |
| 13 | Financial Goal Tracking | CRUD + progress bars | Goals |
| 14 | AI Goal Planner | Goal Planner Engine | Goals (AI plan modal) |
| 15 | Dark Mode Glassmorphic UI | CSS custom properties | All pages |

---

# 11. Challenges Faced

| # | Challenge | Root Cause | Solution |
|---|---|---|---|
| 1 | Infinite login redirect loop | `datetime.now()` created timezone-aware JWT tokens that failed validation | Switched to `datetime.utcnow()` |
| 2 | 422 Unprocessable Entity on login | Frontend sent JSON, backend expected OAuth2 form-encoded data | Changed frontend to use `URLSearchParams` with `x-www-form-urlencoded` content type |
| 3 | Transactions not appearing after adding | HTTP 307 Redirect dropped POST payload when trailing slash mismatched | Removed trailing slashes from all FastAPI route decorators |
| 4 | 429 Quota Exceeded (Gemini) | Free-tier Gemini API limits to 15 requests/minute | Added resilient fallback: returns user-friendly quota message instead of crashing |
| 5 | 400 Bad Request (Stock Analysis) | yFinance occasionally blocks requests or returns empty data | Implemented simulated fallback data so the UI always renders |
| 6 | bcrypt `__about__` attribute error | passlib incompatibility with bcrypt >= 4.x on Windows | Pinned `bcrypt==3.2.2` in requirements |
| 7 | Dashboard not reflecting ledger entries | Prophet predictions were static; no live data deduction | Added real-time SQLAlchemy query to subtract current-month spending from AI baselines |
| 8 | New users stuck on empty dashboard | No profile initialization UI existed | Built glassmorphic "Initialize AI Profile" form directly into Dashboard |
| 9 | Anomaly panel always showing static text | Dashboard was hardcoded; not wired to backend anomaly data | Connected `recent_anomalies` array from backend to dynamic React rendering |

---

# 12. Optimization & Improvements

## 12.1 Current Optimizations

- **Singleton pattern** for all AI engines — models load once at startup, not per-request.
- **StandardScaler persistence** — scaler fitted during training is saved and reused during inference.
- **Axios interceptors** — automatic JWT attachment and 401 auto-logout.
- **React lazy loading** — protected routes only render after auth check.

## 12.2 Future Enhancements

| Enhancement | Description |
|---|---|
| PostgreSQL migration | Replace SQLite for production-grade concurrency |
| Redis caching | Cache ML predictions for 5 minutes to reduce compute |
| Model retraining pipeline | Retrain models monthly as new user data accumulates |
| SHAP explainability | Show which features most influence risk scores |
| WebSocket notifications | Real-time anomaly alerts instead of polling |
| Docker containerization | Package frontend + backend + DB into Docker Compose |
| CI/CD pipeline | GitHub Actions for automated testing and deployment |
| Mobile responsive | Full responsive design for mobile devices |

---

# 13. Testing

## 13.1 Backend API Testing

The FastAPI backend provides auto-generated interactive docs at `http://localhost:8000/docs` (Swagger UI) for manual API testing.

## 13.2 Sample Test Cases

| Test Case | Input | Expected Output |
|---|---|---|
| Register new user | `{username: "newuser", password: "pass123", age: 25}` | 200: User created |
| Register duplicate username | Same username again | 400: "Username already taken" |
| Login with wrong password | `{username: "testuser", password: "wrong"}` | 401: "Invalid username or password" |
| Create profile | Valid profile JSON | 200: Profile + risk prediction |
| Add normal expense | `{amount: 500, type: "expense"}` | 200: `is_anomaly: false` |
| Add anomalous expense | `{amount: 145000, type: "expense"}` | 200: `is_anomaly: true, severity: "High"` |
| Dashboard with no profile | GET without creating profile | 400: "Complete your financial profile first" |
| Non-finance chatbot query | `{query: "tell me a joke"}` | `is_finance: false` with rejection reason |
| Finance chatbot query | `{query: "what is mutual fund SIP?"}` | `is_finance: true` with Gemini response |

## 13.3 End-to-End Testing

Full system E2E testing was performed using Chrome automation:
1. Login flow verified
2. Dashboard rendering with all AI panels
3. Ledger CRUD operations
4. Goal creation and AI plan generation
5. Stock analysis with CrewAI

---

# 14. Deployment

## 14.1 Local Development (Current)

```bash
# Terminal 1: Backend
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Frontend
cd frontend
npm run dev
```

## 14.2 Production Build (Frontend)

```bash
cd frontend
npm run build
# Output: dist/ folder (static files)
```

## 14.3 Docker Deployment (Recommended for Production)

```dockerfile
# Backend Dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```dockerfile
# Frontend Dockerfile
FROM node:18-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
```

## 14.4 Cloud Deployment Options

| Platform | Backend | Frontend |
|---|---|---|
| **AWS** | EC2 / ECS / Lambda | S3 + CloudFront |
| **Render** | Web Service (Docker) | Static Site |
| **Railway** | Docker container | Docker container |
| **Vercel** | N/A | Static deployment |

---

# 15. Conclusion

## 15.1 What the Project Achieves

Finance AI successfully demonstrates the integration of **6 distinct ML/DL models** (TensorFlow Neural Network, Isolation Forest, Autoencoder, XGBoost, Prophet, and CrewAI agents) with a **modern full-stack web architecture** (FastAPI + React + SQLite) to create an intelligent financial advisory system.

The system provides:
- **Predictive intelligence** through neural network risk scoring
- **Anomaly prevention** through dual-model transaction scanning
- **Forecasting capability** through time-series analysis
- **Conversational AI** through LLM integration with domain filtering
- **Real-time market intelligence** through autonomous AI agents

## 15.2 Learning Outcomes

1. Building and deploying TensorFlow models for binary classification
2. Implementing unsupervised anomaly detection with Isolation Forest and Autoencoders
3. Time-series forecasting with Facebook Prophet
4. Full-stack development with FastAPI (Python) + React.js
5. JWT-based authentication and authorization
6. LLM integration (Google Gemini) with domain-specific guardrails
7. Multi-agent AI orchestration with CrewAI
8. RESTful API design with Pydantic validation
9. ORM-based database management with SQLAlchemy
10. Modern UI/UX with glassmorphism and micro-interactions

## 15.3 Technologies Summary

```
Backend:  FastAPI, SQLAlchemy, SQLite, TensorFlow, scikit-learn, XGBoost,
          Prophet, Google Gemini, CrewAI, yFinance, JWT, bcrypt
Frontend: React 19, Vite 8, Axios, Recharts, Lucide Icons, React Router
DevOps:   Uvicorn, Docker (planned), Git
```

---

*This documentation covers every file, module, algorithm, and design decision in the Finance AI project. For questions or contributions, refer to the project repository.*
