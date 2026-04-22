# 🪞 AI Digital Twin — Business Scenario Simulator

An end-to-end AI-powered business simulator that lets anyone ask plain English what-if questions about a business and instantly get forecast, simulation results, and an AI-written summary — backed by causal AI, not just correlation.

---

## 🚀 What It Does

Upload any business CSV → the app learns from historical data → ask any what-if question in plain English → get instant simulation results across 10,000 scenarios with an AI-generated business summary.

**Example questions you can ask:**
- "What if we increase discount by 20%?"
- "What if we reduce discounts by 10%?"
- "What if we stop giving discounts completely?"

---

## 🧠 How It Works

The project is built in 4 layers:

**Layer 1 — Time Series Forecasting (Prophet)**
Trained on 4 years of historical sales data to forecast the next 12 months, with confidence intervals for best and worst case trajectories.

**Layer 2 — Causal AI (DoWhy)**
Builds a causal graph of the business and formally proves cause-effect relationships — not just correlations. Key finding: every 10% increase in discount causally reduces profit by $24.65 per transaction. Validated using refutation testing.

**Layer 3 — Monte Carlo Simulation (NumPy)**
Runs 10,000 simulations of each what-if scenario with realistic uncertainty built in. Returns P10 (worst case), P50 (most likely), and P90 (best case) profit outcomes.

**Layer 4 — Natural Language Interface (LangChain + Groq)**
Parses plain English questions into simulation parameters using LLaMA 3.3 70B via Groq. After simulation, the LLM writes a friendly 3-sentence business summary explaining the results in simple terms.

---

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| Forecasting | Prophet |
| Causal AI | DoWhy |
| Simulation | NumPy Monte Carlo |
| NL Interface | LangChain + Groq LLaMA |
| Visualization | Plotly |
| Dashboard | Streamlit |

---

## 📦 Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/ai-digital-twin.git
cd ai-digital-twin

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies in order
pip install numpy==1.26.4
pip install scipy==1.11.4
pip install statsmodels==0.14.1
pip install pandas==2.1.4
pip install prophet
pip install dowhy
pip install streamlit
pip install plotly
pip install langchain
pip install langchain-groq
pip install python-dotenv
```

---

## ⚙️ Setup

1. Get a free API key from [console.groq.com](https://console.groq.com)
2. Create a `.env` file in the root folder:
```
GROQ_API_KEY=your-api-key-here
```
3. Place your dataset in the root folder:
```
Sample - Superstore.csv
```

---

## ▶️ Run the App

```bash
streamlit run app.py
```

---

## 📊 Dataset

Uses the [Superstore Sales dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final) — 9,994 rows of retail transactions across 4 years with sales, profit, discount, region, category, and segment data.

---

## 💡 Key Business Insight

> Reducing discounts by 10% consistently outperforms increasing discounts across all 10,000 simulated scenarios — in worst case, most likely, and best case outcomes.

| Scenario | Worst Case | Most Likely | Best Case |
|---|---|---|---|
| Discount +10% | $5,624 | $6,239 | $6,852 |
| Discount +20% | $5,599 | $6,216 | $6,828 |
| Discount −10% | $5,673 | $6,288 | $6,902 |
| Discount +45% | $5,537 | $6,156 | $6,769 |

---
