import streamlit as st
import pandas as pd
import numpy as np
import warnings
import json
import plotly.graph_objects as go
from prophet import Prophet
from dowhy import CausalModel
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv
warnings.filterwarnings('ignore')
load_dotenv()
st.set_page_config(
    page_title="AI Digital Twin",
    page_icon="🪞",
    layout="wide"
)

# ─────────────────────────────────────────
# Load & cache everything so it runs once
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('Sample - Superstore.csv', encoding='latin-1')
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Ship Date']  = pd.to_datetime(df['Ship Date'])
    return df

@st.cache_resource
def build_prophet(df):
    df_monthly = df.groupby(
        pd.Grouper(key='Order Date', freq='ME')
    )['Sales'].sum().reset_index()
    df_monthly.columns = ['ds', 'y']
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        interval_width=0.95
    )
    m.fit(df_monthly)
    future   = m.make_future_dataframe(periods=12, freq='ME')
    forecast = m.predict(future)
    return df_monthly, forecast

@st.cache_resource
def build_causal(df):
    df_causal = df[['Sales','Profit','Discount','Quantity']].copy()
    df_causal['Region_encoded']   = df['Region'].astype('category').cat.codes
    df_causal['Category_encoded'] = df['Category'].astype('category').cat.codes
    df_causal['Segment_encoded']  = df['Segment'].astype('category').cat.codes
    model = CausalModel(
        data=df_causal,
        treatment='Discount',
        outcome='Profit',
        common_causes=['Region_encoded','Category_encoded',
                       'Segment_encoded','Quantity'],
        graph="""
            digraph {
                Discount -> Profit;
                Discount -> Sales;
                Sales -> Profit;
                Quantity -> Profit;
                Region_encoded -> Discount;
                Region_encoded -> Profit;
                Category_encoded -> Discount;
                Category_encoded -> Profit;
                Segment_encoded -> Discount;
                Segment_encoded -> Profit;
            }
        """
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.linear_regression",
        control_value=0,
        treatment_value=1,
        confidence_intervals=True,
        test_significance=True
    )
    return estimate.value

def run_monte_carlo(base_sales, base_profit_margin,
                    discount_change, causal_effect, n=10000):
    np.random.seed(42)
    sales_growth    = np.random.normal(0.05, 0.08, n)
    discount_impact = np.random.normal(
        causal_effect * discount_change,
        abs(causal_effect * discount_change) * 0.2, n
    )
    simulated_profit = (base_sales * (1 + sales_growth)
                        * base_profit_margin) + discount_impact
    return {
        'worst_case':       round(float(np.percentile(simulated_profit, 10)), 2),
        'most_likely':      round(float(np.percentile(simulated_profit, 50)), 2),
        'best_case':        round(float(np.percentile(simulated_profit, 90)), 2),
        'all_simulations':  simulated_profit
    }

def is_relevant_question(question, llm):
    relevance_prompt = PromptTemplate(
        input_variables=["question"],
        template="""
You are a filter for a business simulation tool that only handles discount-related what-if questions.

Determine if the following question is asking about changing, increasing, decreasing, or removing discounts in a business context.

Question: {question}

Reply with ONLY one word: YES or NO.
YES = the question is about discounts or discount changes.
NO  = the question is unrelated (greetings, random text, other topics).
"""
    )
    chain    = relevance_prompt | llm
    response = chain.invoke({"question": question})
    return response.content.strip().upper().startswith("YES")

def parse_question(question, llm):
    parser_prompt = PromptTemplate(
        input_variables=["question"],
        template="""
Extract the discount change from the user question and return ONLY a JSON object.
Rules:
- increase discount by X%  → discount_change = +X/100
- decrease/reduce discount by X% → discount_change = -X/100
- stop giving discounts → discount_change = -1.0
Question: {question}
Return ONLY this JSON, nothing else:
{{"discount_change": <number>, "description": "<short description>"}}
"""
    )
    chain    = parser_prompt | llm
    response = chain.invoke({"question": question})
    content  = response.content.strip().replace("```json","").replace("```","").strip()
    return json.loads(content)

def get_summary(question, result, baseline, discount_change, llm):
    summary_prompt = PromptTemplate(
        input_variables=["question","worst","likely","best","baseline","change"],
        template="""
You are a friendly business advisor writing a summary for a client who may not have a technical background.
Write exactly 3 sentences in a professional but warm tone.
Explain what the scenario means for their business in simple terms using dollar amounts.
Focus on what they should take away and what action they can consider.
Avoid technical jargon like simulation, Monte Carlo, P10, causal effect or percentile.

Scenario: {question}
Discount change: {change}%
Current monthly profit: ${baseline}
If things go poorly: ${worst}
Most likely monthly profit: ${likely}
If things go well: ${best}

Write exactly 3 sentences. No bullet points. No headers. No technical terms.
"""
    )
    chain = summary_prompt | llm
    resp  = chain.invoke({
        "question": question,
        "worst":    f"{result['worst_case']:,.2f}",
        "likely":   f"{result['most_likely']:,.2f}",
        "best":     f"{result['best_case']:,.2f}",
        "baseline": f"{baseline:,.2f}",
        "change":   f"{discount_change * 100:.0f}"
    })
    return resp.content.strip()

# ─────────────────────────────────────────
# App starts here
# ─────────────────────────────────────────
st.title("🪞 AI Digital Twin — Business Simulator")
st.markdown("Ask any **what-if** question about your business and get instant AI-powered insights.")

# ── Session History init ──────────────────
if 'history' not in st.session_state:
    st.session_state.history = []

# Load everything with spinners
with st.spinner("Loading data..."):
    df = load_data()

with st.spinner("Training forecast model..."):
    df_monthly, forecast = build_prophet(df)

with st.spinner("Building causal model..."):
    causal_effect = build_causal(df)

# Baseline numbers
base_monthly_sales  = df['Sales'].sum() / 48
base_profit_margin  = df['Profit'].sum() / df['Sales'].sum()
baseline_profit     = round(base_monthly_sales * base_profit_margin, 2)
baseline_annual     = round(baseline_profit * 12, 2)

# LLM
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# ── Sidebar ──────────────────────────────
with st.sidebar:
    st.header("Business Overview")
    st.metric("Total Sales",         f"${df['Sales'].sum():,.0f}")
    st.metric("Total Profit",        f"${df['Profit'].sum():,.0f}")
    st.metric("Profit Margin",       f"{base_profit_margin*100:.1f}%")
    st.metric("Avg Monthly Sales",   f"${base_monthly_sales:,.0f}")
    st.metric("Avg Monthly Profit",  f"${baseline_profit:,.0f}")
    st.metric("Avg Annual Profit",   f"${baseline_annual:,.0f}")
    st.divider()
    st.caption("Causal effect of discount on profit")
    st.metric("Per 10% discount",    f"-${abs(causal_effect*0.1):,.2f}")

# ── Forecast Chart ────────────────────────
st.subheader("📈 12-Month Sales Forecast")
historical = forecast[forecast['ds'] <= df_monthly['ds'].max()]
future_fc  = forecast[forecast['ds'] >  df_monthly['ds'].max()]

split_date = df_monthly['ds'].max().strftime('%Y-%m-%d')

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df_monthly['ds'], y=df_monthly['y'],
    name='Actual Sales', line=dict(color='#1D9E75', width=2),
    mode='lines+markers', marker=dict(size=4)
))
fig.add_trace(go.Scatter(
    x=future_fc['ds'], y=future_fc['yhat'],
    name='Forecast', line=dict(color='#7F77DD', width=2, dash='dash'),
    mode='lines+markers', marker=dict(size=4)
))
fig.add_trace(go.Scatter(
    x=future_fc['ds'], y=future_fc['yhat_upper'],
    name='Best Case', line=dict(width=0), showlegend=True
))
fig.add_trace(go.Scatter(
    x=future_fc['ds'], y=future_fc['yhat_lower'],
    name='Worst Case', fill='tonexty',
    fillcolor='rgba(127,119,221,0.15)', line=dict(width=0)
))
fig.update_layout(
    hovermode='x unified',
    plot_bgcolor='rgba(0,0,0,0)',
    paper_bgcolor='rgba(0,0,0,0)',
    legend=dict(orientation='h', yanchor='bottom', y=1.02),
    yaxis=dict(gridcolor='rgba(128,128,128,0.2)'),
    xaxis=dict(gridcolor='rgba(128,128,128,0.2)'),
    shapes=[dict(
        type='line',
        x0=split_date, x1=split_date,
        y0=0, y1=1,
        xref='x', yref='paper',
        line=dict(color='gray', width=1, dash='dot')
    )],
    annotations=[dict(
        x=split_date, y=1,
        xref='x', yref='paper',
        text='Forecast starts',
        showarrow=False,
        xanchor='left',
        font=dict(size=11, color='gray')
    )]
)
st.plotly_chart(fig, use_container_width=True)

# ── What-if Simulator ─────────────────────
st.divider()
st.subheader("🎯 What-if Simulator")

question = st.text_input(
    "Ask a what-if question:",
    placeholder="e.g. What if we increase discount by 20%?"
)

if st.button("Run Simulation", type="primary"):
    if not question:
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Checking your question..."):
            relevant = is_relevant_question(question, llm)

        if not relevant:
            st.warning("⚠️ This simulator only answers what-if questions about discounts. Try something like: 'What if we increase discount by 15%?'")
        else:
            with st.spinner("Parsing question..."):
                parsed = parse_question(question, llm)
                discount_change = parsed['discount_change']

            with st.spinner(f"Running 10,000 simulations for: {parsed['description']}..."):
                result = run_monte_carlo(
                    base_monthly_sales, base_profit_margin,
                    discount_change, causal_effect
                )

            with st.spinner("Generating AI summary..."):
                summary = get_summary(
                    question, result, baseline_profit, discount_change, llm
                )

            # Results
            st.success("Simulation complete!")

            # ── Monthly metrics ───────────────────
            st.markdown("#### 📅 Monthly Profit Outcomes")
            col1, col2, col3 = st.columns(3)
            col1.metric(
                "Worst Case (P10)",
                f"${result['worst_case']:,.2f}",
                f"{result['worst_case']-baseline_profit:+,.2f} ({((result['worst_case']-baseline_profit)/baseline_profit)*100:+.1f}%) vs baseline"
            )
            col2.metric(
                "Most Likely (P50)",
                f"${result['most_likely']:,.2f}",
                f"{result['most_likely']-baseline_profit:+,.2f} ({((result['most_likely']-baseline_profit)/baseline_profit)*100:+.1f}%) vs baseline"
            )
            col3.metric(
                "Best Case (P90)",
                f"${result['best_case']:,.2f}",
                f"{result['best_case']-baseline_profit:+,.2f} ({((result['best_case']-baseline_profit)/baseline_profit)*100:+.1f}%) vs baseline"
            )

            # ── Annualised Impact ─────────────────
            annual_worst   = round(result['worst_case']  * 12, 2)
            annual_likely  = round(result['most_likely'] * 12, 2)
            annual_best    = round(result['best_case']   * 12, 2)
            annual_impact  = round((result['most_likely'] - baseline_profit) * 12, 2)

            st.markdown("#### 📆 Annualised Profit Outcomes")
            col4, col5, col6 = st.columns(3)
            col4.metric(
                "Worst Case — Annual",
                f"${annual_worst:,.2f}",
                f"{annual_worst - baseline_annual:+,.2f} vs annual baseline"
            )
            col5.metric(
                "Most Likely — Annual",
                f"${annual_likely:,.2f}",
                f"{annual_likely - baseline_annual:+,.2f} vs annual baseline"
            )
            col6.metric(
                "Best Case — Annual",
                f"${annual_best:,.2f}",
                f"{annual_best - baseline_annual:+,.2f} vs annual baseline"
            )

            # ── Annualised impact banner ──────────
            if annual_impact >= 0:
                st.success(
                    f"🟢 This discount change is projected to **gain "
                    f"${annual_impact:,.2f} per year** compared to current state."
                )
            else:
                st.error(
                    f"🔴 This discount change is projected to **cost "
                    f"${abs(annual_impact):,.2f} per year** compared to current state."
                )

            # ── Save to session history ───────────
            st.session_state.history.append({
                'Question':            question,
                'Discount Change':     f"{discount_change*100:+.0f}%",
                'Monthly Worst (P10)': f"${result['worst_case']:,.2f}",
                'Monthly Likely (P50)':f"${result['most_likely']:,.2f}",
                'Monthly Best (P90)':  f"${result['best_case']:,.2f}",
                'Annual Likely':       f"${annual_likely:,.2f}",
                'Annual Impact':       f"${annual_impact:+,.2f}"
            })

            # ── Histogram with baseline line ──────
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(
                x=result['all_simulations'],
                nbinsx=80,
                marker_color='#7F77DD',
                opacity=0.75,
                name='Simulated outcomes'
            ))
            fig2.add_vline(x=result['worst_case'],  line_dash='dash',
                           line_color='#E24B4A', annotation_text='Worst')
            fig2.add_vline(x=result['most_likely'], line_dash='dash',
                           line_color='#1D9E75', annotation_text='Most Likely')
            fig2.add_vline(x=result['best_case'],   line_dash='dash',
                           line_color='#378ADD', annotation_text='Best')
            fig2.add_vline(
                x=baseline_profit,
                line_dash='dot',
                line_color='yellow',
                line_width=2,
                annotation_text='Current Baseline',
                annotation_font_color='yellow'
            )
            fig2.update_layout(
                title='Distribution of 10,000 Simulated Outcomes',
                xaxis_title='Monthly Profit ($)',
                yaxis_title='Frequency',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(gridcolor='rgba(128,128,128,0.2)'),
                xaxis=dict(gridcolor='rgba(128,128,128,0.2)')
            )
            st.plotly_chart(fig2, use_container_width=True)

            # ── AI Summary ────────────────────────
            st.subheader("💬 AI Business Summary")
            st.info(summary)

            # ── Download CSV ──────────────────────
            download_df = pd.DataFrame({
                'Scenario':             [question],
                'Discount Change':      [f"{discount_change*100:.0f}%"],
                'Monthly Worst (P10)':  [result['worst_case']],
                'Monthly Likely (P50)': [result['most_likely']],
                'Monthly Best (P90)':   [result['best_case']],
                'Annual Worst':         [annual_worst],
                'Annual Likely':        [annual_likely],
                'Annual Best':          [annual_best],
                'Annual Impact ($)':    [annual_impact],
                'vs Baseline (%)':      [round(((result['most_likely']-baseline_profit)/baseline_profit)*100, 2)]
            })
            st.download_button(
                label="⬇️ Download Results as CSV",
                data=download_df.to_csv(index=False),
                file_name="simulation_result.csv",
                mime="text/csv"
            )

# ── Session History Table ─────────────────
if st.session_state.history:
    st.divider()
    st.subheader("📋 Simulation History")
    st.caption("All scenarios tested this session — compare them side by side.")
    st.dataframe(
        pd.DataFrame(st.session_state.history),
        use_container_width=True,
        hide_index=True
    )
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()