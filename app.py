"""
Talking Rabbitt — AI-Powered Business Intelligence Dashboard
CRAZY BUILD 2026 · Problem Statement 1

Upload a spreadsheet (or use the pre-loaded sample) and TALK to your data.
The chatbot doesn't guess numbers — Gemini writes a pandas query, we run it on
the real dataframe, and Gemini explains the real result. That's genuine
agentic tool-use, and it's why the answers are correct.

Run:  streamlit run app.py
"""
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-2.5-flash"
SAMPLE_PATH = "sample_sales.csv"
MAX_SCHEMA_COLS = 40

# ─────────────────────────────────────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Talking Rabbitt", page_icon="🐰", layout="wide")


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_sample() -> pd.DataFrame:
    try:
        return pd.read_csv(SAMPLE_PATH, parse_dates=["date"])
    except FileNotFoundError:
        # Fall back to a small synthetic dataset so the app still boots
        # if sample_sales.csv wasn't shipped alongside app.py.
        import numpy as np

        rng = np.random.default_rng(42)
        dates = pd.date_range("2025-01-01", periods=180, freq="D")
        regions = rng.choice(
            ["North", "South", "East", "West"], size=len(dates)
        )
        sales = rng.integers(500, 5000, size=len(dates))
        return pd.DataFrame({"date": dates, "region": regions, "sales": sales})


def load_uploaded(uploaded) -> pd.DataFrame:
    if uploaded.name.endswith(".xlsx"):
        return pd.read_excel(uploaded)
    try:
        return pd.read_csv(uploaded, low_memory=False)
    except UnicodeDecodeError:
        uploaded.seek(0)
        return pd.read_csv(uploaded, encoding="latin-1", low_memory=False)


def _looks_datelike(series: pd.Series) -> bool:
    """Heuristic guard so plain numeric IDs/codes aren't mistaken for dates.

    pandas will happily parse strings like "1001" into a real date
    ("1001-01-01"), so without this check any numeric-looking categorical
    column (order IDs, zip codes, employee numbers, ...) gets misclassified
    as a date column, which then corrupts the dashboard charts and the
    hints given to Gemini.
    """
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False
    has_separator = sample.str.contains(r"[^0-9]").mean() > 0.5
    return has_separator


def infer_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Return numeric, categorical, and date column names for any dataset."""
    num_cols = df.select_dtypes("number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    date_cols = [
        c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    for col in cat_cols:
        if col in date_cols:
            continue
        if not _looks_datelike(df[col]):
            continue
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() > 0.8:
            date_cols.append(col)
    cat_cols = [c for c in cat_cols if c not in date_cols]
    return num_cols, cat_cols, date_cols


def top_n_group(df: pd.DataFrame, cat_col: str, num_col: str, n: int = 15) -> pd.DataFrame:
    """Group and keep top N categories so charts stay readable on wide datasets."""
    grouped = df.groupby(cat_col)[num_col].mean().reset_index()
    if len(grouped) > n:
        grouped = grouped.nlargest(n, num_col)
    return grouped


def data_source_key(uploaded) -> str:
    if uploaded is None:
        return "sample"
    return f"{uploaded.name}:{uploaded.size}"


def reset_conversation_if_needed(source_key: str) -> None:
    if st.session_state.get("data_source") != source_key:
        st.session_state.data_source = source_key
        st.session_state.messages = []
        st.session_state.display = []


def sample_questions(df: pd.DataFrame) -> list[str]:
    num_cols, cat_cols, _ = infer_columns(df)
    if "sales" in df.columns and "region" in df.columns:
        return [
            "What are total sales by region?",
            "Which region performed worst and why?",
            "What should we do about it?",
        ]
    if cat_cols and num_cols:
        cat, num = cat_cols[0], num_cols[0]
        return [
            f"What is average {num} by {cat}?",
            f"Which {cat} has the highest {num}?",
            "What patterns or outliers stand out in this data?",
        ]
    if num_cols:
        return [
            f"What are the summary stats for {num_cols[0]}?",
            f"What is the distribution of {num_cols[0]}?",
            "What interesting trends do you see in this dataset?",
        ]
    return [
        "Summarize this dataset for me.",
        "What are the most common values in the data?",
        "What should I explore next in this file?",
    ]


def schema_summary(df: pd.DataFrame) -> str:
    cols = list(df.dtypes.astype(str).items())
    if len(cols) > MAX_SCHEMA_COLS:
        shown = ", ".join(f"{c} ({t})" for c, t in cols[:MAX_SCHEMA_COLS])
        return (
            f"{shown}, ... and {len(cols) - MAX_SCHEMA_COLS} more columns. "
            f"All column names: {', '.join(df.columns[:MAX_SCHEMA_COLS])}..."
        )
    return ", ".join(f"{c} ({t})" for c, t in cols)


def stats_summary(df: pd.DataFrame) -> str:
    if len(df.columns) > 25:
        subset = df.iloc[:, :25]
        return (
            f"(Showing first 25 of {len(df.columns)} columns)\n"
            f"{subset.describe(include='all').to_string()}"
        )
    return df.describe(include="all").to_string()


def get_api_key() -> str | None:
    # A key typed into the sidebar for this session always wins — it lets
    # someone use the app with their own key without touching any config.
    user_key = st.session_state.get("user_api_key")
    if user_key:
        return user_key
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")


def get_client() -> genai.Client | None:
    key = get_api_key()
    if not key:
        return None
    return genai.Client(api_key=key)


GEMINI_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="run_pandas",
            description=(
                "Run a single pandas expression against the dataframe `df` to get REAL "
                "numbers from the user's data. Use this for ANY question about the data. "
                "The expression must reference `df` and return a value, Series, or small "
                "DataFrame. Example: df.groupby('region')['sales'].sum().sort_values()"
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "expr": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "A pandas expression using `df`, e.g. "
                            "df.groupby('region')['sales'].sum()"
                        ),
                    )
                },
                required=["expr"],
            ),
        )
    ]
)


_SAFE_BUILTINS = {
    "len": len, "sum": sum, "min": min, "max": max, "sorted": sorted,
    "round": round, "abs": abs, "list": list, "dict": dict, "str": str,
    "int": int, "float": float, "bool": bool, "range": range,
}


def run_pandas(expr: str, df: pd.DataFrame):
    """Execute a pandas expression against `df`. Returns (text, result_obj).

    Note: this still runs an LLM-authored expression via eval(), so it is
    only appropriate for a demo/trusted context. Builtins are restricted to
    a safe subset (no __import__, open, exec, etc.) to reduce the blast
    radius of unexpected or adversarial expressions.
    """
    try:
        result = eval(
            expr, {"__builtins__": _SAFE_BUILTINS, "df": df, "pd": pd}
        )
        if isinstance(result, (pd.DataFrame, pd.Series)):
            text = result.head(20).to_string()
        else:
            text = str(result)
        return text, result
    except Exception as e:  # feed the error back so Gemini can self-correct
        return f"ERROR: {e}", None


def system_prompt(df: pd.DataFrame) -> str:
    schema = schema_summary(df)
    num_cols, cat_cols, date_cols = infer_columns(df)
    hints = []
    if num_cols:
        hints.append(f"numeric columns: {', '.join(num_cols[:15])}")
    if cat_cols:
        hints.append(f"categorical columns: {', '.join(cat_cols[:15])}")
    if date_cols:
        hints.append(f"date columns: {', '.join(date_cols[:10])}")
    hint_text = "\n".join(hints)
    return (
        "You are Talking Rabbitt, a sharp and friendly business analyst.\n"
        f"The pandas dataframe `df` has {len(df)} rows and columns: {schema}.\n"
        f"{hint_text}\n"
        "Use ONLY columns that exist in this dataset — do not assume sales/region "
        "unless those columns are present. When the user asks anything about the "
        "data, call run_pandas to get the REAL numbers before answering — never "
        "invent figures. You may call it multiple times to dig deeper. Then answer "
        "conversationally in 1-3 sentences, refer back to earlier questions when "
        "relevant, and highlight the 'so what' for the business. Keep it crisp."
    )


def chat(user_text: str, df: pd.DataFrame, client: genai.Client):
    """Agentic loop: model -> tool -> model -> ... -> final answer.

    Returns (answer_text, last_result_obj) where last_result_obj is the most
    recent pandas result (used to draw a chart), or None.
    """
    st.session_state.messages.append(
        types.Content(role="user", parts=[types.Part(text=user_text)])
    )
    last_result = None
    config = types.GenerateContentConfig(
        tools=[GEMINI_TOOL],
        system_instruction=system_prompt(df),
        max_output_tokens=1024,
    )

    MAX_TOOL_ROUNDS = 6
    for _ in range(MAX_TOOL_ROUNDS):
        resp = client.models.generate_content(
            model=MODEL,
            contents=st.session_state.messages,
            config=config,
        )
        if not resp.candidates or not resp.candidates[0].content:
            return (
                "Sorry, I didn't get a usable response from the model. "
                "Please try rephrasing your question.",
                last_result,
            )
        parts = resp.candidates[0].content.parts or []
        st.session_state.messages.append(types.Content(role="model", parts=parts))

        function_calls = [p.function_call for p in parts if p.function_call]
        if function_calls:
            response_parts = []
            for fc in function_calls:
                if fc.name == "run_pandas":
                    expr = (fc.args or {}).get("expr")
                    if not expr:
                        response_parts.append(
                            types.Part.from_function_response(
                                name=fc.name,
                                response={"result": "ERROR: no expression provided"},
                            )
                        )
                        continue
                    text, obj = run_pandas(expr, df)
                    if obj is not None:
                        last_result = obj
                    response_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response={"result": text},
                        )
                    )
            st.session_state.messages.append(
                types.Content(role="user", parts=response_parts)
            )
            continue

        answer = "".join(p.text for p in parts if p.text)
        return answer, last_result

    return (
        "I dug into the data a few times but couldn't settle on a final "
        "answer — could you narrow down the question?",
        last_result,
    )


def chart_from_result(obj):
    # Returns a plotly Figure, or None if no sensible chart can be made.
    """Best-effort auto-chart of a pandas result."""
    try:
        if isinstance(obj, pd.Series) and len(obj) > 1:
            d = obj.reset_index()
            d.columns = [str(c) for c in d.columns]
            return px.bar(d, x=d.columns[0], y=d.columns[1])
        if isinstance(obj, pd.DataFrame) and obj.shape[1] >= 2 and len(obj) > 1:
            cols = obj.columns.astype(str)
            return px.bar(obj, x=cols[0], y=cols[1])
    except Exception:
        return None
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar: data source
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.title("🐰 Talking Rabbitt")
st.sidebar.caption("AI-Powered Business Intelligence")

with st.sidebar.expander("🔑 Use your own Gemini API key", expanded=False):
    st.caption(
        "Optional. Overrides any server-configured key, for this browser "
        "session only — it's never written to disk, logged, or shown "
        "back to you."
    )
    entered_key = st.text_input(
        "Gemini API key",
        type="password",
        placeholder="AIza...",
        label_visibility="collapsed",
        key="user_api_key_input",
    )
    st.session_state.user_api_key = entered_key.strip() if entered_key else None
    if st.session_state.user_api_key:
        st.success("Using your key for this session.")
        if st.button("Clear key", key="clear_user_api_key"):
            st.session_state.user_api_key = None
            st.session_state.pop("user_api_key_input", None)
            st.rerun()

uploaded = st.sidebar.file_uploader("Upload CSV / Excel", type=["csv", "xlsx"])
source_key = data_source_key(uploaded)
if "data_source" not in st.session_state:
    st.session_state.data_source = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "display" not in st.session_state:
    st.session_state.display = []

reset_conversation_if_needed(source_key)

if uploaded is not None:
    try:
        df = load_uploaded(uploaded)
        st.sidebar.success(f"Loaded {uploaded.name}")
    except Exception as e:
        st.sidebar.error(f"Could not read file: {e}")
        df = load_sample()
        st.sidebar.warning("Falling back to sample sales data")
else:
    df = load_sample()
    st.sidebar.info("Using pre-loaded sample sales data")

num_cols, cat_cols, date_cols = infer_columns(df)

client = get_client()
if client is None:
    st.sidebar.error(
        "Add your own Gemini API key above, or set GOOGLE_API_KEY, to enable the chatbot"
    )

st.sidebar.caption(f"{len(df):,} rows · {len(df.columns)} columns")


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.title("🐰 Talking Rabbitt")
st.markdown("#### Turn any spreadsheet into a conversation.")

# ─────────────────────────────────────────────────────────────────────────────
# KPI cards + static dashboard (works with any CSV schema)
# ─────────────────────────────────────────────────────────────────────────────
has_sales = "sales" in df.columns
metric_num = "sales" if has_sales else (num_cols[0] if num_cols else None)
metric_cat = "region" if "region" in df.columns else (cat_cols[0] if cat_cols else None)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", len(df.columns))
if metric_num:
    label = metric_num.replace("_", " ").title()
    c3.metric(f"Total {label}", f"{df[metric_num].sum():,.2f}")
    if len(num_cols) > 1:
        c4.metric(
            f"Avg {num_cols[1].replace('_', ' ').title()}",
            f"{df[num_cols[1]].mean():,.2f}",
        )
    elif metric_cat:
        top = df.groupby(metric_cat)[metric_num].sum().idxmax()
        c4.metric(f"Top {metric_cat.replace('_', ' ').title()}", str(top))

with st.expander("📊 Dashboard", expanded=True):
    d1, d2, d3 = st.columns(3)
    chart_num = metric_num or (num_cols[0] if num_cols else None)
    chart_cat = metric_cat or (cat_cols[0] if cat_cols else None)
    chart_date = "date" if "date" in df.columns else (date_cols[0] if date_cols else None)

    if chart_cat and chart_num:
        grouped = top_n_group(df, chart_cat, chart_num)
        d1.plotly_chart(
            px.bar(
                grouped,
                x=chart_cat,
                y=chart_num,
                title=f"Avg {chart_num} by {chart_cat}",
                color=chart_cat,
            ),
            width="stretch",
        )
    elif chart_num:
        d1.plotly_chart(
            px.histogram(df, x=chart_num, title=f"Distribution of {chart_num}"),
            width="stretch",
        )

    if chart_date and chart_num:
        ts = df.copy()
        ts[chart_date] = pd.to_datetime(ts[chart_date], errors="coerce")
        ts = ts.dropna(subset=[chart_date])
        ts = ts.groupby(ts[chart_date].dt.to_period("M").astype(str))[chart_num].mean()
        ts = ts.reset_index()
        ts.columns = ["month", chart_num]
        d2.plotly_chart(
            px.line(ts, x="month", y=chart_num, title=f"{chart_num} Over Time", markers=True),
            width="stretch",
        )
    elif len(num_cols) >= 2:
        d2.plotly_chart(
            px.scatter(df, x=num_cols[0], y=num_cols[1], title=f"{num_cols[1]} vs {num_cols[0]}"),
            width="stretch",
        )

    if chart_cat and chart_num:
        pie_data = top_n_group(df, chart_cat, chart_num)
        d3.plotly_chart(
            px.pie(pie_data, names=chart_cat, values=chart_num, title=f"{chart_num} by {chart_cat}"),
            width="stretch",
        )
    elif chart_cat:
        counts = df[chart_cat].value_counts().head(10).reset_index()
        counts.columns = [chart_cat, "count"]
        d3.plotly_chart(
            px.bar(counts, x=chart_cat, y="count", title=f"Top {chart_cat} values"),
            width="stretch",
        )

# ─────────────────────────────────────────────────────────────────────────────
# MVP 5 — Recommendations
# ─────────────────────────────────────────────────────────────────────────────
if st.button("💡 Analyze My Business", disabled=client is None):
    if client is not None:
        with st.spinner("Thinking strategically..."):
            summary = stats_summary(df)
            breakdown = ""
            if metric_cat and metric_num:
                breakdown = df.groupby(metric_cat)[metric_num].agg(["mean", "sum"]).to_string()
            msg = client.models.generate_content(
                model=MODEL,
                contents=(
                    "You are a business strategist. Based on these stats from the user's "
                    "uploaded dataset, give exactly 3 concrete, specific recommendations "
                    "as bullet points. Use the actual column names from the data.\n\n"
                    f"Summary:\n{summary}\n\nBreakdown:\n{breakdown}"
                ),
                config=types.GenerateContentConfig(max_output_tokens=600),
            )
            st.info(msg.text)

# ─────────────────────────────────────────────────────────────────────────────
# Conversational chatbot
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("### 💬 Ask your data anything")

SAMPLES = sample_questions(df)
sc = st.columns(len(SAMPLES))
clicked = None
for i, q in enumerate(SAMPLES):
    if sc[i].button(q, key=f"s{i}", disabled=client is None):
        clicked = q

# render prior conversation
for role, text, obj in st.session_state.display:
    with st.chat_message(role):
        st.write(text)
        fig = chart_from_result(obj) if role == "assistant" else None
        if fig is not None:
            st.plotly_chart(fig, width="stretch")

typed = st.chat_input("Ask about your business...", disabled=client is None)
prompt = clicked or typed

if prompt and client is not None:
    st.session_state.display.append(("user", prompt, None))
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Analyzing your data..."):
            try:
                answer, result = chat(prompt, df, client)
            except Exception as e:
                answer, result = f"Sorry, something went wrong: {e}", None
        st.write(answer)
        fig = chart_from_result(result)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
    st.session_state.display.append(("assistant", answer, result))