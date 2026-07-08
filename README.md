# 🐰 Talking Rabbitt — AI-Powered Business Intelligence Dashboard

**CRAZY BUILD 2026 · Problem Statement 1**

Upload any spreadsheet and **talk to your data**. Ask *"why did sales drop in Q3?"*
and get the real number, a chart, and a plain-English explanation.

## The core idea (what makes it not-a-toy)

The AI **does not guess numbers**. When you ask a question:

1. Claude writes a `pandas` query as a **tool call**
2. Our code runs it on the **real dataframe**
3. The real result goes back to Claude, which **explains it conversationally**

That's genuine agentic tool-use — so the numbers are always correct, and it can
dig deeper with multiple queries in one turn.

## Run it (3 steps)

```bash
pip install -r requirements.txt
python generate_data.py          # creates sample_sales.csv (already included)
streamlit run app.py
```

Set your API key first:

```bash
# Windows PowerShell
setx ANTHROPIC_API_KEY "sk-ant-..."     # then open a new terminal

# Windows Git Bash / macOS / Linux
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Demo script (rehearse these 3)

1. **"What are total sales by region?"** → number + bar chart
2. **"Which region performed worst and why?"** → East collapsed in Q3 (the wow)
3. **"What should we do about it?"** → remembers context, gives advice

Then click **💡 Analyze My Business** for 3 strategic recommendations.

## Features

- 📊 Auto-generated KPI cards + dashboard (region / time / category)
- 💬 Conversational chatbot with memory (multi-turn follow-ups work)
- 🧠 Agentic pandas tool-use (real numbers, self-corrects on errors)
- 💡 One-click AI business recommendations
- 📁 Upload your own CSV/XLSX, or use the pre-loaded sample

## Architecture

```
Spreadsheet ──▶ Streamlit UI ──▶ Claude (tool-use loop)
                                     │
                          run_pandas │  ◀── your code executes on real df
                                     ▼
                          real numbers ──▶ Claude explains ──▶ chart + text
```

## Note
`run_pandas` uses `eval` for speed of building — fine for a demo, sandbox it
(restricted globals / AST allow-list) before any real deployment.
