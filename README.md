# 🐰 Talking Rabbitt

**AI-Powered Business Intelligence Dashboard**
*CRAZY BUILD 2026 · Problem Statement 1*

Upload any spreadsheet (or use the built-in sample data) and talk to it in
plain English. Talking Rabbitt doesn't guess numbers — it uses Gemini as an
agent that writes real pandas queries, runs them against your actual
dataframe, and explains the real result back to you.

---

## Features

- 📁 Upload any CSV or Excel file — the dashboard adapts to whatever columns
  it finds (numeric, categorical, date)
- 📊 Auto-generated KPI cards and charts (bar, line, pie, histogram,
  scatter) based on your data's shape
- 💬 Conversational chat that calls a real `pandas` expression under the
  hood for every answer, so numbers are never hallucinated
- 💡 One-click "Analyze My Business" for a quick set of AI-generated
  recommendations
- Works out of the box with a synthetic sample dataset if you don't upload
  anything

---

## Requirements

- Python 3.10+
- A [Google AI Studio](https://aistudio.google.com/apikey) API key (free
  tier works) for the Gemini model used by the chatbot

---

## 1. Set up the environment

```bash
# clone / cd into the project folder first
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt`:

```
streamlit>=1.59
pandas>=2.0
numpy>=1.26
plotly>=5.20
google-genai>=1.0
```

---

## 2. Add your Gemini API key

You have three options — pick whichever is easiest. They're checked in
this order, so a key entered in the app always wins:

**Option A — Enter it in the app (no setup needed)**

Just run the app (see step 4) and open **🔑 Use your own Gemini API key**
in the sidebar. Paste your key into the masked field. It's:
- used only for your current browser session
- never written to disk, logged, or echoed back to you
- easy to remove with the **Clear key** button, which also wipes it from
  the app's session state

This is the simplest way for someone else running your deployment to use
their own key without touching any config files.

**Option B — Streamlit secrets**

Create `.streamlit/secrets.toml` in the project folder:

```toml
GOOGLE_API_KEY = "your-api-key-here"
```

**Option C — Environment variable**

```bash
export GOOGLE_API_KEY="your-api-key-here"     # on Windows (PowerShell): $env:GOOGLE_API_KEY="your-api-key-here"
```

`GEMINI_API_KEY` also works as a fallback name for the same variable.

Without any key set, the dashboard and charts still work — only the
chatbot and the "Analyze My Business" button will be disabled, and you'll
see a warning in the sidebar.

---

## 3. (Optional) Add sample data

The app ships with an optional `sample_sales.csv` (columns: `date`,
`region`, `sales`) used when no file is uploaded. If that file isn't
present, the app automatically falls back to a small synthetic sales
dataset, so it always runs — you don't need to provide anything to try it
out.

To use your own sample instead, just add a `sample_sales.csv` with a
`date` column to the project folder.

---

## 4. Run the app

```bash
streamlit run app.py
```

This opens the dashboard in your browser at `http://localhost:8501`.

---

## Using it

1. **Upload data** from the sidebar, or leave it blank to explore the
   sample dataset.
2. **Scan the KPI cards and charts** — these are generated automatically
   from whatever numeric/categorical/date columns exist in your file.
3. **Ask a question** in the chat box (or click one of the suggested
   questions). Talking Rabbitt will:
   - write a pandas expression against your real dataframe
   - run it
   - explain the actual result in 1–3 sentences
4. Click **💡 Analyze My Business** for three concrete, data-grounded
   recommendations.

---

## Notes & limitations

- The chatbot executes model-generated pandas expressions via a restricted
  `eval()` (safe builtins only — no file access, imports, or shell calls).
  This is fine for a demo/personal-use setting but isn't a hardened
  sandbox; don't expose this app to untrusted public users without adding
  a proper execution sandbox.
- Very wide datasets (40+ columns) are summarized rather than shown in
  full to keep prompts to Gemini within reasonable size.
- The chat's tool-calling loop is capped at 6 rounds per question to avoid
  runaway API usage on ambiguous prompts.