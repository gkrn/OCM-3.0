
# OCM 3.0 – Culture & Org Design Dashboard

A Streamlit app that provides:
- **Heatmap Builder** (department × metrics)
- **Persona Prioritization** (Champions, Neutrals, Skeptics, Blockers – rule-based)
- **AI Readiness Scoring** (weighted index across metrics)
- **ROI Simulator** (12-month adoption curve linked to readiness)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push these files to a public GitHub repo.
2. Go to https://share.streamlit.io/ and connect your GitHub.
3. Choose your repo and set **Main file path** to `app.py`.
4. Add `requirements.txt`. Deploy.
5. Share the generated URL.

## CSV formats
- **Org-level (for Heatmap & AI Readiness)**: `Department, Resistance, Engagement, Readiness, PsychologicalSafety`
- **People-level (for Personas)**: `Person, Department, Influence, Readiness, Sentiment` *or* `Resistance`

Sample files:
- `org_sample.csv`
- `persona_sample.csv`
