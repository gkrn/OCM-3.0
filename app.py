
import streamlit as st
import pandas as pd
import numpy as np
import io
import matplotlib.pyplot as plt

st.set_page_config(page_title="OCM 3.0 – Culture & Org Design Dashboard", layout="wide")

st.title("OCM 3.0 – Culture & Org Design Dashboard")
st.caption("Heatmaps • Persona Prioritization • AI Readiness • ROI Simulator")

# ---------- Sidebar Nav ----------
page = st.sidebar.radio("Navigate", ["📊 Heatmap", "👥 Personas", "📈 ROI Simulator & AI Readiness"])

# ---------- Helpers ----------
def draw_heatmap(df, title, cmap="RdYlGn_r", show_values=True, value_fmt="{:.0f}", vmin=None, vmax=None, transpose=False):
    if "Department" not in df.columns:
        st.error("Missing required column: Department")
        return None
    metric_cols = [c for c in df.columns if c != "Department"]
    if not metric_cols:
        st.error("Please include at least one metric column.")
        return None

    if transpose:
        heat_df = df.set_index("Department").T.reset_index().rename(columns={"index":"Metric"})
        row_labels = heat_df["Metric"].tolist()
        col_labels = heat_df.columns.tolist()[1:]
        data = heat_df[col_labels].to_numpy(dtype=float)
    else:
        row_labels = df["Department"].astype(str).tolist()
        col_labels = metric_cols
        data = df[col_labels].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(1.5 + 0.5*len(col_labels), 1.2 + 0.5*len(row_labels)))
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticklabels(row_labels)

    ax.set_xticks(np.arange(-.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="w", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    if show_values:
        for i in range(len(row_labels)):
            for j in range(len(col_labels)):
                try:
                    ax.text(j, i, value_fmt.format(data[i, j]), ha="center", va="center")
                except Exception:
                    ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center")

    fig.colorbar(im, ax=ax)
    ax.set_title(title, pad=12)
    st.pyplot(fig, clear_figure=True)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=220)
    return buf.getvalue()

def compute_ai_readiness(df, weights):
    # weights: dict of metric -> weight (positive expected for good metrics; use negative for bad ones like Resistance)
    # normalize each metric to 0-100 then apply weights
    df = df.copy()
    metric_cols = [c for c in df.columns if c != "Department"]
    norm = {}
    for c in metric_cols:
        col = pd.to_numeric(df[c], errors="coerce")
        minv, maxv = col.min(), col.max()
        if maxv > minv:
            norm[c] = (col - minv) / (maxv - minv) * 100.0
        else:
            norm[c] = pd.Series(np.zeros(len(col)))
    norm_df = pd.DataFrame(norm)
    # align weights
    w = np.array([weights.get(c, 0.0) for c in norm_df.columns])
    if np.abs(w).sum() == 0:
        w = np.ones_like(w)
    # scale to 100
    raw = norm_df.values @ w
    # shift/scale to 0–100
    raw_min, raw_max = raw.min(), raw.max()
    if raw_max > raw_min:
        score = (raw - raw_min) / (raw_max - raw_min) * 100.0
    else:
        score = np.zeros_like(raw)
    out = df[["Department"]].copy()
    out["AI_Readiness_Score"] = score
    return out

def persona_bucket(row, thresholds):
    # thresholds: dict with keys influence, readiness, sentiment/resistance
    # Expect columns: Person, Department, Influence(0-100), Readiness(0-100), Sentiment or Resistance
    # If Resistance column present, invert into Sentiment proxy
    sent = None
    if "Sentiment" in row:
        sent = row["Sentiment"]
    elif "Resistance" in row:
        sent = 100 - row["Resistance"]
    else:
        sent = 50
    inf = row.get("Influence", 50)
    rdy = row.get("Readiness", 50)

    if inf >= thresholds["influence_high"] and rdy >= thresholds["readiness_high"] and sent >= thresholds["sentiment_high"]:
        return "Champion"
    if rdy < thresholds["readiness_low"] and sent < thresholds["sentiment_low"]:
        return "Blocker"
    if (rdy >= thresholds["readiness_mid"] and sent >= thresholds["sentiment_mid"]) or inf >= thresholds["influence_high"]:
        return "Skeptic-Influencer" if sent < thresholds["sentiment_mid"] else "Advocate"
    return "Neutral"

# ---------- Demo sample data ----------
sample_org = pd.DataFrame({
    "Department": ["Sales","Marketing","IT","HR","Finance","Ops"],
    "Resistance": [70,60,80,30,50,65],
    "Engagement": [50,55,40,70,60,45],
    "Readiness":  [40,45,35,60,55,50],
})

sample_people = pd.DataFrame({
    "Person": ["Asha","Bala","Chirag","Deepti","Eshan","Farah","Gopal","Hina"],
    "Department": ["Sales","IT","IT","HR","Ops","Finance","Marketing","Sales"],
    "Influence": [75,60,85,40,55,65,45,90],
    "Readiness": [65,40,55,80,45,60,50,35],
    "Resistance": [30,65,55,20,60,35,45,70],  # 0=none 100=high
})

# ---------- Page 1: Heatmap ----------
if page == "📊 Heatmap":
    st.subheader("Cultural Heatmap")
    st.write("Upload organization-level data or edit manually. Columns: **Department** + any metrics (e.g., Resistance, Engagement, Readiness).")

    u = st.file_uploader("Upload CSV (Department + metrics)", type=["csv"], key="org")
    if u:
        try:
            org = pd.read_csv(u)
        except Exception:
            u.seek(0)
            org = pd.read_csv(u, encoding="latin-1")
    else:
        org = st.data_editor(sample_org, num_rows="dynamic", key="org_editor")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        cmap = st.selectbox("Colormap", ["RdYlGn_r","RdYlGn","viridis","plasma","coolwarm","Greens","Reds"])
    with col2:
        show_vals = st.checkbox("Show values", True)
    with col3:
        vmin = st.number_input("Color min (auto if blank)", value=None, step=1, format="%.2f")
    with col4:
        vmax = st.number_input("Color max (auto if blank)", value=None, step=1, format="%.2f")
    transpose = st.checkbox("Transpose (metrics as rows)", False)
    fmt = st.text_input("Value format", "{:.0f}")
    png = draw_heatmap(org, "Cultural Heatmap: Friction & Readiness", cmap=cmap, show_values=show_vals, value_fmt=fmt, vmin=vmin, vmax=vmax, transpose=transpose)
    if png:
        st.download_button("⬇️ Download heatmap PNG", data=png, file_name="heatmap.png", mime="image/png")

    with st.expander("Show data"):
        st.dataframe(org)

# ---------- Page 2: Personas ----------
elif page == "👥 Personas":
    st.subheader("Persona Prioritization")
    st.write("Upload people-level data (**Person, Department, Influence, Readiness,** and either **Sentiment** or **Resistance**). Or edit the sample.")

    up = st.file_uploader("Upload People CSV", type=["csv"], key="people")
    if up:
        try:
            people = pd.read_csv(up)
        except Exception:
            up.seek(0); people = pd.read_csv(up, encoding="latin-1")
    else:
        people = st.data_editor(sample_people, num_rows="dynamic", key="people_editor")

    th = {
        "influence_high": st.slider("Influence high ≥", 50, 95, 75),
        "readiness_high": st.slider("Readiness high ≥", 50, 95, 70),
        "sentiment_high": st.slider("Sentiment high ≥", 50, 95, 70),
        "readiness_low": st.slider("Readiness low <",  0, 50, 40),
        "sentiment_low": st.slider("Sentiment low <",  0, 50, 40),
        "readiness_mid": st.slider("Readiness mid ≥",  40, 70, 55),
        "sentiment_mid": st.slider("Sentiment mid ≥",  40, 70, 55),
    }

    # Bucket
    people_proc = people.copy()
    for c in ["Influence","Readiness","Sentiment","Resistance"]:
        if c in people_proc.columns:
            people_proc[c] = pd.to_numeric(people_proc[c], errors="coerce")
    people_proc["Persona"] = people_proc.apply(lambda r: persona_bucket(r, th), axis=1)

    # Display summary
    st.write("### Persona Counts")
    counts = people_proc["Persona"].value_counts().reset_index()
    counts.columns = ["Persona","Count"]
    st.dataframe(counts)

    # Bar chart
    fig = plt.figure(figsize=(6,4))
    plt.bar(counts["Persona"], counts["Count"])
    plt.title("Persona Distribution")
    plt.xlabel("Persona"); plt.ylabel("Count"); plt.xticks(rotation=20, ha="right")
    st.pyplot(fig, clear_figure=True)

    st.write("### Detailed Table")
    st.dataframe(people_proc)

    # Download CSV
    csv = people_proc.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download personas CSV", data=csv, file_name="personas_scored.csv", mime="text/csv")

# ---------- Page 3: ROI Simulator & AI Readiness ----------
else:
    st.subheader("AI Readiness & ROI Simulator")

    st.markdown("**Step 1 – Upload org-level metrics** (Department + metrics). Recommended metrics: Resistance (lower is better), Engagement, Readiness, PsychologicalSafety.")
    u = st.file_uploader("Upload org CSV", type=["csv"], key="org2")
    if u:
        try:
            org = pd.read_csv(u)
        except Exception:
            u.seek(0); org = pd.read_csv(u, encoding="latin-1")
    else:
        org = sample_org.copy()
        st.info("Using sample org data.")

    st.markdown("**Step 2 – Set AI Readiness weights** (positive for good metrics; use negative weights for metrics where high values are bad, e.g., Resistance).")

    metric_cols = [c for c in org.columns if c != "Department"]
    cols = st.columns(min(4, len(metric_cols)) or 1)
    weights = {}
    for i, m in enumerate(metric_cols):
        with cols[i % len(cols)]:
            default = -0.4 if m.lower().startswith("resist") else 0.3
            weights[m] = st.number_input(f"Weight for {m}", value=float(default), step=0.1, key=f"w_{m}")

    scores = compute_ai_readiness(org, weights)
    st.write("### AI Readiness by Department (0–100)")
    st.dataframe(scores.sort_values("AI_Readiness_Score", ascending=False))

    # Plot scores
    fig = plt.figure(figsize=(7,4))
    order = scores.sort_values("AI_Readiness_Score", ascending=False)
    plt.bar(order["Department"], order["AI_Readiness_Score"])
    plt.title("AI Readiness Score by Department")
    plt.xlabel("Department"); plt.ylabel("Score"); plt.xticks(rotation=20, ha="right")
    st.pyplot(fig, clear_figure=True)

    # ---------- ROI Simulator ----------
    st.markdown("---")
    st.subheader("ROI Simulator (12 months)")

    colA, colB, colC, colD = st.columns(4)
    with colA:
        headcount = st.number_input("Headcount impacted", 10, 100000, 500)
    with colB:
        avg_salary = st.number_input("Avg fully-loaded monthly cost (₹)", 10000, 1000000, 120000, step=10000)
    with colC:
        baseline_prod = st.slider("Baseline productivity index", 0.1, 1.0, 0.7)
    with colD:
        uplift_at_full = st.slider("Productivity uplift at 100% adoption", 0.0, 0.5, 0.12)

    st.write("**Adoption curve** (logistic-style):")
    speed = st.selectbox("Adoption speed", ["Slow", "Moderate", "Fast"], index=1)
    if speed == "Slow":
        k, mid = 0.4, 9
    elif speed == "Fast":
        k, mid = 0.8, 5
    else:
        k, mid = 0.6, 7

    months = np.arange(1, 13)
    adoption = 1 / (1 + np.exp(-k * (months - mid)))  # 0..1
    # Link adoption to average AI Readiness (0..1)
    avg_readiness = scores["AI_Readiness_Score"].mean() / 100.0 if len(scores) else 0.5
    adoption = adoption * (0.6 + 0.8*avg_readiness)  # cap by readiness

    # Savings from productivity uplift
    monthly_cost = headcount * avg_salary
    uplift = uplift_at_full * adoption  # 0.. uplift_at_full
    effective_prod = baseline_prod * (1 + uplift)
    benefit = monthly_cost * (effective_prod - baseline_prod)

    # Simple costs: training + change mgmt program
    prog_cost_fixed = st.number_input("Program fixed cost (₹)", 0, 100000000, 3000000, step=100000)
    prog_cost_monthly = st.number_input("Program monthly run-rate (₹)", 0, 10000000, 300000, step=50000)
    cost = prog_cost_fixed/12.0 + prog_cost_monthly

    net_roi = benefit - cost
    cum_roi = np.cumsum(net_roi)

    # Plot curves
    fig2 = plt.figure(figsize=(8,4))
    plt.plot(months, benefit, label="Monthly Benefit (₹)")
    plt.plot(months, np.full_like(months, cost), label="Monthly Program Cost (₹)")
    plt.plot(months, net_roi, label="Net ROI (₹)")
    plt.title("ROI Simulator – Monthly")
    plt.xlabel("Month"); plt.ylabel("₹"); plt.legend()
    st.pyplot(fig2, clear_figure=True)

    fig3 = plt.figure(figsize=(8,4))
    plt.plot(months, cum_roi)
    plt.title("Cumulative ROI (₹)")
    plt.xlabel("Month"); plt.ylabel("₹")
    st.pyplot(fig3, clear_figure=True)

    # Download data
    out = pd.DataFrame({
        "Month": months,
        "Adoption": adoption,
        "MonthlyBenefit": benefit,
        "MonthlyCost": np.full_like(months, cost),
        "NetROI": net_roi,
        "CumulativeROI": cum_roi
    })
    st.download_button("⬇️ Download ROI data (CSV)", data=out.to_csv(index=False).encode("utf-8"), file_name="roi_simulator.csv", mime="text/csv")

    st.caption("Note: This is a directional estimator for portfolio-level decisions, not a financial statement.")
