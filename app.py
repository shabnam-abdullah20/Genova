from __future__ import annotations

from pathlib import Path
import json
import re
import hashlib
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
PCOS_BASE = DATA_ROOT / "PCOS_Handover_Package"
DEG_DIR = PCOS_BASE / "PCOS_DEG"
ML_DIR = PCOS_BASE / "PCOS_ML_Recovery"
ENDO_ROOT = DATA_ROOT / "Endometriosis_Handover" / "ENDOMETRIOSIS_PROJECT_DEMO"
LITERATURE_DIR = DATA_ROOT / "literature"
PAPER_DOCX = LITERATURE_DIR / "suhana_mams_template_15_papers.docx"
LABELS_FILE = LITERATURE_DIR / "relevance_labels.csv"

st.set_page_config(
    page_title="Genova | Research Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- THEME STUDIO ----------
DEFAULTS = {
    "mode": "Light",
    "accent": "#6F8874",
    "density": "Comfortable",
    "font": "Inter",
    "chart_palette": "Sage",
}
if "genova_theme" not in st.session_state:
    st.session_state.genova_theme = DEFAULTS.copy()

theme = st.session_state.genova_theme
with st.sidebar:
    st.markdown("# 🧬 GENOVA")
    st.caption("RESEARCH INTELLIGENCE PLATFORM")
    with st.expander("Appearance studio", expanded=False):
        mode = st.selectbox("Appearance", ["Light", "Dark", "System"],
                            index=["Light", "Dark", "System"].index(theme["mode"]))
        accent = st.color_picker("Accent colour", theme["accent"])
        density = st.selectbox("Interface density", ["Comfortable", "Compact"],
                               index=["Comfortable", "Compact"].index(theme["density"]))
        font = st.selectbox("Typography", ["Inter", "Manrope", "IBM Plex Sans"],
                            index=["Inter", "Manrope", "IBM Plex Sans"].index(theme["font"]))
        palette = st.selectbox("Chart palette", ["Sage", "Burgundy", "Ocean", "Monochrome"],
                               index=["Sage", "Burgundy", "Ocean", "Monochrome"].index(theme["chart_palette"]))
        a, b = st.columns(2)
        if a.button("Apply", use_container_width=True):
            st.session_state.genova_theme = {
                "mode": mode, "accent": accent, "density": density,
                "font": font, "chart_palette": palette
            }
            st.rerun()
        if b.button("Reset", use_container_width=True):
            st.session_state.genova_theme = DEFAULTS.copy()
            st.rerun()

theme = st.session_state.genova_theme
dark = theme["mode"] == "Dark"
bg = "#111A16" if dark else "#F5F4EE"
panel = "#1B2821" if dark else "#FFFFFF"
fg = "#F1F1E9" if dark else "#26332B"
muted = "#B4C0B7" if dark else "#6D786F"
border = "#34463B" if dark else "#E3E5DC"
accent = theme["accent"]
spacing = "1rem" if theme["density"] == "Comfortable" else ".65rem"
font_family = {
    "Inter": "Inter, sans-serif",
    "Manrope": "Manrope, sans-serif",
    "IBM Plex Sans": "'IBM Plex Sans', sans-serif",
}[theme["font"]]
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Inter:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {{ --genova-accent: {accent}; }}
html, body, [class*="css"] {{ font-family: {font_family}; }}
.stApp {{ background: {bg}; color: {fg}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }}
[data-testid="stSidebar"] {{ background: {panel}; border-right: 1px solid {border}; }}
[data-testid="stMetric"] {{
  background: {panel}; border: 1px solid {border}; padding: {spacing};
  border-radius: 14px;
}}
[data-testid="stMetricLabel"] {{ color: {muted}; }}
[data-testid="stMetricValue"] {{ color: {fg}; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{
  border-color: {border}; border-radius: 14px;
}}
.stButton button, .stDownloadButton button {{
  border-radius: 10px; border: 1px solid {accent}; color: {fg};
}}
.stButton button[kind="primary"] {{ background: {accent}; color: white; }}
h1, h2, h3 {{ letter-spacing: -0.035em; }}
small, .stCaption {{ color: {muted}; }}
:focus-visible {{ outline: 3px solid {accent} !important; outline-offset: 2px; }}
</style>
""", unsafe_allow_html=True)

# ---------- DATA ACCESS ----------
def safe_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path) if path.exists() else None
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return None

def find_file(root: Path, filename: str) -> Optional[Path]:
    if not root.exists():
        return None
    matches = list(root.rglob(filename))
    return matches[0] if matches else None

@st.cache_data(show_spinner="Loading research datasets…")
def load_core():
    files = {
        "deg": DEG_DIR / "PCOS_DEG_master_all.csv",
        "summary": DEG_DIR / "PCOS_DEG_summary.csv",
        "models": ML_DIR / "Model_Performance_Recovered.csv",
        "top25": ML_DIR / "Top25_Candidate_Ranking_Recovered.csv",
        "final15": ML_DIR / "Final15_Candidate_Shortlist_Recovered.csv",
        "enrichment": ML_DIR / "Enrichment_Summary_Recovered.csv",
        "intersections": ML_DIR / "Enrichment_Gene_Intersections_Recovered.csv",
    }
    missing = [str(p.relative_to(ROOT)) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required PCOS files: " + ", ".join(missing))
    return {k: pd.read_csv(v) for k, v in files.items()}

try:
    data = load_core()
    PCOS_OK = True
    PCOS_ERROR = ""
except Exception as exc:
    data = {}
    PCOS_OK = False
    PCOS_ERROR = str(exc)

endo = {
    "evidence": safe_csv(find_file(ENDO_ROOT, "Cross_Dataset_Gene_Evidence_RELIABLE.csv") or Path("/__missing__")),
    "top20": safe_csv(find_file(ENDO_ROOT, "Top_20_Endometriosis_Candidate_Genes.csv") or Path("/__missing__")),
    "enrichment": safe_csv(find_file(ENDO_ROOT, "Endometriosis_Significant_Enrichment_v1.csv") or Path("/__missing__")),
    "ml_f1": safe_csv(find_file(ENDO_ROOT, "Endometriosis_10_Dataset_6_Model_F1_Summary.csv") or Path("/__missing__")),
    "validation": safe_csv(find_file(ENDO_ROOT, "Endometriosis_ML_Validation_Status_Report.csv") or Path("/__missing__")),
    "status": safe_csv(find_file(ENDO_ROOT, "STEP8_Dataset_Status.csv") or Path("/__missing__")),
}
ENDO_OK = any(v is not None for v in endo.values())

SAGE = ["#6F8874", "#A8B7A5", "#C9B69B", "#8B6F78", "#40584A"]
BURGUNDY = ["#713D4B", "#A66C78", "#C7A0A5", "#D7C5B7", "#4B343B"]
OCEAN = ["#456B72", "#7FA5A3", "#B8C9BD", "#6C8290", "#344B54"]
MONO = ["#36413A", "#68736B", "#9BA39A", "#C2C7BF", "#E0E2DC"]
PALETTES = {"Sage": SAGE, "Burgundy": BURGUNDY, "Ocean": OCEAN, "Monochrome": MONO}
COLORS = PALETTES[theme["chart_palette"]]

# ---------- NAVIGATION ----------
pages = [
    "Overview", "PCOS workspace", "Endometriosis workspace",
    "Gene explorer", "Model evaluation", "Pathway explorer",
    "Cross-disease evidence", "Literature intelligence", "Data & methods"
]
with st.sidebar:
    page = st.radio("WORKSPACES", pages, label_visibility="visible")
    st.divider()
    st.caption("DATA STATUS")
    st.write("🟢 PCOS loaded" if PCOS_OK else "🔴 PCOS unavailable")
    st.write("🟢 Endometriosis loaded" if ENDO_OK else "🟡 Endometriosis files unavailable")
    st.write("🟡 Uterine fibroids pending")
    st.caption("Research prototype · Evidence-aware")

st.markdown(
    f"<div style='color:{muted};font-size:.75rem;letter-spacing:.14em;font-weight:700'>GENOVA / RESEARCH WORKSPACE</div>",
    unsafe_allow_html=True
)
st.title(page)
st.caption("Computational gene prioritisation across gynaecological research.")

def metric_row(items):
    cols = st.columns(len(items))
    for col, (label, value, help_text) in zip(cols, items):
        col.metric(label, value, help=help_text)

def clean_gene(s):
    return s.dropna().astype(str).str.strip().str.upper()

def chart_layout(fig):
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor=panel, plot_bgcolor=panel, font_color=fg,
        colorway=COLORS, margin=dict(l=12, r=12, t=55, b=12),
        legend_title_text=""
    )
    return fig

if page == "Overview":
    st.markdown("### A consolidated view of the current research programme")
    st.write("Genova brings together differential-expression evidence, recovered model evaluations, candidate prioritisation and functional interpretation. The platform distinguishes completed analyses from exploratory comparisons and pending work.")
    pcos_count = len(data["summary"]) if PCOS_OK else "—"
    genes_count = f"{int(data['summary']['Genes_tested'].sum()):,}" if PCOS_OK and "Genes_tested" in data["summary"] else "—"
    model_count = len(data["models"]) if PCOS_OK else "—"
    endo_count = len(endo["evidence"]) if endo["evidence"] is not None else "—"
    metric_row([
        ("PCOS datasets", pcos_count, "Datasets represented in the PCOS DEG summary"),
        ("PCOS genes tested", genes_count, "Sum of dataset-level tested gene counts"),
        ("PCOS ML models", model_count, "Recovered six-model comparison table"),
        ("Endometriosis evidence genes", endo_count, "Rows in reliable cross-dataset evidence file"),
    ])
    st.divider()
    left, right = st.columns(2)
    with left:
        st.markdown("#### Research status")
        status_df = pd.DataFrame({
            "Workstream": ["PCOS DEG + ML recovery", "Endometriosis evidence", "PCOS–Endometriosis integration", "Uterine Fibroids"],
            "Status": ["Available" if PCOS_OK else "Data missing", "Available" if ENDO_OK else "Data missing", "Exploratory only", "Pending"],
        })
        st.dataframe(status_df, use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Current interpretation boundary")
        st.info("The cross-disease comparison is an exploratory gene-symbol overlap, not a validated shared biomarker set. Fibroids analysis has not yet been integrated.")
    if PCOS_OK:
        st.markdown("#### PCOS nominal DEG signal by dataset")
        s = data["summary"].copy()
        if "Nominal_p_below_0.05" in s:
            fig = px.bar(s, x="Dataset", y="Nominal_p_below_0.05", color="Nominal_p_below_0.05")
            fig.update_layout(xaxis_tickangle=-35, showlegend=False)
            st.plotly_chart(chart_layout(fig), use_container_width=True)
        st.caption("Nominal p-value counts are not equivalent to FDR-significant findings.")
    else:
        st.error(PCOS_ERROR)

elif page == "PCOS workspace":
    if not PCOS_OK:
        st.error(PCOS_ERROR)
    else:
        summary = data["summary"]
        st.markdown("### Polycystic Ovary Syndrome")
        st.write("Explore the ten GEO datasets included in the current PCOS differential-expression package.")
        ds = st.selectbox("GEO dataset", summary["Dataset"].tolist())
        row = summary.loc[summary["Dataset"] == ds].iloc[0]
        metric_row([
            ("Genes tested", f"{int(row['Genes_tested']):,}", None),
            ("FDR < 0.05", f"{int(row['FDR_below_0.05']):,}", None),
            ("Nominal p < 0.05", f"{int(row['Nominal_p_below_0.05']):,}", None),
        ])
        subset = data["deg"].loc[data["deg"]["Dataset"] == ds].copy()
        with st.expander("Dataset summary table"):
            st.dataframe(summary, use_container_width=True, hide_index=True)
        q = st.text_input("Find a gene symbol", key="pcos_gene_q")
        sig = st.selectbox("Significance filter", ["All", "Nominal p < 0.05", "FDR < 0.05"])
        if sig == "Nominal p < 0.05":
            subset = subset[pd.to_numeric(subset["P.Value"], errors="coerce") < .05]
        elif sig == "FDR < 0.05":
            subset = subset[pd.to_numeric(subset["adj.P.Val"], errors="coerce") < .05]
        if q:
            subset = subset[subset["Gene"].astype(str).str.contains(q, case=False, na=False)]
        st.caption(f"{len(subset):,} matching gene records")
        st.dataframe(subset, use_container_width=True, hide_index=True)
        st.download_button("Download filtered results", subset.to_csv(index=False).encode(), f"{ds}_filtered_DEG.csv", "text/csv")
        st.markdown("#### Volcano plot")
        plot = data["deg"].loc[data["deg"]["Dataset"] == ds].copy()
        plot["P.Value"] = pd.to_numeric(plot["P.Value"], errors="coerce")
        plot["logFC"] = pd.to_numeric(plot["logFC"], errors="coerce")
        plot = plot.dropna(subset=["P.Value", "logFC"])
        plot = plot[plot["P.Value"] > 0]
        if len(plot) > 12000:
            plot = plot.nsmallest(12000, "P.Value")
        if not plot.empty:
            plot["-log10(p)"] = -np.log10(plot["P.Value"].clip(lower=1e-300))
            plot["Evidence"] = np.where(plot["P.Value"] < .05, "Nominal p < 0.05", "Not nominally significant")
            fig = px.scatter(plot, x="logFC", y="-log10(p)", color="Evidence", hover_name="Gene", opacity=.65)
            fig.add_hline(y=-np.log10(.05), line_dash="dash")
            fig.add_vline(x=0, line_dash="dash")
            st.plotly_chart(chart_layout(fig), use_container_width=True)
        st.warning("Volcano plot uses nominal P.Value, not adjusted p-values. Interpret accordingly.")

elif page == "Endometriosis workspace":
    st.markdown("### Endometriosis evidence workspace")
    if not ENDO_OK:
        st.warning("Endometriosis handover files were not found.")
    else:
        ev, top, enrich = endo["evidence"], endo["top20"], endo["enrichment"]
        metric_row([
            ("Reliable evidence rows", f"{len(ev):,}" if ev is not None else "—", None),
            ("Prioritised candidates", f"{len(top):,}" if top is not None else "—", None),
            ("Significant enrichment rows", f"{len(enrich):,}" if enrich is not None else "—", None),
        ])
        tabs = st.tabs(["Gene evidence", "Candidate ranking", "Enrichment", "Validation"])
        with tabs[0]:
            if ev is not None:
                q = st.text_input("Search evidence gene", key="endo_q")
                view = ev.copy()
                if q and "Gene" in view:
                    view = view[view["Gene"].astype(str).str.contains(q, case=False, na=False)]
                st.dataframe(view, use_container_width=True, hide_index=True)
        with tabs[1]:
            if top is not None:
                st.dataframe(top, use_container_width=True, hide_index=True)
                if "Gene" in top:
                    st.download_button("Download candidate table", top.to_csv(index=False).encode(), "Endometriosis_candidates.csv", "text/csv")
        with tabs[2]:
            if enrich is not None:
                st.dataframe(enrich, use_container_width=True, hide_index=True)
        with tabs[3]:
            for key in ["validation", "status", "ml_f1"]:
                if endo[key] is not None:
                    st.markdown(f"**{key.replace('_', ' ').title()}**")
                    st.dataframe(endo[key], use_container_width=True, hide_index=True)
        st.warning("Endometriosis datasets include differing study designs and comparison types. Dataset support does not itself establish independent clinical validation.")

elif page == "Gene explorer":
    st.markdown("### Search gene-level evidence")
    query = st.text_input("Gene symbol", placeholder="e.g. MEGF6")
    if not query:
        st.info("Enter a gene symbol to inspect available PCOS and Endometriosis records.")
    else:
        if PCOS_OK:
            p = data["deg"].loc[data["deg"]["Gene"].astype(str).str.contains(query, case=False, na=False)]
            st.markdown("#### PCOS differential-expression records")
            st.dataframe(p, use_container_width=True, hide_index=True)
        if ENDO_OK and endo["evidence"] is not None and "Gene" in endo["evidence"]:
            e = endo["evidence"].loc[endo["evidence"]["Gene"].astype(str).str.contains(query, case=False, na=False)]
            st.markdown("#### Endometriosis cross-dataset evidence")
            st.dataframe(e, use_container_width=True, hide_index=True)

elif page == "Model evaluation":
    st.markdown("### Model comparison and validation context")
    if PCOS_OK:
        models = data["models"].copy()
        metric_map = {
            "Mean LOSO balanced accuracy": "Mean_LOSO_Balanced_Accuracy",
            "Mean LOSO ROC-AUC": "Mean_LOSO_ROC_AUC",
            "Mean LOSO accuracy": "Mean_LOSO_Accuracy",
            "Pooled balanced accuracy": "Pooled_Balanced_Accuracy",
            "Pooled ROC-AUC": "Pooled_ROC_AUC",
        }
        available = [k for k, v in metric_map.items() if v in models.columns]
        if available:
            chosen = st.selectbox("Evaluation metric", available)
            col = metric_map[chosen]
            models[col] = pd.to_numeric(models[col], errors="coerce")
            fig = px.bar(models.sort_values(col, ascending=False), x="Model", y=col, text_auto=".3f")
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(chart_layout(fig), use_container_width=True)
            st.dataframe(models.sort_values(col, ascending=False), use_container_width=True, hide_index=True)
        st.info("PCOS model metrics were reconstructed from recorded notebook outputs; they are not original exported trained model artefacts. The recovered evaluation used LOSO across five granulosa-cell datasets (52 samples: 22 controls and 30 PCOS).")
    if ENDO_OK:
        st.markdown("#### Endometriosis model/validation outputs")
        for key in ["ml_f1", "validation", "status"]:
            if endo[key] is not None:
                st.dataframe(endo[key], use_container_width=True, hide_index=True)

elif page == "Pathway explorer":
    st.markdown("### Functional enrichment")
    if PCOS_OK:
        st.markdown("#### PCOS recovered enrichment summary")
        enrich = data["enrichment"]
        st.dataframe(enrich, use_container_width=True, hide_index=True)
        if {"Database", "Significant_Term_Count"}.issubset(enrich.columns):
            fig = px.bar(enrich, x="Database", y="Significant_Term_Count", color="Gene_Set", barmode="group")
            st.plotly_chart(chart_layout(fig), use_container_width=True)
        inter = data["intersections"]
        if "Gene_Set" in inter.columns:
            sets = inter["Gene_Set"].dropna().unique().tolist()
            selected = st.selectbox("Gene set", sets)
            filtered = inter[inter["Gene_Set"] == selected]
            st.dataframe(filtered, use_container_width=True, hide_index=True)
    if ENDO_OK and endo["enrichment"] is not None:
        st.markdown("#### Endometriosis significant enrichment")
        st.dataframe(endo["enrichment"], use_container_width=True, hide_index=True)

elif page == "Cross-disease evidence":
    st.markdown("### PCOS–Endometriosis exploratory evidence overlap")
    if not (PCOS_OK and ENDO_OK and endo["evidence"] is not None and "Gene" in endo["evidence"]):
        st.warning("Both PCOS and Endometriosis evidence files are required for this comparison.")
    else:
        pcos = data["deg"].copy()
        pcos["Gene"] = clean_gene(pcos["Gene"])
        pcos["P.Value"] = pd.to_numeric(pcos["P.Value"], errors="coerce")
        pcos["logFC"] = pd.to_numeric(pcos["logFC"], errors="coerce")
        p_sig = pcos[pcos["P.Value"] < .05]
        ps = p_sig.groupby("Gene").agg(
            PCOS_Datasets_Supporting=("Dataset", "nunique"),
            PCOS_Up_Records=("logFC", lambda x: int((x > 0).sum())),
            PCOS_Down_Records=("logFC", lambda x: int((x < 0).sum())),
        ).reset_index()
        ee = endo["evidence"].copy()
        ee["Gene"] = clean_gene(ee["Gene"])
        merged = ps.merge(ee, on="Gene", how="inner")
        p_only = ps[~ps["Gene"].isin(ee["Gene"])]
        e_only = ee[~ee["Gene"].isin(ps["Gene"])]
        metric_row([
            ("PCOS nominal candidates", f"{len(ps):,}", None),
            ("Endometriosis evidence genes", f"{len(ee):,}", None),
            ("Overlapping symbols", f"{len(merged):,}", None),
        ])
        st.info("Overlap definition: PCOS genes with nominal p < 0.05 in at least one dataset intersected with the reliable Endometriosis cross-dataset evidence table. This is exploratory only, not a validated shared biomarker set.")
        t1, t2, t3 = st.tabs(["Overlap", "Disease-specific evidence", "Limitations"])
        with t1:
            st.dataframe(merged, use_container_width=True, hide_index=True)
            st.download_button("Download overlap", merged.to_csv(index=False).encode(), "Genova_exploratory_overlap.csv", "text/csv")
        with t2:
            c1, c2 = st.columns(2)
            c1.markdown("**PCOS-only nominal candidates**")
            c1.dataframe(p_only, use_container_width=True, hide_index=True)
            c2.markdown("**Endometriosis-only evidence genes**")
            c2.dataframe(e_only, use_container_width=True, hide_index=True)
        with t3:
            st.markdown("""
            - PCOS side uses nominal p < 0.05 in at least one of ten datasets; it is not restricted to FDR-significant genes.
            - Endometriosis evidence includes different comparison types and study designs.
            - Gene-symbol overlap alone does not establish a shared mechanism, causal relationship or clinically validated biomarker.
            - Directional agreement requires harmonised contrasts.
            - The recovered integration folder does not contain a completed validated PCOS–Endometriosis integration.
            """)

elif page == "Literature intelligence":
    st.markdown("### Literature intelligence")
    st.write("Search the curated paper summaries, retrieve relevant records and inspect their limitations. The initial corpus is expected at `data/literature/suhana_mams_template_15_papers.docx`.")
    if not PAPER_DOCX.exists():
        st.warning("The 15-paper Word document is not yet in the app repository.")
        st.code("data/literature/suhana_mams_template_15_papers.docx", language="text")
        st.caption("Upload the curated Word document into this folder in the Genova project and commit it to the deployment repository.")
    else:
        try:
            from docx import Document
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            @st.cache_data(show_spinner="Indexing curated literature…")
            def read_papers(path_str, mtime):
                doc = Document(path_str)
                records = []
                for table in doc.tables:
                    headers = [c.text.strip() for c in table.rows[0].cells]
                    for ridx, row in enumerate(table.rows[1:], start=1):
                        vals = [c.text.strip() for c in row.cells]
                        rec = {headers[i] if i < len(headers) else f"field_{i}": vals[i] if i < len(vals) else "" for i in range(len(vals))}
                        records.append(rec)
                if not records:
                    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
                    records = [{"Paper": f"Record {i+1}", "Summary": p} for i, p in enumerate(paras)]
                normalised = []
                for i, rec in enumerate(records):
                    title = next((v for k, v in rec.items() if "title" in k.lower()), f"Paper {i+1}")
                    text = " ".join(str(v) for v in rec.values() if v)
                    normalised.append({"id": i, "title": title, "text": text, "fields": rec})
                return normalised

            papers = read_papers(str(PAPER_DOCX), PAPER_DOCX.stat().st_mtime)
            query = st.text_input("Ask a literature question", placeholder="Which studies report shared PCOS–endometriosis genetic architecture?")
            if query:
                corpus = [p["text"] for p in papers]
                vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
                matrix = vectorizer.fit_transform(corpus + [query])
                scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
                ranked = np.argsort(scores)[::-1][:min(8, len(papers))]
                st.caption("Retrieval baseline: TF-IDF semantic-style lexical matching. XGBoost reranking activates only after a relevance-labelled training set is supplied; no synthetic labels are used.")
                labels = safe_csv(LABELS_FILE)
                xgb_ready = False
                if labels is not None and {"query", "paper_id", "relevance"}.issubset(labels.columns) and len(labels) >= 20:
                    try:
                        from xgboost import XGBRanker
                        # Feature set for each query-paper judgment: lexical similarity and text-length signals.
                        feats, groups, y = [], [], []
                        for qtext, group in labels.groupby("query", sort=False):
                            qv = vectorizer.transform([qtext])
                            ids, rels = [], []
                            for _, lab in group.iterrows():
                                pid = int(lab["paper_id"])
                                if 0 <= pid < len(papers):
                                    sim = float(cosine_similarity(qv, matrix[pid]).ravel()[0])
                                    feats.append([sim, len(papers[pid]["text"]), len(str(qtext))])
                                    rels.append(float(lab["relevance"]))
                            if rels:
                                groups.append(len(rels))
                                y.extend(rels)
                        if len(feats) >= 20 and len(set(y)) > 1:
                            ranker = XGBRanker(
                                objective="rank:pairwise", n_estimators=100, max_depth=3,
                                learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                                random_state=42, n_jobs=2
                            )
                            ranker.fit(np.asarray(feats), np.asarray(y), group=groups, verbose=False)
                            qv = vectorizer.transform([query])
                            xfeatures = np.asarray([
                                [float(cosine_similarity(qv, matrix[i]).ravel()[0]), len(papers[i]["text"]), len(query)]
                                for i in range(len(papers))
                            ])
                            scores = ranker.predict(xfeatures)
                            ranked = np.argsort(scores)[::-1][:min(8, len(papers))]
                            xgb_ready = True
                    except Exception as xerr:
                        st.caption(f"XGBoost reranker not active: {xerr}")
                if xgb_ready:
                    st.success("XGBoost pairwise reranking active using saved relevance judgments.")
                for rank, idx in enumerate(ranked, start=1):
                    paper = papers[int(idx)]
                    with st.expander(f"{rank}. {paper['title']} · score {scores[idx]:.3f}", expanded=(rank == 1)):
                        for k, v in paper["fields"].items():
                            if str(v).strip():
                                st.markdown(f"**{k}**")
                                st.write(v)
                        st.caption(f"Paper record ID: {idx}")
                st.divider()
                st.markdown("#### Relevance feedback")
                st.caption("Use this to build a genuine labelled dataset for training and evaluating the XGBoost reranker.")
                with st.form("relevance_feedback"):
                    chosen_id = st.selectbox("Paper to judge", list(range(len(papers))), format_func=lambda i: papers[i]["title"])
                    relevance = st.slider("Relevance to this query (0 = irrelevant, 3 = highly relevant)", 0, 3, 2)
                    submitted = st.form_submit_button("Save relevance judgment")
                if submitted:
                    LABELS_FILE.parent.mkdir(parents=True, exist_ok=True)
                    new = pd.DataFrame([{"query": query, "paper_id": chosen_id, "relevance": relevance}])
                    old = safe_csv(LABELS_FILE)
                    pd.concat([old, new], ignore_index=True).to_csv(LABELS_FILE, index=False) if old is not None else new.to_csv(LABELS_FILE, index=False)
                    st.success("Judgment saved locally. Commit the updated relevance_labels.csv to preserve it across deployments.")
            else:
                st.info(f"{len(papers)} paper records loaded. Enter a question to search the corpus.")
        except Exception as exc:
            st.error(f"Could not index the Word document: {exc}")
            st.info("Check that python-docx is installed and the uploaded document is a valid .docx file.")

elif page == "Data & methods":
    st.markdown("### Provenance, validation and project status")
    st.markdown("#### Data availability")
    st.write(f"Project data directory: `{DATA_ROOT}`")
    st.write(f"PCOS core files: {'available' if PCOS_OK else 'not fully available'}")
    st.write(f"Endometriosis handover: {'partially/fully available' if ENDO_OK else 'not detected'}")
    st.write("Uterine Fibroids: pending; no Fibroids data folder was present in the inspected project inventory.")
    st.markdown("#### Important methodological notes")
    st.markdown("""
    - PCOS model performance tables were reconstructed from recorded notebook outputs, not exported fitted model objects.
    - PCOS volcano plots display nominal p-values unless explicitly stated otherwise.
    - The PCOS–Endometriosis overlap is exploratory and uses nominal PCOS evidence.
    - Endometriosis datasets have heterogeneous study designs and validation constraints.
    - Literature summaries are secondary structured records, not full-text articles.
    - XGBoost reranking is not presented as trained until sufficient query–paper relevance labels are available.
    """)
    st.markdown("#### Current folder structure expected")
    st.code("""Genova/
├── app.py
├── requirements.txt
├── data/
│   ├── PCOS_Handover_Package/
│   ├── Endometriosis_Handover/
│   └── literature/
│       └── suhana_mams_template_15_papers.docx
└── README.md""", language="text")

st.sidebar.divider()
st.sidebar.caption("GENOVA · Research prototype")
st.sidebar.caption("Evidence-aware · Not a clinical decision tool")
