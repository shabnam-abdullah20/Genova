from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json, re

st.set_page_config(
    page_title="PCOS–Endometriosis Research Analytics",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- DESIGN ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:Inter,system-ui,sans-serif;}
.stApp {background:#eef2f7;}
header[data-testid="stHeader"] {background:#0b2b5c;}
.block-container {padding:1.5rem 2rem 3rem;max-width:1600px;}
section[data-testid="stSidebar"] {background:#12356b;}
section[data-testid="stSidebar"] * {color:#e2eaf7;}
section[data-testid="stSidebar"] .stRadio label {font-weight:600;}
.hero {
 background:linear-gradient(110deg,#0b2b5c,#1e4fa3);
 color:white;padding:24px 30px;border-radius:14px;margin-bottom:22px;
 box-shadow:0 5px 18px #0b2b5c20;
}
.hero h1 {font-size:25px;font-weight:800;margin:0;letter-spacing:-.6px;color:white;}
.hero p {color:#dbeafe;margin:7px 0 0;font-size:13px;}
.section-title {font-size:23px;font-weight:800;color:#0f172a;margin-bottom:2px;}
.section-sub {color:#64748b;font-size:13px;margin-bottom:20px;}
.metric {
 background:white;border:1px solid #e2e8f0;border-radius:12px;
 padding:18px 18px 15px;box-shadow:0 2px 8px #0f172a08;min-height:105px;
}
.metric .value {font-size:29px;font-weight:800;color:#1e4fa3;font-variant-numeric:tabular-nums;}
.metric .label {font-size:11px;color:#64748b;font-weight:600;text-transform:uppercase;letter-spacing:.5px;}
.panel {
 background:white;border:1px solid #e2e8f0;border-radius:12px;
 padding:18px 20px;margin-bottom:16px;box-shadow:0 2px 8px #0f172a08;
}
.panel h3 {font-size:15px;color:#0f172a;font-weight:700;margin:0 0 12px;}
.small-note {font-size:11px;color:#64748b;}
div[data-testid="stDataFrame"] {border:1px solid #e2e8f0;border-radius:8px;}
.stButton button,.stDownloadButton button {
 background:#1e4fa3;color:white;border:0;border-radius:7px;font-weight:600;
}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ---------- DATA DISCOVERY ----------
BASE = Path(__file__).resolve().parent
ROOT = BASE / "data"
if not ROOT.exists():
    ROOT = BASE

def read_csv(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        try:
            return pd.read_csv(path, encoding="latin1", low_memory=False)
        except Exception:
            return None

all_files = list(ROOT.rglob("*.csv")) if ROOT.exists() else []
DATA = {}
for f in all_files:
    df = read_csv(f)
    if df is not None and not df.empty:
        DATA[f.stem.lower()] = {"df":df, "path":f}

def find_data(*terms):
    matches = []
    for key, item in DATA.items():
        if all(any(t in key for t in group) for group in terms):
            matches.append(item["df"])
    return matches[0] if matches else pd.DataFrame()

def choose(*terms):
    for key,item in DATA.items():
        if any(t in key for t in terms):
            return item["df"]
    return pd.DataFrame()

def col(df, *names):
    lookup = {str(c).lower().replace("_"," ").strip():c for c in df.columns}
    for name in names:
        n=name.lower().replace("_"," ").strip()
        if n in lookup: return lookup[n]
    for name in names:
        n=name.lower().replace("_"," ").strip()
        for k,v in lookup.items():
            if n in k: return v
    return None

def unique_genes(df):
    c=col(df,"Gene","Genes","gene symbol","symbol")
    if c is None: return 0
    vals=df[c].dropna().astype(str).str.strip()
    return vals[vals.ne("")].nunique()

def first_numeric(df,*names):
    c=col(df,*names)
    if c is None:return None
    return pd.to_numeric(df[c],errors="coerce")

def card(label,value):
    st.markdown(f'<div class="metric"><div class="label">{label}</div><div class="value">{value}</div></div>',unsafe_allow_html=True)

def panel_title(title,subtitle=None):
    st.markdown(f'<div class="section-title">{title}</div>',unsafe_allow_html=True)
    if subtitle: st.markdown(f'<div class="section-sub">{subtitle}</div>',unsafe_allow_html=True)

def show_table(df, height=380):
    if df is None or df.empty:
        st.info("No matching records were found in the available project files.")
    else:
        st.dataframe(df, use_container_width=True, height=height, hide_index=True)
        st.download_button("⬇ Download CSV",df.to_csv(index=False).encode("utf-8"),
                           file_name="research_data.csv",mime="text/csv")

def chart_bar(df, label_col, value_col, title, horizontal=True):
    if df.empty or not label_col or not value_col: return
    temp=df[[label_col,value_col]].copy()
    temp[value_col]=pd.to_numeric(temp[value_col],errors="coerce")
    temp=temp.dropna().head(15)
    if temp.empty:return
    fig=(px.bar(temp,x=value_col,y=label_col,orientation="h",title=title,
                color_discrete_sequence=["#2563eb"]) if horizontal
         else px.bar(temp,x=label_col,y=value_col,title=title,
                     color_discrete_sequence=["#2563eb"]))
    fig.update_layout(template="plotly_white",height=360,margin=dict(l=10,r=10,t=45,b=10),
                      font=dict(family="Inter",size=11,color="#475569"))
    if horizontal: fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig,use_container_width=True)

# Identify likely project outputs by filenames
common = choose("common_gene_evidence")
priority = choose("gene_prioritization","candidate_ranking","top_candidates")
interpret = choose("gene_interpretation","biological_interpretation")
pathways = choose("pathway_enrichment","significant_enrichment")
mechanisms = choose("mechanism_categories")
literature = choose("literature_evidence")
pcos = choose("pcos_deg_master","pcos_deg_summary")
endo = choose("gene_evidence_by_dataset_all","endometriosis_complete_gene_evidence","cross_dataset_gene_evidence")
summary = {}
for key,item in DATA.items():
    if "dashboard_summary" in key:
        try:
            summary=json.loads(item["path"].read_text(encoding="utf-8"))
        except Exception: pass

# ---------- GLOBAL HEADER ----------
st.markdown("""
<div class="hero">
<h1>🧬 ML-Based Common Gene Prioritization of PCOS and Endometriosis</h1>
<p>PCOS–Endometriosis Analyzer &nbsp; | &nbsp; Research Analytics Dashboard</p>
</div>
""",unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧬 PCOS–Endometriosis")
    st.caption("RESEARCH ANALYTICS")
    page=st.radio("NAVIGATION",[
        "1  Overview","2  Gene Explorer","3  Gene Prioritization",
        "4  Disease Comparison","5  Biological Pathways","6  Literature Evidence"
    ],label_visibility="visible")
    st.divider()
    st.caption("ABOUT")
    st.write("Computational research dashboard")
    st.caption(f"{len(DATA)} CSV datasets detected")

# ---------- 1 OVERVIEW ----------
if page.startswith("1"):
    panel_title("Overview Dashboard","Key insights into shared and distinct genetic mechanisms")
    common_n=unique_genes(common)
    priority_n=unique_genes(priority)
    pathway_n=len(pathways) if not pathways.empty else 0
    literature_n=len(literature) if not literature.empty else 0
    k=st.columns(4)
    vals=[
        ("Common genes",f"{common_n:,}" if common_n else "Not available"),
        ("Prioritized genes",f"{priority_n:,}" if priority_n else "Not available"),
        ("Pathway records",f"{pathway_n:,}" if pathway_n else "Not available"),
        ("Literature records",f"{literature_n:,}" if literature_n else "Not available")
    ]
    for c,(a,b) in zip(k,vals):
        with c: card(a,b)
    st.write("")
    left,right=st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("#### Shared gene evidence")
            if not common.empty:
                gc=col(common,"Gene","Genes")
                if gc:
                    st.metric("Unique genes in integration file",f"{unique_genes(common):,}")
                    st.caption("Count calculated from the loaded integration evidence.")
                show_table(common.head(12),260)
            else: st.warning("The dedicated common-gene evidence CSV was not detected.")
    with right:
        with st.container(border=True):
            st.markdown("#### Candidate prioritization")
            if not priority.empty:
                gene=col(priority,"Gene")
                score=col(priority,"Priority Score","Candidate Priority Score","Score")
                if gene and score:
                    chart_bar(priority,gene,score,"Candidate priority scores")
                show_table(priority.head(10),260)
            else: st.info("No prioritization table detected.")
    st.markdown("#### Research highlights")
    a,b,c=st.columns(3)
    with a:
        st.markdown('<div class="panel"><h3>PCOS analysis</h3><p>Cross-dataset differential expression and candidate evidence.</p></div>',unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><h3>Endometriosis analysis</h3><p>Replicated gene evidence and disease-specific signals.</p></div>',unsafe_allow_html=True)
    with c:
        st.markdown('<div class="panel"><h3>Integrated analysis</h3><p>Shared genetic evidence and computational prioritization.</p></div>',unsafe_allow_html=True)

# ---------- 2 GENE EXPLORER ----------
elif page.startswith("2"):
    panel_title("Gene Explorer","Search, visualize and inspect genes across the available research outputs")
    query=st.text_input("Search gene symbol",placeholder="e.g. ESR1, PTGS2, ALDH6A1")
    frames=[d for d in [common,priority,interpret,pcos,endo] if not d.empty]
    if query:
        found=[]
        for df in frames:
            g=col(df,"Gene","Genes","Gene Symbol")
            if g:
                mask=df[g].astype(str).str.contains(query,case=False,na=False)
                if mask.any(): found.append(df[mask])
        if found:
            st.success(f"Found records matching {query}")
            for i,df in enumerate(found):
                st.markdown(f"**Evidence source {i+1}**")
                show_table(df.head(100),300)
        else: st.warning("No matching gene was found in the loaded files.")
    else:
        st.info("Enter a gene symbol to retrieve matching records across the project datasets.")
        if not common.empty: show_table(common.head(20))

# ---------- 3 PRIORITIZATION ----------
elif page.startswith("3"):
    panel_title("Gene Prioritization","Rank and explore candidate genes using the project's computed evidence")
    if priority.empty:
        st.warning("A gene prioritization CSV was not identified. Available files are listed under Data inventory.")
    else:
        gene=col(priority,"Gene","Genes","Gene Symbol")
        score=col(priority,"Priority Score","Candidate Priority Score","Score")
        n=st.selectbox("Show candidates",[20,50,100,250],index=0)
        ranked=priority.copy()
        if score:
            ranked[score]=pd.to_numeric(ranked[score],errors="coerce")
            ranked=ranked.sort_values(score,ascending=False)
        st.markdown("#### Candidate priority score")
        if gene and score: chart_bar(ranked.head(n),gene,score,"Highest ranked candidates")
        st.markdown(f"#### Top {n} candidate genes")
        show_table(ranked.head(n),520)

# ---------- 4 DISEASE COMPARISON ----------
elif page.startswith("4"):
    panel_title("Disease Comparison","Explore PCOS and Endometriosis gene evidence and expression patterns")
    a,b=st.columns(2)
    with a:
        st.markdown('<div class="panel"><h3>PCOS</h3><p>Dataset-level differential expression and candidate evidence.</p></div>',unsafe_allow_html=True)
        if not pcos.empty: st.metric("PCOS DEG records",f"{len(pcos):,}")
        else: st.info("PCOS master DEG file not detected by filename.")
    with b:
        st.markdown('<div class="panel"><h3>Endometriosis</h3><p>Cross-dataset evidence and direction consistency.</p></div>',unsafe_allow_html=True)
        if not endo.empty: st.metric("Endometriosis evidence records",f"{len(endo):,}")
        else: st.info("Endometriosis evidence file not detected by filename.")
    st.markdown("#### Shared gene evidence")
    if not common.empty: show_table(common.head(100),440)
    else: st.warning("No dedicated common-gene evidence table was detected.")

# ---------- 5 PATHWAYS ----------
elif page.startswith("5"):
    panel_title("Biological Pathways","Explore enriched pathways, mechanism categories and biological interpretation")
    l,r=st.columns([1.25,1])
    with l:
        st.markdown("#### Pathway enrichment analysis")
        if not pathways.empty:
            term=col(pathways,"Term","Pathway","Description","Name")
            pval=col(pathways,"Adjusted P-value","Adjusted P Value","FDR","padj")
            if term and pval:
                tmp=pathways.copy()
                tmp[pval]=pd.to_numeric(tmp[pval],errors="coerce")
                tmp=tmp.sort_values(pval)
                chart_bar(tmp,term,pval,"Adjusted p-values (lower is more significant)")
            show_table(pathways.head(30),350)
        else: st.warning("Pathway enrichment output not detected.")
    with r:
        st.markdown("#### Mechanism categories")
        if not mechanisms.empty: show_table(mechanisms,300)
        else: st.info("Mechanism category file not detected.")
        st.markdown("#### Biological interpretation")
        if not interpret.empty: show_table(interpret.head(30),350)
        else: st.info("Gene interpretation file not detected. Interpretation will not be fabricated.")

# ---------- 6 LITERATURE ----------
elif page.startswith("6"):
    panel_title("Literature Evidence","Explore supporting research and gene-related literature")
    if literature.empty:
        st.warning("The dedicated literature evidence CSV was not detected.")
        st.caption("Existing project literature files may be stored in document formats rather than CSV.")
    else:
        q=st.text_input("Search articles or genes",placeholder="e.g. ESR1, PCOS, DOI")
        filtered=literature.copy()
        if q:
            mask=filtered.astype(str).apply(lambda x:x.str.contains(q,case=False,na=False)).any(axis=1)
            filtered=filtered[mask]
        show_table(filtered,560)

# ---------- DATA PROVENANCE ----------
with st.expander("Data inventory & provenance"):
    st.caption("Files loaded from the existing project data folder. Values above are calculated from these files.")
    inventory=[]
    for key,item in DATA.items():
        df=item["df"]
        inventory.append({"File":item["path"].name,"Rows":len(df),
                          "Columns":len(df.columns),"Source":str(item["path"])})
    if inventory: st.dataframe(pd.DataFrame(inventory),use_container_width=True,hide_index=True)
    else: st.error(f"No CSV files loaded. Data folder searched: {ROOT}")
    st.caption("Computational prioritization is not clinical validation. Missing fields or datasets are not replaced with invented values.")
