
import os, re, json, glob, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from xgboost import XGBRanker
except Exception:
    XGBRanker = None

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LIT = DATA / "literature"
st.set_page_config(page_title="GENOVA | Research Intelligence", page_icon="◈",
                   layout="wide", initial_sidebar_state="expanded")

# ---------- DESIGN SYSTEM ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
:root{--paper:#f5f3ec;--card:#fffefa;--ink:#202b25;--muted:#788178;--sage:#718575;--deep:#263d32;--line:#e3e5dc;--wine:#854d59}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:var(--paper)}
[data-testid="stSidebar"]{background:#263d32}
[data-testid="stSidebar"] *{color:#f5f3ec!important}
h1,h2,h3{font-family:'Playfair Display',serif!important;color:var(--deep)}
h1{font-size:2.7rem!important;letter-spacing:-1px}
h2{font-size:1.8rem!important}
p,.stMarkdown{line-height:1.65}
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);padding:18px;border-radius:12px}
[data-testid="stMetricValue"]{color:var(--deep)}
div[data-testid="stVerticalBlockBorderWrapper"]{background:var(--card);border-color:var(--line);border-radius:13px}
.stButton>button{background:var(--deep);color:white;border:0;border-radius:8px;padding:.55rem 1rem}
.stButton>button:hover{background:#476653;color:white}
hr{border-color:var(--line)}
.smallcap{font-family:'DM Mono';font-size:.72rem;letter-spacing:2px;color:var(--sage);text-transform:uppercase}
.hero{padding:30px 32px;background:#263d32;color:#f6f3e9;border-radius:16px;margin:8px 0 22px}
.hero h1{color:#f6f3e9!important;margin-bottom:4px}
.hero p{color:#d8e0d5;margin:0}
.kicker{font-family:'DM Mono';font-size:11px;letter-spacing:2px;color:#a9bda9}
.panel{padding:20px;background:#fffefa;border:1px solid #e3e5dc;border-radius:12px;margin:8px 0}
.tag{display:inline-block;background:#e8eee6;color:#34533f;padding:4px 9px;border-radius:20px;font-size:12px;margin:2px}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:10px}
</style>
""", unsafe_allow_html=True)

# ---------- DATA DISCOVERY ----------
@st.cache_data(show_spinner=False)
def inventory():
    files = [p for p in DATA.rglob("*") if p.is_file()]
    return pd.DataFrame([{"file":p.name,"folder":str(p.parent.relative_to(DATA)),
                          "size_mb":round(p.stat().st_size/1048576,2),
                          "extension":p.suffix.lower()} for p in files])

@st.cache_data(show_spinner=False)
def load_csvs():
    out=[]
    for p in DATA.rglob("*.csv"):
        try:
            if p.stat().st_size > 35_000_000: continue
            df=pd.read_csv(p,low_memory=False)
            out.append((p,df))
        except Exception:
            pass
    return out

@st.cache_data(show_spinner=False)
def load_papers():
    """Load one record per paper row where possible; retain a robust text fallback."""
    papers = []
    for path in sorted(LIT.glob("*.docx")):
        try:
            doc = Document(path)
            # The curated collection is table-based: each non-header row is a paper.
            for table in doc.tables:
                for row_index, row in enumerate(table.rows):
                    cells = [re.sub(r"\s+", " ", c.text).strip() for c in row.cells]
                    cells = [c for c in cells if c]
                    if not cells:
                        continue
                    joined = "\n".join(cells).strip()
                    if row_index == 0 and re.search(r"\b(title|author|year|abstract|paper)\b", joined, re.I):
                        continue
                    if len(joined) < 80:
                        continue
                    title = cells[0][:220]
                    body = joined
                    # If the first cell is a serial number, use the next cell as title.
                    if re.fullmatch(r"(?:paper\s*)?\d{1,2}[.)]?", title, re.I) and len(cells) > 1:
                        title = cells[1][:220]
                    papers.append({
                        "id": f"{path.stem}-table-{len(papers)+1}",
                        "title": title,
                        "text": body[:12000],
                        "source": path.name
                    })

            # Fallback for documents whose content is not stored in useful tables.
            if not papers:
                paragraphs = [x.text.strip() for x in doc.paragraphs if x.text.strip()]
                raw = "\n".join(paragraphs)
                chunks = re.split(r"(?m)(?=^(?:Paper\s*)?\d{1,2}\s*[:.)-])", raw)
                chunks = [c.strip() for c in chunks if len(c.strip()) > 100]
                if len(chunks) <= 1 and len(raw) > 100:
                    chunks = [raw[i:i+4500] for i in range(0, len(raw), 4000) if len(raw[i:i+4000]) > 100]
                for chunk in chunks:
                    title = next((line.strip() for line in chunk.splitlines() if len(line.strip()) > 8), path.stem)
                    papers.append({
                        "id": f"{path.stem}-text-{len(papers)+1}",
                        "title": title[:220],
                        "text": chunk[:12000],
                        "source": path.name
                    })
        except Exception as exc:
            st.warning(f"Could not read literature document {path.name}: {exc}")
    # De-duplicate repeated table rows caused by merged Word cells.
    unique, seen = [], set()
    for paper in papers:
        key = re.sub(r"\W+", "", paper["text"].lower())[:500]
        if key and key not in seen:
            seen.add(key)
            unique.append(paper)
    return unique

FILES=inventory()
CSV_DATA=load_csvs()
PAPERS=load_papers()

# Public interface scope: PCOS and Endometriosis only.
# Source files remain untouched.
if not FILES.empty:
    _file_text=FILES.astype(str).agg(" ".join,axis=1)
    FILES=FILES.loc[
        ~_file_text.str.contains(
            r"uterine|fibroid",
            case=False,
            na=False
        )
    ].reset_index(drop=True)

CSV_DATA=[
    (p,df) for p,df in CSV_DATA
    if not re.search(
        r"uterine|fibroid",
        str(p),
        re.I
    )
]

PAPERS=[
    p for p in PAPERS
    if not re.search(
        r"uterine|fibroid",
        str(p.get("title",""))+" "+
        str(p.get("text",""))+" "+
        str(p.get("source","")),
        re.I
    )
]


# ---------- LITERATURE RETRIEVAL ----------
@st.cache_resource(show_spinner=False)
def paper_index(texts):
    vec=TfidfVectorizer(stop_words="english",ngram_range=(1,2),max_features=25000)
    mat=vec.fit_transform(texts) if texts else None
    return vec,mat

def _retrieve_tfidf(query,k=None):
    if not PAPERS: return []
    texts=[p["title"]+" "+p["text"] for p in PAPERS]
    try:
        vec,mat=paper_index(tuple(texts))
        q=vec.transform([query])
        scores=cosine_similarity(q,mat).ravel()
    except ValueError:
        return []
    order=np.argsort(scores)[::-1]
    results=[(PAPERS[i],float(scores[i])) for i in order if scores[i]>0]
    return results if k is None else results[:k]

def retrieve(query,k=5):
    results=_retrieve_tfidf(query)
    if not results:
        return []

    model_path=LIT/"xgboost_reranker.joblib"

    if model_path.exists() and XGBRanker is not None:
        try:
            import joblib
            model=joblib.load(model_path)

            features=np.asarray(
                [[score,len(p["text"])] for p,score in results],
                dtype=float
            )

            predictions=model.predict(features)

            ranked=sorted(
                zip(results,predictions),
                key=lambda item:float(item[1]),
                reverse=True
            )

            return [
                (item[0][0],float(item[1]))
                for item in ranked[:k]
            ]

        except Exception as e:
            st.warning(
                f"XGBoost unavailable; using TF-IDF ranking. Details: {e}"
            )

    return results[:k]

def feedback_path():
    return LIT/"relevance_labels.csv"

def save_feedback(query,paper_id,relevance):
    path=feedback_path()
    row=pd.DataFrame([{"query":query,"paper_id":paper_id,"relevance":int(relevance)}])
    old=pd.read_csv(path) if path.exists() else pd.DataFrame(columns=row.columns)
    pd.concat([old,row],ignore_index=True).drop_duplicates(
        ["query","paper_id"],keep="last").to_csv(path,index=False)

def train_ranker():
    path=feedback_path()
    if XGBRanker is None or not path.exists(): return None,"XGBoost or labels unavailable."
    labels=pd.read_csv(path)
    required={"query","paper_id","relevance"}
    if not required.issubset(labels.columns): return None,"Label file has an invalid schema."
    if len(labels)<20 or labels.relevance.nunique()<2:
        return None,"Need at least 20 relevance judgements and more than one relevance level."
    # Build query-paper features from retrieval score and text similarity.
    rows=[]
    for q,g in labels.groupby("query",sort=False):
        retrieved=_retrieve_tfidf(q)
        scores={p["id"]:s for p,s in retrieved}
        for _,r in g.iterrows():
            paper=next((p for p in PAPERS if p["id"]==r.paper_id),None)
            if paper:
                rows.append({"query":q,"paper_id":r.paper_id,
                             "retrieval_score":scores.get(r.paper_id,0),
                             "text_length":len(paper["text"]),
                             "relevance":int(r.relevance)})
    d=pd.DataFrame(rows)
    if len(d)<20: return None,"Not enough matched paper judgements."
    X=d[["retrieval_score","text_length"]].to_numpy()
    y=d.relevance.to_numpy()
    groups=d.groupby("query",sort=False).size().tolist()
    if len(groups)<2: return None,"Need judgements for at least two distinct queries."
    model=XGBRanker(objective="rank:pairwise",n_estimators=80,max_depth=3,
                    learning_rate=.05,subsample=.85,colsample_bytree=.85,
                    random_state=42)
    model.fit(X,y,group=groups,verbose=False)
    return model,f"Trained on {len(d)} labelled query-paper pairs across {len(groups)} queries."

def _sentences(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if len(s.strip()) > 35]

def generate_answer(query, results):
    """Build a transparent extractive answer from retrieved paper summaries."""
    if not results:
        return ("**Insufficient evidence in the indexed collection.** "
                "Try a more specific gene, pathway, disease or mechanism term.")

    query_terms = set(re.findall(r"[A-Za-z0-9-]{3,}", query.lower()))
    candidates = []
    for paper, retrieval_score in results:
        for sentence in _sentences(paper["text"]):
            terms = set(re.findall(r"[A-Za-z0-9-]{3,}", sentence.lower()))
            overlap = len(query_terms & terms) / max(1, len(query_terms))
            score = 0.7 * float(retrieval_score) + 0.3 * overlap
            if score > 0:
                candidates.append((score, sentence, paper, float(retrieval_score)))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected, used = [], set()
    for score, sentence, paper, retrieval_score in candidates:
        key = re.sub(r"\W+", "", sentence.lower())
        if key in used:
            continue
        used.add(key)
        selected.append((sentence, paper, retrieval_score))
        if len(selected) >= 6:
            break

    if not selected:
        return ("**Insufficient directly matching evidence.** The collection returned "
                "related summaries, but no extractable passage matched the question closely enough.")

    lines = [
        "**Evidence-based synthesis (extractive; no external language model used)**",
        "",
        "The passages below are selected from the retrieved paper summaries. "
        "They are not full-text articles, and this synthesis does not establish causality."
    ]
    for i, (sentence, paper, score) in enumerate(selected, 1):
        lines.append(f"- {sentence} **[{i}]**")
    lines.extend(["", "**Sources**"])
    for i, (_, paper, _) in enumerate(selected, 1):
        lines.append(f"[{i}] {paper['title']} — *{paper['source']}*")
    lines.extend([
        "",
        "_Interpretation limit: treat these as literature leads. Verify each claim against "
        "the original publication before using it as a scientific conclusion._"
    ])
    return "\n".join(lines)

def render_dataset_visuals(label, datasets):
    """Create data-driven charts only when suitable columns exist."""
    st.subheader(f"{label} data visualisations")
    if not datasets:
        st.info("No matching CSV datasets are available for visualisation.")
        return
    plotted = 0
    for path, frame in datasets[:8]:
        if frame.empty or len(frame.columns) == 0:
            continue
        with st.expander(f"{path.name} · visual summary", expanded=(plotted == 0)):
            numeric = frame.select_dtypes(include=np.number).columns.tolist()
            categorical = [c for c in frame.columns if c not in numeric and frame[c].nunique(dropna=True) <= 25]
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", f"{len(frame):,}")
            c2.metric("Columns", len(frame.columns))
            c3.metric("Numeric fields", len(numeric))
            if numeric:
                metric_col = st.selectbox(
                    f"Numeric field · {path.name}", numeric,
                    key=f"metric_{str(path)}"
                )
                values = pd.to_numeric(frame[metric_col], errors="coerce").dropna()
                if len(values):
                    hist = pd.DataFrame({metric_col: values})
                    fig = px.histogram(hist, x=metric_col, nbins=30,
                                       title=f"Distribution of {metric_col}")
                    fig.update_layout(template="plotly_white", height=340)
                    st.plotly_chart(fig, use_container_width=True)
            if categorical:
                cat_col = categorical[0]
                counts = frame[cat_col].astype(str).value_counts().head(15).rename_axis(cat_col).reset_index(name="records")
                fig = px.bar(counts, x=cat_col, y="records",
                             title=f"Records by {cat_col}")
                fig.update_layout(template="plotly_white", height=340, xaxis_tickangle=-35)
                st.plotly_chart(fig, use_container_width=True)
            if len(numeric) >= 2:
                xcol, ycol = numeric[:2]
                scatter = frame[[xcol, ycol]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(scatter) > 2:
                    fig = px.scatter(scatter, x=xcol, y=ycol,
                                     title=f"{ycol} vs {xcol}", opacity=0.65)
                    fig.update_layout(template="plotly_white", height=360)
                    st.plotly_chart(fig, use_container_width=True)
            plotted += 1
    if plotted == 0:
        st.info("The matching files did not contain chartable tabular data.")


def render_project_figures(label, disease_terms):
    st.subheader(f"{label} saved research figures")
    image_exts = {".png", ".jpg", ".jpeg", ".webp"}
    candidates = []
    for path in DATA.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in image_exts:
            continue
        searchable = str(path.relative_to(DATA)).lower()
        if any(term in searchable for term in disease_terms) and not re.search(r"uterine|fibroid", searchable):
            candidates.append(path)
    if not candidates:
        st.caption("No saved image figures with a matching disease label were found.")
        return
    candidates = sorted(candidates)[:30]
    for start_idx in range(0, len(candidates), 2):
        cols = st.columns(2)
        for col, path in zip(cols, candidates[start_idx:start_idx+2]):
            with col:
                st.image(str(path), caption=path.name, use_container_width=True)

# ---------- NAVIGATION ----------
with st.sidebar:
    st.markdown("## ◈ GENOVA")
    st.caption("RESEARCH, MADE UNDERSTANDABLE")
    st.divider()
    page_labels = {
        "Research overview": "Home",
        "PCOS workspace": "Explore PCOS",
        "Endometriosis workspace": "Explore Endometriosis",
        "Gene & evidence explorer": "Shared genes & evidence",
        "Model evaluation": "Model results",
        "Literature intelligence": "Research library",
        "Data provenance": "About the data",
        "Settings": "Methods & limitations"
    }
    page = st.radio(
        "EXPLORE GENOVA",
        list(page_labels.keys()),
        format_func=lambda item: page_labels[item],
        label_visibility="visible"
    )
    st.divider()
    st.caption("A research resource about PCOS and Endometriosis")

def hero(eyebrow,title,subtitle):
    st.markdown(f'<div class="hero"><div class="kicker">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)

def section_csv(disease_terms):
    selected=[]
    for p,df in CSV_DATA:
        label=(p.name+" "+str(p.parent)).lower()
        if any(t in label for t in disease_terms):
            selected.append((p,df))
    return selected

if page=="Research overview":
    hero(
        "WELCOME TO GENOVA",
        "Making genetic research easier to explore.",
        "A guided look at research into PCOS and Endometriosis — what scientists study, "
        "what the data may suggest, and what still needs investigation."
    )

    st.markdown("### Start exploring")
    left, right = st.columns(2)

    with left:
        st.markdown(
            '<div class="panel"><div class="smallcap">01 · PCOS</div>'
            '<h3>Polycystic Ovary Syndrome</h3>'
            '<p>Explore available research data, visualisations and genetic evidence related to PCOS.</p>'
            '<span class="tag">Choose Explore PCOS in the sidebar</span></div>',
            unsafe_allow_html=True
        )

    with right:
        st.markdown(
            '<div class="panel"><div class="smallcap">02 · ENDOMETRIOSIS</div>'
            '<h3>Endometriosis</h3>'
            '<p>Explore datasets, gene-level evidence and scientific literature related to Endometriosis.</p>'
            '<span class="tag">Choose Explore Endometriosis in the sidebar</span></div>',
            unsafe_allow_html=True
        )

    st.markdown("### Explore Genova")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Research findings**\n\nBrowse available data and visualisations.")
    c2.markdown("**Shared gene evidence**\n\nExplore gene records and comparisons.")
    c3.markdown("**Research library**\n\nRead scientific summaries and technical results.")

    st.info(
        "Genova is a research and educational resource, not a diagnostic tool. "
        "Exploratory gene overlaps are not confirmed biomarkers, and findings require validation."
    )

    with st.expander("What is Genova?"):
        st.write(
            "Genova brings together selected PCOS and Endometriosis research outputs, "
            "visualisations and literature summaries in one place. It is designed to "
            "make research easier to explore without replacing scientific or medical advice."
        )

    with st.expander("Technical project overview"):
        a, b, c = st.columns(3)
        a.metric("Project files", len(FILES))
        b.metric("CSV datasets", len(CSV_DATA))
        c.metric("Paper-summary records", len(PAPERS))
        st.caption("These are indexed file and record counts, not patient or validated biomarker counts.")


elif page in ["PCOS workspace","Endometriosis workspace"]:
    disease=page.split()[0].lower()

    hero(
        "DISEASE WORKSPACE",
        page,
        "Dataset evidence, candidate genes and analysis outputs."
    )

    terms=["pcos"] if disease=="pcos" else ["endometriosis","endo"]
    matches=section_csv(terms)

    st.metric("Matching CSV files",len(matches))
    render_dataset_visuals(page.split()[0], matches)
    render_project_figures(page.split()[0], terms)

    if not matches:
        st.warning(
            "No matching CSV files found by filename. Review Data provenance."
        )

    for p,df in matches[:20]:
        with st.expander(
            f"{p.name}  ·  {len(df):,} rows × {len(df.columns)} columns"
        ):
            st.caption(str(p.relative_to(ROOT)))
            st.dataframe(df.head(100),use_container_width=True)
            st.download_button(
                "Download this table",
                df.to_csv(index=False),
                file_name=p.name,
                mime="text/csv",
                key=str(p)
            )

elif page=="Gene & evidence explorer":
    hero("GENE INTELLIGENCE","Explore the evidence.","Search gene symbols or inspect candidate and cross-dataset evidence tables.")
    query=st.text_input("Gene symbol or keyword",placeholder="e.g. SYNE2, BNIP3, shared genes")
    candidates=[]
    for p,df in CSV_DATA:
        gene_cols=[c for c in df.columns if any(x in c.lower() for x in ["gene","symbol"])]
        if gene_cols:
            for col in gene_cols:
                mask=df[col].astype(str).str.contains(query,case=False,na=False) if query else pd.Series([False]*len(df))
                if query and mask.any():
                    x=df.loc[mask].copy()
                    x.insert(0,"source_file",p.name)
                    candidates.append(x)
    if query:
        if candidates:
            result=pd.concat(candidates,ignore_index=True,sort=False)
            st.success(f"Found {len(result)} matching evidence rows.")
            st.dataframe(result.head(500),use_container_width=True,hide_index=True)
        else: st.info("No matching gene-symbol records found in the indexed CSV files.")
    else:
        st.info("Enter a gene symbol to search indexed CSV evidence.")
    st.caption("Search is across columns whose names contain 'gene' or 'symbol'; it does not infer biological relationships.")

    st.divider()
    st.subheader("PCOS–Endometriosis shared-gene exploration")
    disease_gene_sets = {}
    for disease_name, terms in [("PCOS", ["pcos"]), ("Endometriosis", ["endometriosis", "endo"])]:
        genes = set()
        for path, frame in section_csv(terms):
            gene_cols = [c for c in frame.columns if any(x in c.lower() for x in ["gene", "symbol"])]
            for col in gene_cols:
                genes.update(frame[col].dropna().astype(str).str.strip().str.upper())
        disease_gene_sets[disease_name] = {g for g in genes if g and g not in {"NAN", "NONE"}}
    pcos_genes, endo_genes = disease_gene_sets["PCOS"], disease_gene_sets["Endometriosis"]
    shared = sorted(pcos_genes & endo_genes)
    x1, x2, x3 = st.columns(3)
    x1.metric("PCOS gene symbols", len(pcos_genes))
    x2.metric("Endometriosis gene symbols", len(endo_genes))
    x3.metric("Observed overlap", len(shared))
    if pcos_genes or endo_genes:
        overlap_frame = pd.DataFrame({
            "Evidence group": ["PCOS only", "Shared", "Endometriosis only"],
            "Gene symbols": [len(pcos_genes-shared), len(shared), len(endo_genes-shared)]
        })
        fig = px.bar(overlap_frame, x="Evidence group", y="Gene symbols",
                     title="Observed gene-symbol overlap across indexed CSV files")
        fig.update_layout(template="plotly_white", height=350)
        st.plotly_chart(fig, use_container_width=True)
        if shared:
            st.dataframe(pd.DataFrame({"Shared gene symbol": shared}),
                         use_container_width=True, hide_index=True)
        st.caption("This is a filename- and column-derived exploratory overlap, not a validated biomarker set. Review source datasets, identifiers and harmonisation before interpretation.")
    else:
        st.info("No gene-symbol columns were detected in the indexed disease CSV files.")

elif page=="Model evaluation":
    hero("MODEL INTELLIGENCE","Evaluate, don't assume.","Inspect model performance tables and validation caveats.")
    matches=[(p,df) for p,df in CSV_DATA if any(x in p.name.lower() for x in ["model","performance","validation","f1_summary"])]
    if not matches: st.info("No model evaluation tables were discovered.")
    for p,df in matches:
        with st.expander(f"{p.name} · {len(df)} rows"):
            st.dataframe(df,use_container_width=True)
            numeric = df.select_dtypes(include=np.number).columns.tolist()
            if numeric and not df.empty:
                label_col = next((c for c in df.columns if c not in numeric), None)
                metric_col = next((c for c in numeric if any(k in c.lower() for k in ["auc", "f1", "accuracy", "precision", "recall"])), numeric[0])
                chart_df = df.copy()
                chart_df[metric_col] = pd.to_numeric(chart_df[metric_col], errors="coerce")
                chart_df = chart_df.dropna(subset=[metric_col]).head(30)
                if not chart_df.empty:
                    x_col = label_col or chart_df.index.astype(str)
                    if label_col:
                        fig = px.bar(chart_df, x=label_col, y=metric_col,
                                     title=f"{metric_col} · {p.name}")
                    else:
                        chart_df = chart_df.reset_index(names="record")
                        fig = px.bar(chart_df, x="record", y=metric_col,
                                     title=f"{metric_col} · {p.name}")
                    fig.update_layout(template="plotly_white", height=330, xaxis_tickangle=-30)
                    st.plotly_chart(fig, use_container_width=True)
    st.warning("PCOS recovered ML outputs were reconstructed from notebook outputs, not original fitted model files. Validation design and dataset independence must be checked before comparing scores.")

elif page=="Literature intelligence":
    hero("LITERATURE INTELLIGENCE","Ask the evidence.","Retrieve from the curated paper summaries. Answers are grounded in retrieved passages.")
    if not PAPERS:
        st.error("No DOCX paper-summary collection found in data/literature.")
    else:
        st.caption(f"{len(PAPERS)} paper-summary records indexed from {len(set(p['source'] for p in PAPERS))} document(s). These are summaries, not full-text papers.")
        if len(PAPERS) != 15:
            st.warning(f"The collection should contain 15 paper records, but {len(PAPERS)} were parsed. Check the Word table structure before relying on retrieval completeness.")
        q=st.text_area("Research question",placeholder="What evidence supports shared genetic architecture between PCOS and endometriosis?")
        k=st.slider("Evidence passages",3,10,5)
        if st.button("Retrieve evidence",type="primary",disabled=not q.strip()):
            results=retrieve(q,k)
            st.session_state["last_query"]=q
            st.session_state["last_results"]=[(p["id"],s) for p,s in results]
            st.session_state["last_papers"]={p["id"]:p for p,s in results}
            st.session_state["answer"]=generate_answer(q,results)
        if st.session_state.get("answer"):
            st.subheader("Evidence-grounded response")
            st.markdown(st.session_state["answer"])
            st.subheader("Retrieved sources")
            for i,(pid,score) in enumerate(st.session_state.get("last_results",[]),1):
                paper=st.session_state["last_papers"][pid]
                with st.expander(f"[{i}] {paper['title']} · ranking score {score:.3f}",expanded=True):
                    st.write(paper["text"])
                    st.caption(f"Source document: {paper['source']} · Record ID: {pid}")
                    st.markdown("**Relevance feedback**")
                    col1,col2=st.columns([2,1])
                    with col1:
                        rating=st.selectbox("Relevance",["Not relevant","Somewhat relevant","Highly relevant"],key=f"rel_{pid}")
                    with col2:
                        if st.button("Save judgement",key=f"save_{pid}"):
                            save_feedback(st.session_state["last_query"],pid,
                                          {"Not relevant":0,"Somewhat relevant":1,"Highly relevant":2}[rating])
                            st.success("Judgement saved.")
        st.divider()
        st.subheader("Reranker training")
        labels=feedback_path()
        n=len(pd.read_csv(labels)) if labels.exists() else 0
        st.metric("Saved relevance judgements",n)
        if st.button("Train XGBoost reranker"):
            model,msg=train_ranker()
            st.session_state["ranker_status"]=msg
            st.session_state["ranker_ready"]=model is not None
            if model is not None:
                import joblib
                joblib.dump(model,LIT/"xgboost_reranker.joblib")
        if st.session_state.get("ranker_status"): st.info(st.session_state["ranker_status"])
        st.caption("TF-IDF retrieves candidate papers. Once trained, the saved XGBoost model reranks candidates using retrieval score and text length. Until then, results use TF-IDF ranking. Training requires genuine relevance judgements.")

elif page=="Data provenance":
    hero("DATA & METHODS","Know what is in the system.","Inspect indexed project files, file sizes and data availability.")
    st.metric("Files indexed",len(FILES))
    st.dataframe(FILES,use_container_width=True,hide_index=True)
    st.download_button("Export inventory CSV",FILES.to_csv(index=False),file_name="genova_file_inventory.csv")
    st.subheader("Project status")
    st.markdown("- PCOS: data and recovered analysis outputs detected.")
    st.markdown("- Endometriosis: project demo and evidence files detected.")
    st.markdown("- PCOS–Endometriosis integration: exploratory overlap can be derived; do not treat as validated.")
    st.markdown("- Literature: paper summaries, not full-text articles.")

elif page=="Settings":
    hero("CONFIGURATION","Research controls.","Inspect the local retrieval and reranking configuration.")
    st.markdown("**Literature retrieval:** TF-IDF lexical retrieval over the curated paper-summary collection.")
    st.markdown("**Answer synthesis:** Local extractive sentence selection with numbered source references. No external API key is required.")
    st.markdown("**Reranking:** XGBoost is used only when a saved, successfully trained reranker exists.")
    st.metric("Paper-summary records loaded", len(PAPERS))
    st.metric("XGBoost package available", "Yes" if XGBRanker is not None else "No")
    st.metric("Saved reranker", "Yes" if (LIT/"xgboost_reranker.joblib").exists() else "No")
    st.metric("Saved relevance judgements", len(pd.read_csv(feedback_path())) if feedback_path().exists() else 0)
    st.info("The literature collection contains summaries rather than full-text papers. Relevance feedback must be genuine; the app does not create training labels automatically.")
