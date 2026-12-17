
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
    papers=[]
    for p in LIT.glob("*.docx"):
        try:
            doc=Document(p)
            paras=[x.text.strip() for x in doc.paragraphs if x.text.strip()]
            tables=[]
            for t in doc.tables:
                for row in t.rows:
                    tables.append(" | ".join(c.text.strip() for c in row.cells))
            raw="\n".join(paras+tables)
            # Split on numbered paper headings where possible.
            chunks=re.split(r'(?m)(?=^(?:Paper\s*)?\d{1,2}\s*[:.)-])',raw)
            chunks=[c.strip() for c in chunks if len(c.strip())>80]
            if len(chunks)<=1:
                chunks=[raw[i:i+3500] for i in range(0,len(raw),3000) if len(raw[i:i+3000])>80]
            for i,c in enumerate(chunks):
                title=next((line for line in c.splitlines() if len(line)>8),f"Paper {i+1}")
                papers.append({"id":f"{p.stem}-{i+1}","title":title[:220],
                               "text":c[:9000],"source":p.name})
        except Exception as e:
            papers.append({"id":p.name,"title":p.name,"text":f"Could not parse: {e}","source":p.name})
    return papers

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
    vec,mat=paper_index(tuple(texts))
    q=vec.transform([query])
    scores=cosine_similarity(q,mat).ravel()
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

def generate_answer(query,results):
    key=st.session_state.get("llm_key","").strip()
    if not key:
        return ("**Retrieval-only mode:** Add an OpenAI API key in Settings to generate "
                "a synthesized answer. The retrieved paper evidence is shown below. "
                "No generated answer is being fabricated.")
    try:
        from openai import OpenAI
        client=OpenAI(api_key=key)
        context="\n\n".join([f"[{i+1}] {p['title']}\n{p['text']}" for i,(p,s) in enumerate(results)])
        response=client.chat.completions.create(
            model="gpt-4o-mini",temperature=0.1,
            messages=[
                {"role":"system","content":"Answer only from supplied research summaries. Cite claims using [1], [2]. State when evidence is absent. Distinguish study findings from interpretation. These are summaries, not full texts."},
                {"role":"user","content":f"Question: {query}\n\nEvidence:\n{context}"}
            ])
        return response.choices[0].message.content
    except Exception as e:
        return f"LLM request failed: {e}. Retrieved evidence remains available below."

# ---------- NAVIGATION ----------
with st.sidebar:
    st.markdown("## ◈ GENOVA")
    st.caption("RESEARCH INTELLIGENCE")
    st.divider()
    page=st.radio("WORKSPACES",[
        "Research overview","PCOS workspace","Endometriosis workspace",
        "Gene & evidence explorer","Model evaluation",
        "Literature intelligence","Data provenance","Settings"
    ],label_visibility="visible")
    st.divider()
    st.caption("PCOS · Endometriosis")
    st.caption("GENOVA · Research build")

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
    hero("RESEARCH INTELLIGENCE PLATFORM","Evidence before conclusions.",
         "A focused research environment for PCOS, Endometriosis, gene prioritisation and literature evidence.")

    a,b,c=st.columns(3)
    a.metric("Project files",len(FILES))
    b.metric("CSV datasets",len(CSV_DATA))
    c.metric("Paper records",len(PAPERS))

    st.subheader("Research workspaces")
    cols=st.columns(2)

    cards=[
        ("01 · PCOS",
         "Dataset-level evidence, differential expression and recovered ML results.",
         "Available"),
        ("02 · Endometriosis",
         "Cross-dataset gene evidence, enrichment and model comparisons.",
         "Available")
    ]

    for col,(name,desc,status) in zip(cols,cards):
        with col:
            st.markdown(
                f'<div class="panel"><div class="smallcap">{status}</div>'
                f'<h3>{name}</h3><p>{desc}</p></div>',
                unsafe_allow_html=True
            )

    st.subheader("Evidence integrity")
    st.info(
        "Exploratory overlaps are not validated shared biomarkers. "
        "Reconstructed model outputs are not original trained model artifacts."
    )

    st.subheader("Recent data inventory")
    st.dataframe(FILES.head(12),use_container_width=True,hide_index=True)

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

elif page=="Model evaluation":
    hero("MODEL INTELLIGENCE","Evaluate, don't assume.","Inspect model performance tables and validation caveats.")
    matches=[(p,df) for p,df in CSV_DATA if any(x in p.name.lower() for x in ["model","performance","validation","f1_summary"])]
    if not matches: st.info("No model evaluation tables were discovered.")
    for p,df in matches:
        with st.expander(f"{p.name} · {len(df)} rows"):
            st.dataframe(df,use_container_width=True)
    st.warning("PCOS recovered ML outputs were reconstructed from notebook outputs, not original fitted model files. Validation design and dataset independence must be checked before comparing scores.")

elif page=="Literature intelligence":
    hero("LITERATURE INTELLIGENCE","Ask the evidence.","Retrieve from the curated paper summaries. Answers are grounded in retrieved passages.")
    if not PAPERS:
        st.error("No DOCX paper-summary collection found in data/literature.")
    else:
        st.caption(f"{len(PAPERS)} paper-summary records indexed from {len(set(p['source'] for p in PAPERS))} document(s). These are summaries, not full-text papers.")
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
    hero("CONFIGURATION","Connect the intelligence layer.","Keys are held in this session only; do not commit secrets to GitHub.")
    st.text_input("OpenAI API key",type="password",key="llm_key",
                  help="Optional. Used for answer synthesis over retrieved paper summaries.")
    st.caption("The key is not written to project files or Git. Re-enter it after a fresh app session.")
    st.info("Without an API key, literature retrieval and source inspection still work; generated synthesis is disabled.")
    st.subheader("Current configuration")
    st.write({"Paper records":len(PAPERS),"CSV files":len(CSV_DATA),
              "XGBoost available":XGBRanker is not None,
              "LLM key configured":bool(st.session_state.get("llm_key",""))})
