from pathlib import Path
import re
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# Genova | PCOS + Endometriosis research dashboard
# Place this file beside the project's data/ directory and run: streamlit run app.py
# All displayed counts, genes, rankings and metrics are loaded from project files.
# -----------------------------------------------------------------------------

st.set_page_config(page_title='Genova | Integrated Gene Research', page_icon='🧬', layout='wide')
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'

# Lavender dashboard design system
st.markdown(r'''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#f6f7fb;color:#25243a;}
.block-container {padding-top:1.25rem;padding-bottom:2.5rem;max-width:1500px;}
header[data-testid="stHeader"] {background:transparent;}
.genova-head {display:flex;align-items:center;gap:15px;padding:5px 0 18px 0;}
.dna-mark {width:48px;height:48px;border-radius:15px;background:#eee9ff;color:#7657d5;display:flex;align-items:center;justify-content:center;font-size:27px;}
.brand-title {font-size:27px;font-weight:800;letter-spacing:-.8px;color:#28243d;line-height:1.15;}
.brand-sub {font-size:12px;color:#77748d;margin-top:5px;}
.hero-title {font-size:24px;font-weight:800;letter-spacing:-.6px;color:#29253f;margin:2px 0 3px 0;}
.hero-sub {color:#77748d;font-size:13px;margin-bottom:18px;}
.section-title {font-size:16px;font-weight:750;color:#302b49;margin:2px 0 12px 0;}
.panel {background:white;border:1px solid #eceaf3;border-radius:15px;padding:17px 18px;box-shadow:0 3px 14px rgba(48,39,88,.035);height:100%;}
.kpi {border-radius:13px;padding:15px 16px;min-height:105px;border:1px solid rgba(110,90,170,.08);}
.kpi-label {font-size:11px;font-weight:700;color:#77728c;text-transform:uppercase;letter-spacing:.55px;}
.kpi-value {font-size:27px;font-weight:800;color:#30294a;margin-top:8px;line-height:1.05;}
.kpi-note {font-size:11px;color:#77748d;margin-top:5px;}
.purple {background:#f0ecff;} .blue {background:#edf4ff;} .pink {background:#fff0f5;} .mint {background:#eaf7f2;}
.insight {background:#f3efff;border-left:4px solid #8b70df;border-radius:9px;padding:12px 14px;color:#4e466c;font-size:12px;line-height:1.55;}
.small-note {font-size:11px;color:#817d91;line-height:1.5;}
div[data-testid="stRadio"] > div {gap:7px;flex-wrap:wrap;}
div[data-testid="stRadio"] label {background:#fff;border:1px solid #e9e6f1;padding:7px 13px;border-radius:999px;font-size:12px;font-weight:650;color:#625d78;}
div[data-testid="stRadio"] label:has(input:checked) {background:#7657d5;border-color:#7657d5;color:white;}
div[data-testid="stRadio"] label p {font-size:12px;}
[data-testid="stMetric"] {background:white;border:1px solid #eceaf3;padding:12px 14px;border-radius:12px;}
[data-testid="stDataFrame"] {border:1px solid #eeecf4;border-radius:10px;}
hr {border-color:#eae8f1;}
footer {visibility:hidden;}
</style>''', unsafe_allow_html=True)

# Find a named file anywhere under data/. Exact filename matching avoids assumptions
# about the user's nested handover-folder names.
@st.cache_data(show_spinner=False)
def read_csv_named(filename):
    if not DATA.exists():
        return None
    matches = list(DATA.rglob(filename))
    if not matches:
        return None
    # Prefer the first exact match; all values remain traceable to a source file.
    try:
        return pd.read_csv(matches[0], low_memory=False)
    except Exception:
        try:
            return pd.read_csv(matches[0], low_memory=False, encoding='latin-1')
        except Exception:
            return None

def first_existing(*names):
    for name in names:
        df = read_csv_named(name)
        if df is not None:
            return df, name
    return None, None

def clean_gene_set(df, gene_col='Gene'):
    if df is None or gene_col not in df.columns:
        return set()
    s = df[gene_col].dropna().astype(str).str.strip().str.upper()
    s = s[(s != '') & (s != 'NAN')]
    return set(s)

def numeric_col(df, col):
    if df is None or col not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[col], errors='coerce')

def fmt_int(v):
    try: return f'{int(v):,}'
    except Exception: return '—'

def card(label, value, note, color='purple'):
    st.markdown(f'''<div class="kpi {color}"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>''', unsafe_allow_html=True)

def panel_title(t):
    st.markdown(f'<div class="section-title">{t}</div>', unsafe_allow_html=True)

def style_fig(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=8,r=8,t=18,b=8), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(family='DM Sans',color='#625d78',size=11), showlegend=True, legend=dict(font=dict(size=10)))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor='#f0eef6', zeroline=False)
    return fig

# Load core source outputs
pcos_deg, pcos_deg_file = first_existing('PCOS_DEG_master_all.csv')
pcos_short, pcos_short_file = first_existing('Final15_Candidate_Shortlist_Recovered.csv')
pcos_models, pcos_models_file = first_existing('Model_Performance_Recovered.csv')
pcos_enrich, pcos_enrich_file = first_existing('Enrichment_Gene_Intersections_Recovered.csv')
endo_evidence, endo_evidence_file = first_existing('Gene_Evidence_By_Dataset_ALL_10.csv')
endo_rank, endo_rank_file = first_existing('Top_20_Endometriosis_Candidate_Genes.csv', 'All_Genes_Evidence_Ranking.csv')
endo_enrich, endo_enrich_file = first_existing('Endometriosis_Significant_Enrichment_v1.csv', 'Endometriosis_Enrichment_Results_v1.csv')
endo_models, endo_models_file = first_existing('STEP8_Six_Model_Summary.csv', 'Endometriosis_All_Dataset_Model_Metrics.csv')

# PCOS significant genes: use adjusted p-value from the master DEG table.
pcos_sig = None
pcos_genes = set()
if pcos_deg is not None:
    pcol = next((c for c in ['adj.P.Val','padj','FDR','Adjusted_P_Value'] if c in pcos_deg.columns), None)
    if pcol:
        pcos_sig = pcos_deg[numeric_col(pcos_deg,pcol) < .05].copy()
        pcos_genes = clean_gene_set(pcos_sig)

# Endometriosis: initial evidence pool. This file spans comparison types, so its
# overlap is explicitly exploratory unless restricted to primary disease/control.
endo_sig = None
endo_genes = set()
if endo_evidence is not None and 'FDR' in endo_evidence.columns:
    endo_sig = endo_evidence[numeric_col(endo_evidence,'FDR') < .05].copy()
    endo_genes = clean_gene_set(endo_sig)

shared_genes = pcos_genes & endo_genes

# Header and horizontal navigation
st.markdown('''<div class="genova-head"><div class="dna-mark">🧬</div><div><div class="brand-title">Genova</div><div class="brand-sub">Integrative bioinformatics · PCOS & Endometriosis</div></div></div>''', unsafe_allow_html=True)
page = st.radio('Dashboard navigation', ['Overview','Gene Explorer','Gene Prioritization','Disease Comparison','Biological Pathways','Model Evaluation','Literature Evidence','Data Provenance'], horizontal=True, label_visibility='collapsed')
st.markdown('<div class="hero-title">ML-Based Common Gene Prioritization of PCOS and Endometriosis</div><div class="hero-sub">Integrative analysis of shared genes, candidate prioritization, pathways and biological evidence</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# OVERVIEW
# -----------------------------------------------------------------------------
if page == 'Overview':
    panel_title('Key Highlights')
    k1,k2,k3,k4 = st.columns(4)
    with k1: card('PCOS FDR-significant genes',fmt_int(len(pcos_genes)),'Unique genes · adjusted p < 0.05','purple')
    with k2: card('Endometriosis FDR evidence genes',fmt_int(len(endo_genes)),'Unique genes · all supplied comparison types','blue')
    with k3: card('Initial shared-gene overlap',fmt_int(len(shared_genes)),'Exploratory intersection','pink')
    with k4:
        n_path = len(endo_enrich) if endo_enrich is not None else 0
        card('Endometriosis significant terms',fmt_int(n_path),'Rows in supplied enrichment output','mint')
    st.write('')
    left,right = st.columns([1.05,1])
    with left:
        with st.container(border=True):
            panel_title('Common Gene Overlap')
            # Venn-style circles: labels use exact unique and shared counts.
            fig = go.Figure()
            fig.add_shape(type='circle',x0=0.08,y0=.18,x1=.57,y1=.82,line=dict(color='#8b70df',width=2),fillcolor='rgba(139,112,223,.20)')
            fig.add_shape(type='circle',x0=.43,y0=.18,x1=.92,y1=.82,line=dict(color='#5b9bd5',width=2),fillcolor='rgba(91,155,213,.20)')
            fig.add_annotation(x=.29,y=.51,text=f'<b>PCOS</b><br>{fmt_int(len(pcos_genes)-len(shared_genes))} unique',showarrow=False,font=dict(size=13,color='#57469b'))
            fig.add_annotation(x=.71,y=.51,text=f'<b>Endometriosis</b><br>{fmt_int(len(endo_genes)-len(shared_genes))} unique',showarrow=False,font=dict(size=12,color='#376f9e'))
            fig.add_annotation(x=.50,y=.51,text=f'<b>{fmt_int(len(shared_genes))}</b><br>shared',showarrow=False,font=dict(size=12,color='#40365f'))
            fig.update_xaxes(visible=False,range=[0,1]); fig.update_yaxes(visible=False,range=[0,1],scaleanchor='x')
            fig.update_layout(height=260,margin=dict(l=0,r=0,t=0,b=0),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
            st.markdown('<div class="insight"><b>Interpretation:</b> The initial intersection is exploratory. Endometriosis evidence includes different comparison types; this is not yet a validated shared-disease signature.</div>',unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            panel_title('Top Priority Genes')
            if pcos_short is not None and {'Gene','Priority_Score'}.issubset(pcos_short.columns):
                top = pcos_short.copy(); top['Priority_Score']=numeric_col(top,'Priority_Score'); top=top.dropna(subset=['Priority_Score']).sort_values('Priority_Score',ascending=True).tail(10)
                fig=px.bar(top,x='Priority_Score',y='Gene',orientation='h',text='Priority_Score',color_discrete_sequence=['#8b70df'])
                fig.update_traces(textposition='outside',cliponaxis=False)
                st.plotly_chart(style_fig(fig,300),use_container_width=True,config={'displayModeBar':False})
                st.caption('PCOS recovered candidate Priority_Score; not directly comparable with Endometriosis evidence rank.')
            else: st.info('PCOS candidate ranking file was not found.')
    st.write('')
    a,b,c = st.columns(3)
    with a:
        with st.container(border=True):
            panel_title('PCOS Candidate Direction')
            if pcos_short is not None and 'Dominant_Direction' in pcos_short.columns:
                d=pcos_short['Dominant_Direction'].fillna('Not reported').value_counts().rename_axis('Direction').reset_index(name='Candidates')
                fig=px.pie(d,names='Direction',values='Candidates',hole=.62,color_discrete_sequence=['#8b70df','#5b9bd5','#d88aa8','#a7a0bd'])
                st.plotly_chart(style_fig(fig,230),use_container_width=True,config={'displayModeBar':False})
            else: st.info('Candidate direction values unavailable.')
    with b:
        with st.container(border=True):
            panel_title('Significant Endometriosis Enrichment')
            if endo_enrich is not None:
                termcol=next((c for c in ['Term','Term_Name','name'] if c in endo_enrich.columns),None)
                pvalcol=next((c for c in ['Adjusted P-value','Adjusted_P_Value','Adjusted_P_Value','p_value'] if c in endo_enrich.columns),None)
                if termcol and pvalcol:
                    q=endo_enrich.copy(); q['_p']=numeric_col(q,pvalcol); q=q.dropna(subset=['_p']).sort_values('_p').head(8)
                    q['_score']=-np.log10(q['_p'].clip(lower=1e-300))
                    fig=px.bar(q,x='_score',y=termcol,orientation='h',color_discrete_sequence=['#8b70df'])
                    fig.update_layout(yaxis={'categoryorder':'total ascending'})
                    st.plotly_chart(style_fig(fig,230),use_container_width=True,config={'displayModeBar':False})
                else: st.info('Enrichment file does not contain recognized term and adjusted-p columns.')
            else: st.info('Enrichment output not found.')
    with c:
        with st.container(border=True):
            panel_title('Evidence Snapshot')
            st.metric('PCOS recovered candidates',fmt_int(len(pcos_short) if pcos_short is not None else 0))
            st.metric('Endometriosis ranked candidates',fmt_int(len(endo_rank) if endo_rank is not None else 0))
            st.metric('PCOS ML models evaluated',fmt_int(len(pcos_models) if pcos_models is not None else 0))
            st.markdown('<div class="small-note">Counts reflect the source files currently available in the project data folder.</div>',unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# GENE EXPLORER
# -----------------------------------------------------------------------------
elif page == 'Gene Explorer':
    panel_title('Search and inspect gene-level evidence')
    gene_query=st.text_input('Search gene symbol',placeholder='e.g. MMP9, VDR, SLC25A23').strip().upper()
    if gene_query:
        st.subheader(gene_query)
        tabs=st.tabs(['PCOS DEG evidence','Endometriosis dataset evidence','Shared intersection'])
        with tabs[0]:
            if pcos_deg is not None and 'Gene' in pcos_deg.columns:
                z=pcos_deg[pcos_deg['Gene'].astype(str).str.upper()==gene_query]
                st.dataframe(z,use_container_width=True,hide_index=True)
                if z.empty: st.info('No matching PCOS record in the master DEG table.')
            else: st.info('PCOS DEG master file unavailable.')
        with tabs[1]:
            if endo_evidence is not None and 'Gene' in endo_evidence.columns:
                z=endo_evidence[endo_evidence['Gene'].astype(str).str.upper()==gene_query]
                st.dataframe(z,use_container_width=True,hide_index=True)
                if z.empty: st.info('No matching Endometriosis evidence record.')
            else: st.info('Endometriosis evidence file unavailable.')
        with tabs[2]:
            st.write('Present in both initial significant-gene sets:',gene_query in shared_genes)
            st.caption('The shared-set membership is exploratory and inherits the comparison-type caveat described on Overview.')
    else:
        st.info('Enter a gene symbol to inspect its PCOS and Endometriosis records.')
        if pcos_deg is not None:
            st.caption(f'PCOS master DEG source: {pcos_deg_file} · {fmt_int(len(pcos_deg))} rows')
        if endo_evidence is not None:
            st.caption(f'Endometriosis evidence source: {endo_evidence_file} · {fmt_int(len(endo_evidence))} rows')

# -----------------------------------------------------------------------------
# GENE PRIORITIZATION
# -----------------------------------------------------------------------------
elif page == 'Gene Prioritization':
    panel_title('Disease-specific candidate rankings')
    st.markdown('<div class="small-note">The two studies use different evidence and scoring systems. Rankings are therefore shown separately rather than merged into a misleading single score.</div>',unsafe_allow_html=True)
    l,r=st.columns(2)
    with l:
        with st.container(border=True):
            panel_title('PCOS · Top recovered candidates')
            if pcos_short is not None:
                cols=[c for c in ['Final_Rank','Gene','Selection_Count','Granulosa_FDR_Count','Dominant_Direction','Priority_Score'] if c in pcos_short.columns]
                st.dataframe(pcos_short[cols].sort_values(cols[0] if cols else pcos_short.columns[0]),use_container_width=True,hide_index=True)
            else: st.warning('PCOS shortlist not found.')
    with r:
        with st.container(border=True):
            panel_title('Endometriosis · Top ranked candidates')
            if endo_rank is not None:
                cols=[c for c in ['Revised_Rank','Evidence_Rank','Gene','Total_Datasets_Supporting','Total_FDR_Significant_Datasets','Evidence_Tier'] if c in endo_rank.columns]
                st.dataframe(endo_rank[cols].head(20),use_container_width=True,hide_index=True)
            else: st.warning('Endometriosis ranking file not found.')
    st.divider()
    panel_title('Candidate evidence notes')
    st.markdown('- **PCOS:** recovered shortlist uses selection frequency, granulosa FDR/nominal evidence and a supplied Priority Score.\n- **Endometriosis:** revised ranking emphasizes dataset support, FDR-significant support and evidence tier.\n- These scores are disease-specific evidence-ranking outputs, not directly comparable trained-model probabilities.')

# -----------------------------------------------------------------------------
# DISEASE COMPARISON
# -----------------------------------------------------------------------------
elif page == 'Disease Comparison':
    panel_title('Cross-disease comparison')
    m1,m2,m3=st.columns(3)
    m1.metric('PCOS unique significant genes',fmt_int(len(pcos_genes)))
    m2.metric('Endometriosis unique evidence genes',fmt_int(len(endo_genes)))
    m3.metric('Initial shared genes',fmt_int(len(shared_genes)))
    st.markdown('<div class="insight"><b>Important:</b> The current Endometriosis set pools all FDR-significant rows from the 10-dataset evidence file. Because it includes primary disease/control, tissue, symptom and exploratory comparisons, the intersection must be treated as exploratory. A final common-gene result should be recomputed using matched primary disease-vs-control evidence only.</div>',unsafe_allow_html=True)
    st.write('')
    panel_title('Initial shared-gene list')
    if shared_genes:
        shared_df=pd.DataFrame({'Gene':sorted(shared_genes)})
        st.dataframe(shared_df,use_container_width=True,hide_index=True,height=360)
        st.download_button('Download exploratory shared-gene list',shared_df.to_csv(index=False).encode(),file_name='genova_exploratory_shared_genes.csv',mime='text/csv')
    else: st.info('No overlap could be computed from the available files.')
    if endo_evidence is not None and 'Comparison_Type' in endo_evidence.columns:
        st.write('')
        panel_title('Endometriosis evidence by comparison type')
        cmp=endo_evidence['Comparison_Type'].fillna('Not specified').value_counts().rename_axis('Comparison type').reset_index(name='Evidence rows')
        fig=px.bar(cmp,x='Comparison type',y='Evidence rows',color_discrete_sequence=['#8b70df'])
        st.plotly_chart(style_fig(fig,280),use_container_width=True,config={'displayModeBar':False})

# -----------------------------------------------------------------------------
# BIOLOGICAL PATHWAYS
# -----------------------------------------------------------------------------
elif page == 'Biological Pathways':
    panel_title('Functional enrichment and biological interpretation')
    l,r=st.columns([1.2,1])
    with l:
        with st.container(border=True):
            panel_title('Endometriosis significant enrichment')
            if endo_enrich is not None:
                st.dataframe(endo_enrich,use_container_width=True,hide_index=True)
            else: st.info('Endometriosis enrichment file not found.')
    with r:
        with st.container(border=True):
            panel_title('PCOS enrichment intersections')
            if pcos_enrich is not None:
                st.dataframe(pcos_enrich,use_container_width=True,hide_index=True)
            else: st.info('PCOS enrichment intersections file not found.')
    st.markdown('<div class="insight"><b>Interpretation boundary:</b> The current Endometriosis significant-enrichment file contains two reported terms. The dashboard does not manufacture additional pathway categories or percentages. Broader mechanism groupings should be added only after reviewing the complete GO/KEGG result tables and defining a reproducible grouping scheme.</div>',unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# MODEL EVALUATION
# -----------------------------------------------------------------------------
elif page == 'Model Evaluation':
    panel_title('Machine-learning model evaluation')
    l,r=st.columns(2)
    with l:
        with st.container(border=True):
            panel_title('PCOS · Leave-one-dataset-out summary')
            if pcos_models is not None:
                st.dataframe(pcos_models,use_container_width=True,hide_index=True)
                metric=next((c for c in ['Mean_LOSO_Accuracy','Mean_LOSO_ROC_AUC'] if c in pcos_models.columns),None)
                if metric:
                    fig=px.bar(pcos_models.sort_values(metric),x=metric,y='Model',orientation='h',color_discrete_sequence=['#8b70df'])
                    st.plotly_chart(style_fig(fig,280),use_container_width=True,config={'displayModeBar':False})
            else: st.info('PCOS model recovery summary not found.')
    with r:
        with st.container(border=True):
            panel_title('Endometriosis · Dataset/model summary')
            if endo_models is not None:
                st.dataframe(endo_models,use_container_width=True,hide_index=True)
            else: st.info('Endometriosis model summary not found.')
    st.markdown('<div class="insight"><b>Model evaluation caution:</b> PCOS reports leave-one-dataset-out metrics, while the supplied Endometriosis summary includes dataset-specific validation protocols (including sample-level stratified folds and group-aware validation). These results should not be compared as if they came from one identical validation design.</div>',unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# LITERATURE EVIDENCE
# -----------------------------------------------------------------------------
elif page == 'Literature Evidence':
    panel_title('Literature evidence library')
    docs=list(DATA.rglob('*.docx')) if DATA.exists() else []
    st.metric('Word literature files found',fmt_int(len(docs)))
    if docs:
        st.write('Available source documents:')
        for f in docs:
            st.markdown(f'- `{f.relative_to(DATA)}`')
    else: st.info('No .docx literature summaries were found inside data/.')
    st.markdown('The current project inventory identifies one literature summary document containing 15 paper templates/records. Individual paper-level evidence is not fabricated here; connect or export the structured literature table to populate searchable citations and gene-to-paper links.')

# -----------------------------------------------------------------------------
# DATA PROVENANCE
# -----------------------------------------------------------------------------
elif page == 'Data Provenance':
    panel_title('Source files and data availability')
    inventory=[
        ('PCOS DEG master',pcos_deg_file,pcos_deg),('PCOS candidate shortlist',pcos_short_file,pcos_short),('PCOS model summary',pcos_models_file,pcos_models),('PCOS enrichment intersections',pcos_enrich_file,pcos_enrich),('Endometriosis gene evidence',endo_evidence_file,endo_evidence),('Endometriosis candidate ranking',endo_rank_file,endo_rank),('Endometriosis enrichment',endo_enrich_file,endo_enrich),('Endometriosis model summary',endo_models_file,endo_models)]
    rows=[]
    for label,filename,df in inventory:
        rows.append({'Data component':label,'Matched source file':filename or 'Not found','Rows':len(df) if df is not None else '—','Status':'Loaded' if df is not None else 'Missing'})
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    st.write('')
    panel_title('Data interpretation and limitations')
    st.markdown('''- All counts and candidate tables are read dynamically from the files found under `data/`.
- PCOS significant-gene count uses adjusted p-value < 0.05 in `PCOS_DEG_master_all.csv`.
- Endometriosis evidence-gene count uses FDR < 0.05 in `Gene_Evidence_By_Dataset_ALL_10.csv` across all comparison types.
- The current cross-disease overlap is exploratory and requires a matched primary disease-vs-control re-analysis before biological claims are made.
- Candidate priority scores are evidence-based ranking outputs, not calibrated probabilities or proof of causality.
- Model metrics are shown with their source validation protocols; different protocols are not directly comparable.''')
    st.caption(f'Project data directory: {DATA}')

st.divider()
st.markdown('<div style="display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap;color:#858197;font-size:11px"><span>Genova · Integrative PCOS & Endometriosis research dashboard</span><span>Candidate priority scores represent evidence-based heuristics, not trained-model predictions.</span></div>',unsafe_allow_html=True)
