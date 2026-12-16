
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Genova | Gene Prioritisation",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- DEMO DATA ----------------

disease_data = pd.DataFrame({
    "Disease": ["PCOS", "Endometriosis", "Uterine Fibroids"],
    "Candidate Genes": [15, 18, 12],
    "Datasets": [10, 8, 7]
})

model_data = pd.DataFrame({
    "Model": [
        "Random Forest", "Logistic Regression",
        "Gradient Boosting", "LASSO", "SVM", "Naive Bayes"
    ],
    "Accuracy": [0.76, 0.73, 0.71, 0.69, 0.79, 0.68],
    "Balanced Accuracy": [0.74, 0.78, 0.71, 0.69, 0.81, 0.67],
    "ROC-AUC": [0.80, 0.84, 0.76, 0.73, 0.86, 0.70]
})

gene_data = pd.DataFrame({
    "Gene": [
        "MEGF6", "SYNE2", "BNIP3", "IKBKB",
        "LYN", "COL4A3", "GNA12", "TRANK1"
    ],
    "Disease": [
        "PCOS", "PCOS", "PCOS", "Endometriosis",
        "Endometriosis", "Uterine Fibroids",
        "Uterine Fibroids", "PCOS"
    ],
    "Priority Score": [0.96, 0.93, 0.89, 0.87, 0.84, 0.82, 0.79, 0.76]
})

shared_data = pd.DataFrame({
    "Gene": [
        "MEGF6", "SYNE2", "BNIP3", "IKBKB",
        "LYN", "COL4A3", "GNA12", "TRANK1",
        "ITGAX", "NDRG2", "FPR1", "CCDC25"
    ],
    "PCOS": [
        True, True, True, False, False, False,
        False, True, False, False, False, False
    ],
    "Endometriosis": [
        True, False, True, True, True, False,
        True, False, True, True, False, True
    ],
    "Uterine Fibroids": [
        False, True, False, True, True, True,
        True, True, False, False, True, True
    ],
    "Priority Score": [
        0.96, 0.93, 0.89, 0.87, 0.84, 0.82,
        0.79, 0.76, 0.74, 0.72, 0.70, 0.68
    ]
})

disease_columns = ["PCOS", "Endometriosis", "Uterine Fibroids"]

shared_data["Number of Diseases"] = shared_data[disease_columns].sum(axis=1)

# ---------------- STYLING ----------------

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
[data-testid="stMetric"] {
    background-color: #1c2333;
    border: 1px solid #30394c;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- NAVIGATION ----------------

st.sidebar.title("🧬 GENOVA")
st.sidebar.caption("Multi-Disease Gene Prioritisation")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Disease Explorer",
        "Model Comparison",
        "Shared Genes",
        "About Genova"
    ]
)

st.sidebar.divider()
st.sidebar.warning("DEMO MODE — Simulated data")

st.title("Genova")
st.caption("AI-Powered Multi-Disease Gene Prioritisation Platform")

st.info(
    "This prototype currently uses simulated data. "
    "Actual research outputs will replace these values after integration."
)

# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.subheader("Research Dashboard")

    st.write(
        "An integrated view of candidate genes and machine learning "
        "analysis across three gynaecological disorders."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Diseases Analysed", "3")
    c2.metric("Candidate Genes", "45")
    c3.metric("ML Models", "18")
    c4.metric("Shared Candidates", "12")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Candidate Genes by Disease")
        fig = px.bar(
            disease_data,
            x="Disease",
            y="Candidate Genes",
            color="Disease",
            text="Candidate Genes",
            title="Disease-wise Gene Distribution"
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Model Performance")
        fig = px.bar(
            model_data,
            x="Model",
            y="Balanced Accuracy",
            color="Balanced Accuracy",
            text_auto=".2f",
            title="Illustrative Model Comparison"
        )
        fig.update_yaxes(range=[0, 1])
        fig.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top Prioritised Genes")
    st.dataframe(
        gene_data.sort_values("Priority Score", ascending=False),
        use_container_width=True,
        hide_index=True
    )

# ---------------- DISEASE EXPLORER ----------------

elif page == "Disease Explorer":

    st.subheader("Disease-wise Gene Explorer")

    selected_disease = st.selectbox(
        "Select Disease", disease_data["Disease"].tolist()
    )

    filtered = gene_data[gene_data["Disease"] == selected_disease].copy()

    c1, c2 = st.columns(2)
    c1.metric("Genes in Demo Dataset", len(filtered))
    c2.metric(
        "Average Priority Score",
        f"{filtered['Priority Score'].mean():.2f}"
        if not filtered.empty else "N/A"
    )

    search = st.text_input("Search for a gene", placeholder="e.g. MEGF6")

    minimum = st.slider(
        "Minimum priority score", 0.0, 1.0, 0.0, 0.05
    )

    filtered = filtered[filtered["Priority Score"] >= minimum]

    if search:
        filtered = filtered[
            filtered["Gene"].str.contains(search, case=False, na=False)
        ]

    filtered = filtered.sort_values("Priority Score", ascending=False)

    st.subheader("Prioritised Gene List")

    if filtered.empty:
        st.warning("No genes match your selected filters.")
    else:
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        fig = px.bar(
            filtered,
            x="Gene",
            y="Priority Score",
            color="Priority Score",
            range_y=[0, 1],
            title=f"Gene Priority Scores — {selected_disease}"
        )
        st.plotly_chart(fig, use_container_width=True)

        selected_gene = st.selectbox(
            "Inspect an individual gene", filtered["Gene"].tolist()
        )

        details = filtered[filtered["Gene"] == selected_gene].iloc[0]

        a, b = st.columns(2)
        a.metric("Gene Symbol", details["Gene"])
        b.metric("Illustrative Priority Score", f"{details['Priority Score']:.2f}")

    st.caption("All gene scores are simulated placeholders.")

# ---------------- MODEL COMPARISON ----------------

elif page == "Model Comparison":

    st.subheader("Machine Learning Model Comparison")

    st.warning("All performance metrics below are simulated.")

    metric = st.selectbox(
        "Select evaluation metric",
        ["Accuracy", "Balanced Accuracy", "ROC-AUC"]
    )

    fig = px.bar(
        model_data.sort_values(metric, ascending=False),
        x="Model",
        y=metric,
        color=metric,
        text_auto=".3f",
        range_y=[0, 1],
        title=f"Six ML Models: {metric}"
    )
    fig.update_layout(xaxis_tickangle=-25)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detailed Performance Metrics")
    st.dataframe(
        model_data.sort_values(metric, ascending=False),
        use_container_width=True,
        hide_index=True
    )

    selected_model = st.selectbox("Inspect Individual Model", model_data["Model"])

    details = model_data[model_data["Model"] == selected_model].iloc[0]

    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{details['Accuracy']:.3f}")
    b.metric("Balanced Accuracy", f"{details['Balanced Accuracy']:.3f}")
    c.metric("ROC-AUC", f"{details['ROC-AUC']:.3f}")

# ---------------- SHARED GENES ----------------

elif page == "Shared Genes":

    st.subheader("Cross-Disease Shared Gene Analysis")

    st.warning("All cross-disease associations are simulated placeholders.")

    a, b, c = st.columns(3)
    a.metric("Total Candidate Genes", len(shared_data))
    b.metric(
        "Genes Shared Across 2+ Diseases",
        int((shared_data["Number of Diseases"] >= 2).sum())
    )
    c.metric(
        "Genes Shared Across All 3 Diseases",
        int((shared_data["Number of Diseases"] == 3).sum())
    )

    st.divider()

    selected_disease = st.selectbox(
        "Filter by disease", ["All Diseases"] + disease_columns
    )

    minimum = st.slider(
        "Minimum number of associated diseases", 1, 3, 1
    )

    filtered = shared_data[
        shared_data["Number of Diseases"] >= minimum
    ].copy()

    if selected_disease != "All Diseases":
        filtered = filtered[filtered[selected_disease]]

    st.subheader("Gene Association Table")

    display_columns = [
        "Gene", "PCOS", "Endometriosis",
        "Uterine Fibroids", "Number of Diseases", "Priority Score"
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True
    )

    distribution = (
        shared_data["Number of Diseases"]
        .value_counts()
        .reindex([1, 2, 3], fill_value=0)
        .rename_axis("Number of Associated Diseases")
        .reset_index(name="Gene Count")
    )

    distribution["Category"] = distribution[
        "Number of Associated Diseases"
    ].map({
        1: "Disease-specific",
        2: "Shared by 2 diseases",
        3: "Shared by all 3 diseases"
    })

    fig = px.bar(
        distribution,
        x="Category",
        y="Gene Count",
        color="Category",
        text="Gene Count",
        title="Candidate Gene Overlap Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    if not filtered.empty:
        selected_gene = st.selectbox("Inspect a Gene", filtered["Gene"].tolist())
        details = filtered[filtered["Gene"] == selected_gene].iloc[0]

        st.subheader(f"Gene: {selected_gene}")
        st.metric("Illustrative Priority Score", f"{details['Priority Score']:.2f}")

        st.write("Associated diseases:")
        for disease in disease_columns:
            if details[disease]:
                st.success(disease)

# ---------------- ABOUT ----------------

elif page == "About Genova":

    st.subheader("About the Project")

    st.markdown("""
    **Genova** is a computational research platform designed to
    identify and prioritise potentially shared genes across:

    1. Polycystic Ovary Syndrome (PCOS)
    2. Endometriosis
    3. Uterine Fibroids

    ### Core Analytical Components

    - Gene expression analysis
    - Differential gene expression
    - Cross-dataset comparison
    - Machine learning-based gene prioritisation
    - Functional enrichment analysis
    - Literature retrieval and evidence synthesis

    ### Planned Extensions

    - Retrieval-Augmented Generation (RAG)
    - XGBoost-based document reranking
    - Integrated disease-wise model outputs
    """)

st.sidebar.divider()
st.sidebar.caption("Genova | Research Prototype")
