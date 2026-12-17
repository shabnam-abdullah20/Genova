
PCOS MACHINE LEARNING AND ENRICHMENT RECOVERY
=============================================

PROJECT
Machine Learning-Based Prioritization of Shared Genes in PCOS,
Endometriosis, and Uterine Fibroids.

SCOPE OF THIS FOLDER
This folder contains recovered PCOS machine-learning and
enrichment results extracted from the saved Google Colab notebook
PCOS 2.0.ipynb.

IMPORTANT RECOVERY NOTE
The original /content/PCOS_ML output directory was not found.
Therefore, the CSV files in this folder are reconstructed from
recorded notebook outputs. They are not the original exported
analysis files. The original recorded output text is retained.

FILES
-----

1. Notebook_Recorded_Outputs.txt
   Original extracted notebook output records.

2. Model_Performance_Recovered.csv
   Mean leave-one-study-out (LOSO) and pooled performance
   metrics for six machine-learning models.

3. Top25_Candidate_Ranking_Recovered.csv
   Recorded top 25 candidate gene ranking.

4. Final15_Candidate_Shortlist_Recovered.csv
   Recorded final 15 prioritised PCOS candidate genes.

5. Enrichment_Summary_Recovered.csv
   Counts of significant GO and KEGG terms for ML_175
   and Final_15 gene sets.

6. Enrichment_Gene_Intersections_Recovered.csv
   Recorded enriched terms, adjusted p-values, intersection
   sizes and contributing genes. This is a partial recovery,
   not the complete enrichment output.

ML METHODOLOGY
Five granulosa-cell datasets were used for the ML analysis.
The combined dataset contained 52 samples:
22 controls and 30 PCOS samples.

Six models:
- Random Forest
- Logistic Regression
- Gradient Boosting
- LASSO (L1 Logistic Regression)
- Support Vector Machine (SVM)
- Naive Bayes

Validation:
Leave-One-Study-Out (LOSO) validation.

RECORDED RESULTS
- SVM had the highest mean LOSO balanced accuracy: 0.680.
- Logistic Regression had the highest mean LOSO ROC-AUC: 0.725.
- The final candidate shortlist contains 15 genes.
- ML_175 enrichment: 31 significant terms.
- Final_15 enrichment: 37 significant terms.
- No significant KEGG terms were recorded.

LIMITATIONS
The sample size is small, so ML findings are exploratory.
The reconstructed CSVs preserve recorded results but do not
replace the original prediction files, full model outputs,
or complete enrichment result tables.

NOT YET RECOVERED
- Original LOSO predictions CSV.
- Original ML expression matrix and sample labels.
- Full gene selection frequency CSV.
- Full candidate ranking and evidence exports.
- Complete ML_175 and Final_15 enrichment CSVs.

SOURCE
Google Colab notebook: PCOS 2.0.ipynb
Recovery source: Notebook_Recorded_Outputs.txt

Please retain the recovered files and do not interpret
reconstructed files as fresh model calculations.
