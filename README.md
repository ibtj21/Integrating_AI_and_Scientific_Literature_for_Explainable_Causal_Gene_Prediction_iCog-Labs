# 🧬 Explainable Causal Gene Prediction with Literature Evidence and Uncertainty

A lightweight pipeline that predicts candidate causal genes for a phenotype, grounds each prediction in the scientific literature, and reports how certain the model is. It combines PubMed literature retrieval, sentence-embedding similarity search (FAISS), BioGPT-based gene ranking and Monte Carlo dropout uncertainty estimation.

Developed during an AI Research Internship at **iCog Labs** (Addis Ababa) for the Rejuve Bio longevity team (2025).

---

## 📘 Table of Contents
- [Overview](#-overview)
- [Repository Structure](#-repository-structure)
- [Installation](#️-installation)
- [Usage](#-usage)
- [Example Output](#-example-output)
- [Methodology](#-methodology)
- [Uncertainty Interpretation](#-uncertainty-interpretation)
- [Acknowledgments](#-acknowledgments)

---

## 🧭 Overview

A ranked gene list on its own is hard to trust: researchers also need to see *why* a gene was chosen and *how certain* the model is. This pipeline addresses both by integrating:

- literature retrieval from PubMed for candidate genes linked to a phenotype,
- embedding and similarity search with FAISS to find the most relevant evidence,
- gene ranking with BioGPT,
- prediction confidence estimation with Monte Carlo dropout, and
- supporting sentences from the retrieved literature that explain each prediction.

The example in this repository predicts causal genes for **Alzheimer's disease** from 11 known candidate loci.

---

## 📁 Repository Structure

```
├── main_pipeline.py                  # runs the full pipeline end to end
├── PubMedRetriever.py                # retrieves PubMed abstracts for a query
├── Embed_store.py                    # embeds abstracts and builds the FAISS index
├── SimilaritySearch.py               # retrieves the most relevant documents
├── Prediction.py                     # BioGPT gene ranking + Monte Carlo dropout
├── helper_script_quadrant_hybrid.py  # helper for keyword-based comparison
├── requirements.txt
└── LICENSE
```

---

## ⚙️ Installation

1. **Clone this repository:**

   ```bash
   git clone https://github.com/ibtj21/Integrating_AI_and_Scientific_Literature_for_Explainable_Causal_Gene_Prediction_iCog-Labs
   cd Integrating_AI_and_Scientific_Literature_for_Explainable_Causal_Gene_Prediction_iCog-Labs
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Set your PubMed (NCBI) API key:**

   ```bash
   export API_KEY=your_pubmed_api_key
   ```

---

## 🚀 Usage

Run the full pipeline:

```bash
python main_pipeline.py
```

To analyse a different phenotype or gene set, edit `search_query` and `candidate_genes` in `main_pipeline.py`.

---

## 🧩 Example Output

```
🎉 Final Causal Gene Prediction:
Predicted gene: CD33
Confidence score: 0.57

Explanation:
According to the retrieved documents, CD33 is linked to Alzheimer pathology through lipid droplet regulation in microglia...

Method note: This prediction used 5 Monte Carlo dropout passes to estimate model uncertainty.
```

---

## 🧪 Methodology

1. **Literature retrieval.** PubMed abstracts are retrieved for the candidate genes related to the phenotype query.
2. **Embedding and similarity search.** Abstracts are embedded with MiniLM (`all-MiniLM-L6-v2`) and indexed with FAISS; the most relevant documents are retrieved for the prediction prompt.
3. **Prediction (BioGPT).** Candidate genes are scored by BioGPT given the retrieved literature context.
4. **Uncertainty estimation (Monte Carlo dropout).** Dropout is kept active at inference and the scoring is repeated several times; the mean gives the confidence and the standard deviation gives the uncertainty.
5. **Explainability.** Sentences from the retrieved literature that mention the top predicted gene are extracted to justify the prediction.

---

## 📊 Uncertainty Interpretation

Monte Carlo dropout produces a variability score (standard deviation) for the top gene, reflecting how stable the prediction is across passes.

| Uncertainty (std) | Confidence level | Interpretation |
| :---------------: | ---------------- | -------------- |
| 0.0 – 0.3 | 🔒 High | Strong agreement across passes; confident prediction |
| 0.3 – 0.8 | ⚖️ Moderate | Some variability; moderate confidence |
| 0.8 – 1.5 | ⚠️ Low | Model is unsure; interpret with caution |
| > 1.5 | 🚨 Very low | Highly uncertain; several genes may be plausible |

**Example:** confidence = 0.57 with uncertainty = 1.28 falls in the *Low* band. CD33 is favoured, but other Alzheimer-associated genes such as PICALM or CR1 may also be relevant, so the prediction should be interpreted with caution.

---

## 🙏 Acknowledgments

- **BioGPT** by Microsoft Research
- **NCBI PubMed API** for biomedical literature access
- **Sentence-transformers** and **FAISS** for semantic search
- **iCog Labs** and the **Rejuve Bio** team for guidance during the internship
