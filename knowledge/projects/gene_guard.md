# GeneGuard 2.0 — AI-Powered Genetic & Family Health Analysis

**Status:** Experimental research and educational project (prototype evaluation only — not clinically validated).
**GitHub Repository:** https://github.com/Akshat-vishwakarm/GeneGuard-2.0
**Live Demos:** https://gene-guard-2-0.vercel.app/ and https://gene-guard-2-0-frontend.vercel.app/

## 1. Project Overview & Problem Being Solved

Health records, laboratory measurements, and family medical histories are typically scattered across separate documents, making patterns hard to inspect together.

GeneGuard 2.0 brings disease-specific machine learning pipelines, an interactive Family Health Network, a Family Risk Engine, PDF/image medical report OCR extraction, Gemini interpretation, and a Medical RAG chatbot into one platform. Instead of relying on a single universal classifier, each health domain maintains its own trained model, feature schema, and preprocessing pipeline.

## 2. Core Architecture & Engineering Principles

GeneGuard separates responsibilities across four independent layers so generative AI never overwrites numerical ML outputs:

1. **Disease-Specific ML Models:** Compute numerical disease probabilities locally using only the trained schema for each disease.
2. **Family Risk Engine:** Separately combines personal prediction outputs with validated family-health evidence rather than adding arbitrary percentages for affected relatives.
3. **Medical Report Intelligence:** Extracts structured measurements from uploaded PDF/JPG/PNG reports and requires user verification before passing relevant fields to disease models.
4. **AI Interpretation & Medical RAG:** Gemini interprets supported model outputs; an independent Medical RAG chatbot answers medical reference questions using Pinecone + LangChain + OpenAI LLM.

### Core Responsible Modeling Principles

- **Separate Pipelines:** Hypertension Model ≠ Cardiovascular Model (overlapping health indicators do not merge into one task).
- **Unknown != No:** Unrecorded family or personal fields stay `null` / `unknown` and are never silently converted to `0`.
- **Report Extraction != Diagnosis:** OCR report parsing extracts verified measurements only.

## 3. Disease-Specific Machine Learning Pipelines

GeneGuard includes five separate disease-analysis modules:

### A. Cardiovascular Disease Model (Implemented Prototype Metrics)

- **Algorithm:** Tuned Random Forest Classifier
- **Hyperparameters:** `n_estimators = 200`, `max_depth = 10`, `min_samples_leaf = 2`, `min_samples_split = 2`
- **Features (13):** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalch`, `exang`, `oldpeak`, `slope`, `ca`, `thal`
- **Prototype Evaluation Results (NOT Clinical Validation):**
  - Accuracy: **73.90%**
  - Precision: **77.44%**
  - Recall: **66.51%**
  - F1 Score: **71.56%**
  - ROC-AUC: **80.22%**

### B. Metabolic Disease Model

- **Indicators:** Glucose, HbA1c, Total cholesterol, LDL, HDL, Triglycerides, Fasting insulin, HOMA-IR, BMI, and body measurements.
- Maintains its own independent feature schema and preprocessing pipeline.

### C. Hypertension Model

- **Indicators:** Systolic blood pressure, diastolic blood pressure, age, sex, BMI, resting heart rate, metabolic indicators, smoking/activity variables where supported, and medical history.
- Treated strictly as a separate prediction task from Cardiovascular classification.

### D. Thyroid Disease Model (Experimental Note)

- **Indicators:** TSH, T3, T4, T4U, FTI, thyroxine medication, antithyroid medication, goitre, thyroid surgery, hypothyroidism/hyperthyroidism query fields, and pregnancy-related fields.
- **Experimental Synthetic-Data Limitation:** The thyroid module included experimentation with synthetic training data, so extremely high synthetic results must NOT be interpreted as clinical accuracy. The intended production direction is a reproducible pipeline using real thyroid datasets.

### E. Hereditary Cancer Risk Model

- **Example Feature Categories:** Age, gender, genetic-risk indicator, smoking, passive smoking, alcohol exposure, obesity, occupational hazards, chronic disease indicators, chronic fatigue, unexplained weight loss, shortness of breath, wheezing, persistent cough, coughing blood, swallowing difficulty, and clubbing.
- Designed to support hereditary categories such as `BRCA1/BRCA2`-related hereditary cancer, Lynch syndrome, and Familial adenomatous polyposis (FAP), bound strictly to the trained model schema.

## 4. Medical RAG Chatbot Pipeline

Instead of fine-tuning an LLM directly on medical reference text, GeneGuard implements a dedicated Retrieval-Augmented Generation pipeline powered by the **Gale Encyclopedia of Medicine**:

1. **Text Extraction:** Extract text from the Gale Encyclopedia of Medicine reference material.
2. **Recursive Text Chunking:** Split the medical text into searchable overlapping chunks.
3. **Embedding Generation:** Generate **384-dimensional** vector embeddings locally using Hugging Face `all-MiniLM-L6-v2`.
4. **Vector Database Storage:** Store and index vectors in **Pinecone** using **Cosine Similarity**.
5. **Orchestration & Semantic Search:** Retrieve relevant medical reference chunks via **LangChain** + Pinecone semantic search.
6. **LLM Response Generation:** Pass retrieved medical context to an **OpenAI LLM** through a **Flask** backend to generate grounded medical answers.

## 5. Additional Core Features

### Interactive Family Health Network & Family Risk Engine

- Tracks relationships (e.g., parents, grandparents, siblings), age / age at death, alive/deceased/unknown status, diagnosed conditions, age at diagnosis, symptoms, and optional medical reports.
- Preserves unknown fields as `null`/`unknown`; avoids fabricating arbitrary percentage increases when validated family-aware adjustment rules are absent.

### Medical Report Intelligence

- Accepts **PDF, JPG, or PNG** uploads -> OCR / document extraction -> test identification -> value & unit extraction -> data normalization -> **user verification** -> structured health data fed selectively to matching disease pipelines.

### Offline vs. Cloud Execution

- **Offline / Local ML Inference:** Pre-trained disease-specific model artifacts are stored inside the project so core numerical ML inference runs locally without internet access once dependencies are installed.
- **Cloud-Dependent Features:** Gemini interpretation, OpenAI Medical RAG generation, Pinecone vector retrieval, and Vercel deployment require internet connectivity.

## 6. Technology Stack

- **Data Science & ML:** Python, Pandas, NumPy, Scikit-learn, Random Forest, Extra Trees, LightGBM, TensorFlow/Keras, SHAP
- **Generative AI & Medical RAG:** LangChain, Pinecone, Hugging Face, `all-MiniLM-L6-v2`, OpenAI API, Gemini API, Cosine Similarity
- **Application & Deployment:** React, Flask, Python APIs, Vercel

## 7. Technical Challenges & Engineering Decisions

- Maintaining separate feature schemas and preprocessing pipelines across five distinct diseases.
- Handling missing and `unknown` family health records cleanly (`Unknown != No`).
- Extracting normalized test values and units from varied PDF/image medical reports with mandatory user verification.
- Separating numerical ML risk calculation from generative Gemini interpretation so the LLM never fabricates probabilities.
- Building a searchable Pinecone medical RAG pipeline instead of full-corpus fine-tuning.

## 8. Limitations, Disclaimers & Planned Future Work

- **Not Clinically Validated:** GeneGuard 2.0 is strictly a research and educational prototype; neither its ML predictions nor its chatbot responses provide clinical medical diagnosis or replace doctors.
- **Incomplete Per-Disease Metric Coverage:** Only the Cardiovascular Tuned Random Forest model has recorded evaluation metrics (`73.90%` accuracy / `80.22%` ROC-AUC); separate benchmark tables for metabolic, hypertension, and hereditary cancer models are not published in the portfolio knowledge base, and thyroid experiments relied partly on synthetic training data.
- **Planned / Future Vision:** Improve ML pipeline reliability, strengthen medical knowledge retrieval quality, and deepen explainability across pipelines.
