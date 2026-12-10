# GeneGuard 2.0 — AI-Powered Genetic & Family Health Analysis 🧬

## 1. Project Overview

GeneGuard 2.0 is an AI/ML healthcare research platform that combines disease-specific machine learning, family medical history, medical-report extraction and Retrieval-Augmented Generation (RAG).

The main idea is to bring personal health information and family-health context together in one platform and make complex health-related information easier to explore.

Instead of relying on a single universal prediction model, GeneGuard uses separate machine learning pipelines for different health domains.

It also includes a medical knowledge chatbot that retrieves relevant information from medical reference material before generating answers.

## 2. The Problem

Health information is often scattered across medical reports, personal records and family medical histories.

Understanding how these different sources of information relate to one another can be difficult.

GeneGuard explores how AI can help organize health information, run disease-specific predictive models, analyze family-health context and provide accessible medical knowledge.

## 3. Core Features

### A. Disease-Specific Machine Learning

GeneGuard includes five separate disease-analysis modules:

1. **Cardiovascular Analysis**
   - Analyzes cardiovascular health-related inputs.
   - Uses a dedicated Random Forest model.
   - Considers features such as age, cholesterol, blood pressure and ECG-related indicators.

2. **Metabolic Disease Analysis**
   - Works with metabolic health indicators.
   - Supports features such as glucose, HbA1c, lipids, insulin and BMI.

3. **Hypertension Analysis**
   - Focuses on blood-pressure-related information.
   - Uses a separate prediction task from cardiovascular classification.

4. **Thyroid Disease Analysis**
   - Includes thyroid-related classification.
   - Works with indicators such as TSH, T3, T4 and other thyroid-related features.

5. **Hereditary Cancer Risk Analysis**
   - Explores hereditary cancer-related risk indicators.
   - Supports analysis involving genetic-risk factors, family history and other health-related inputs.

Each disease model has its own feature schema and preprocessing pipeline.

### B. Interactive Family Health Network

Users can build a family-health network and organize information about different family members.

Information can include:
- Family relationships.
- Age and age at death.
- Medical conditions.
- Age at diagnosis.
- Symptoms.
- Health information.
- Optional medical reports.

The system distinguishes unknown information from negative or zero values.

### C. Family Risk Engine

GeneGuard separates individual disease-model predictions from family-aware analysis.

The family risk engine is designed to combine personal prediction outputs with relevant family-health evidence.

It avoids arbitrarily adding risk percentages based on family relationships.

### D. Medical Report Intelligence

Users can provide medical reports in PDF, JPG or PNG formats.

The extraction workflow includes:

1. Document upload.
2. OCR and document extraction.
3. Medical test identification.
4. Value and unit extraction.
5. Data normalization.
6. User verification.
7. Structured health-data generation.

The extracted information can then be used by relevant disease-specific models.

### E. Medical RAG Chatbot

One of GeneGuard 2.0's key features is its medical Retrieval-Augmented Generation chatbot.

It uses medical reference material from the Gale Encyclopedia of Medicine.

Instead of fine-tuning an LLM on the entire encyclopedia, it uses a retrieval pipeline:

1. Extract text from the medical reference.
2. Split the content into smaller chunks.
3. Generate embeddings using Hugging Face's `all-MiniLM-L6-v2`.
4. Store 384-dimensional embeddings in Pinecone.
5. Retrieve relevant information through semantic search.
6. Use the retrieved context with an OpenAI LLM.
7. Generate an informative response.

The pipeline uses LangChain, vector embeddings, Pinecone and cosine similarity.

### F. AI-Based Interpretation

GeneGuard uses Gemini as an interpretation layer for explaining model outputs.

Gemini does not replace the numerical machine learning models.

For medical knowledge questions, the separate RAG pipeline retrieves relevant context and uses an OpenAI LLM to generate responses.

### G. Offline Machine Learning

An important architectural feature is local machine learning inference.

Trained model artifacts are stored within the project, allowing the core prediction layer to run locally once the application and its dependencies are installed.

Cloud-based features such as Pinecone retrieval, Gemini interpretation and OpenAI generation still require internet access.

## 4. Machine Learning Approach

GeneGuard uses independent modelling pipelines for different prediction tasks.

### Cardiovascular Model

A tuned Random Forest classifier is used.

Recorded configuration:

- n_estimators: 200
- max_depth: 10
- min_samples_leaf: 2
- min_samples_split: 2

Recorded evaluation results:

- Accuracy: 73.90%
- Precision: 77.44%
- Recall: 66.51%
- F1 Score: 71.56%
- ROC-AUC: 80.22%

These are prototype evaluation results, not clinical validation.

### Other Models

Separate pipelines are maintained for:
- Metabolic disease.
- Hypertension.
- Thyroid disease.
- Hereditary cancer.

Their performance should be reported only when supported by the relevant evaluation results.

## 5. Technology Stack

### Programming and Data Science
- Python
- Pandas
- NumPy
- Scikit-learn

### Machine Learning
- Random Forest
- Extra Trees
- LightGBM
- TensorFlow/Keras
- SHAP

### Generative AI and RAG
- LangChain
- Pinecone
- Hugging Face
- all-MiniLM-L6-v2
- OpenAI API
- Gemini API
- Vector Embeddings
- Semantic Search
- Cosine Similarity

### Application Development
- React
- Flask
- Python APIs

### Deployment
- Vercel
- Local model execution

## 6. Architecture

GeneGuard separates different AI components into independent layers:

1. Disease-specific ML models generate numerical prediction outputs.
2. The Family Risk Engine handles family-aware calculations.
3. Gemini provides interpretation of supported model outputs.
4. The Medical RAG pipeline retrieves medical reference information and generates answers through an OpenAI LLM.

This separation helps prevent the generative AI layer from replacing the actual numerical prediction systems.

## 7. My Work

I worked on developing GeneGuard as an integrated AI/ML application.

My work involves exploring and implementing:

- Disease-specific machine learning pipelines.
- Health-data processing and feature preparation.
- Model training and evaluation.
- Medical RAG architecture.
- Vector embeddings and semantic retrieval.
- Integration of AI services.
- Explainable AI.
- Full-stack application functionality.

The project brings together machine learning, data processing, generative AI and software development.

## 8. Technical Challenges

Some of the interesting engineering challenges include:

- Maintaining separate feature schemas for different disease models.
- Handling missing and unknown health information.
- Integrating multiple prediction pipelines into one application.
- Extracting structured information from medical documents.
- Building a searchable medical knowledge base.
- Connecting vector retrieval with LLM generation.
- Supporting local inference while keeping cloud-dependent AI features separate.

## 9. What I Learned

Working on GeneGuard helped me explore:

- Designing multiple independent ML pipelines.
- Machine learning evaluation and model integration.
- Explainable AI techniques.
- Building RAG applications.
- Vector databases and semantic search.
- Connecting LLMs with retrieved knowledge.
- Medical document extraction workflows.
- Integrating AI into a full-stack application.
- Separating numerical ML inference from generative AI.

## 10. Project Links

GitHub Repository:
https://github.com/Akshat-vishwakarm/GeneGuard-2.0

Live Demo:
https://gene-guard-2-0.vercel.app/

## 11. Future Vision

I want to continue improving GeneGuard by making its ML pipelines more reliable, improving the quality of medical knowledge retrieval, strengthening explainability and making the overall platform more robust.

## 12. Responsible AI Disclaimer

GeneGuard is an experimental research and educational project.

Its predictions and chatbot responses are not medical diagnoses and should not replace qualified medical professionals, clinical testing or professional medical advice.