# Enterprise Q&A Assistant with RAG

A lightweight, privacy-aware **Retrieval-Augmented Generation (RAG)** system for answering domain-specific questions using internal enterprise documents. Built with **Flan-T5-small**, **LangChain**, **FAISS**, and **Gradio**—designed to run on CPU with minimal resources while reducing hallucinations through grounded retrieval.


## Features

- **Semantic Search**: Embed documents using `all-MiniLM-L6-v2` and index with **FAISS**  
- **Grounded Answers**: Answers are generated **only from retrieved internal documents**—no external knowledge  
- **Low Resource Usage**: Runs on CPU (~1.5 GB RAM); optional 4-bit quantization via `bitsandbytes`  
- **User-Friendly UI**: Interactive **Gradio** web interface with auto-expanding answer and source fields  
- **Easy to Customize**: Drop in your `.txt` policy documents and start asking questions  
- **No Login Required**: Uses open, public models (`google/flan-t5-small`)


## Project Structure

```
enterprise-qa-rag/
├── app.py                  # Gradio web interface
├── rag_pipeline.py         # RAG logic with Flan-T5-small
├── ingest.py               # Document ingestion & FAISS indexing
├── requirements.txt        # Python dependencies
├── documents/              # Place your internal .txt files here
│   ├── hr_policy.txt
│   ├── it_security.txt
│   └── ...
└── vectorstore/            # FAISS index (auto-generated)
    ├── index.faiss
    └── index.pkl
```


## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/ankith2104/Enterprise-QA-RAG.git
cd Enterprise-QA-RAG
pip install -r requirements.txt
```

### 2. Add Your Documents

Place your internal policy documents as `.txt` files in the `documents/` folder.  
Example files are included for testing.

### 3. Ingest Documents

Build the FAISS vector index:

```bash
python ingest.py
```


### 4. Launch the Web App

```bash
python app.py
```

Open your browser to `http://localhost:7860` and start asking questions!


## Configuration Tips

### For Better Answers:
- Use **short, factual documents** (e.g., policies, FAQs, SOPs)
- Set `chunk_size=300–350` and `chunk_overlap=50` in `ingest.py` (optimized for Flan-T5)
- Retrieve **4–5 chunks** (`k=4`) for complex questions (configured in `rag_pipeline.py`)


## Privacy & Security

- **All data stays local**: No documents or queries leave your machine  
- **No cloud APIs**: Entire pipeline runs offline  
- **No model fine-tuning**: Uses pre-trained Flan-T5—no risk of data leakage during training

Ideal for sensitive environments.


## Limitations

- **Flan-T5-small** is less fluent than larger models but highly factual when grounded  
- Max input context: **512 tokens** → answers may be concise  
- Only supports `.txt` files by default (extend with `PyPDFLoader` for PDFs)


## License

This project is licensed under the **MIT License**.

