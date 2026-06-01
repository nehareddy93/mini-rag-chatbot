# Mini RAG Chatbot

A simple Retrieval-Augmented Generation (RAG) chatbot that answers questions from a PDF document, built as part of a Jupyter Notebook assignment.


## What is RAG?

RAG (Retrieval-Augmented Generation) is a technique that improves LLM answers by first retrieving relevant information from a knowledge source (like a PDF), then passing that context to the language model to generate a grounded, accurate answer — reducing hallucinations compared to using an LLM alone.


## Project Structure

mini-rag-chatbot/
├── rag.ipynb               
├── README.md               
├── requirements.txt        
└── sample_data/
    └── RAG.pdf            
```

## Pipeline Overview

The chatbot implements a 7-step RAG pipeline:

1. PDF Extraction — Reads and extracts text from a PDF using `pypdf`
2. Text Chunking — Splits text into overlapping chunks using `RecursiveCharacterTextSplitter`
3. Embeddings Generation — Converts chunks to dense vectors using `sentence-transformers/all-MiniLM-L6-v2`
4. Vector Storage — Stores embeddings in a FAISS index for fast similarity search
5. Semantic Retrieval — Finds the top-5 most relevant chunks for a given question
6. Prompt Engineering — Builds a context-aware prompt with retrieved chunks
7. Answer Generation — Generates a final answer using `google/flan-t5-base`


## Tech Stack

| Component | Library / Model |
|---|---|
| PDF Extraction | `pypdf` |
| Text Splitting | `langchain-text-splitters` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | `FAISS` (via `langchain-community`) |
| LLM | `google/flan-t5-base` (via `transformers`) |
| Framework | `LangChain` |


## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/mini-rag-chatbot.git
cd mini-rag-chatbot
```

### 2. Create a virtual environment (optional but recommended)

```bash
python -m venv venv
source venv/bin/activate        
venv\Scripts\activate          
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your PDF

Place your PDF file inside the `sample_data/` folder and update the filename in the notebook:

```python
pdf = PdfReader("sample_data/YOUR_FILE.pdf")
```

### 5. Run the notebook

Open `rag.ipynb` in Jupyter or VS Code and run all cells top to bottom.

---

## How to Use

Once all cells are executed, the chatbot loop starts automatically:

```
Ask a question (or type 'exit' to quit): What is RAG?

Answer: RAG stands for Retrieval-Augmented Generation. It combines a retrieval
component with a language model to generate answers grounded in external knowledge.

------------------------------------------------------------
Ask a question (or type 'exit' to quit): exit
Goodbye!
```

---

## Learning Outcomes

By completing this project, the following concepts were learned and implemented:

- PDF text extraction
- Text chunking strategies with overlap
- Generating and storing vector embeddings
- Semantic similarity search with FAISS
- Prompt engineering for instruction-tuned LLMs
- End-to-end RAG pipeline construction

---

## Requirements

See `requirements.txt` for the full list. Key packages:

```
pypdf
langchain
langchain-community
langchain-huggingface
langchain-text-splitters
faiss-cpu
sentence-transformers
transformers
torch
accelerate
python-dotenv
```