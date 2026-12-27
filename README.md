# RAG Pipeline from Scratch

Ask questions about your own documents and get answers from an AI model. This is a learning project that builds a **Retrieval-Augmented Generation (RAG)** pipeline step by step, first in notebooks and then as Python modules.

It uses LangChain, Sentence Transformers, ChromaDB, FAISS and Groq.

## Contents

- [What RAG is](#what-rag-is)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [How each step works](#how-each-step-works)
- [Lessons learned](#lessons-learned)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)
- [Next steps](#next-steps)

## What RAG is

A language model only knows what it was trained on, so it can't answer questions about your private files. RAG solves this by finding the relevant parts of your documents and giving them to the model along with the question.

```mermaid
flowchart LR
    subgraph Indexing
        A[Documents] --> B[Load] --> C[Split into chunks] --> D[Embed] --> E[(Vector store)]
    end
    subgraph Answering
        Q[Question] --> F[Embed question] --> G[Find closest chunks] --> H[Prompt + chunks] --> I[LLM] --> J[Answer]
    end
    E --> G
```

Indexing happens once. Answering happens for every question.

## Project structure

```text
.
├── app.py                      # Entry point: ask a question
├── data/
│   ├── text_files/             # Sample text documents
│   └── pdf/                    # Your own PDFs (not in git)
├── notebook/
│   ├── document.ipynb          # LangChain Documents and loaders
│   ├── pdf_loader.ipynb        # Full RAG pipeline with ChromaDB
│   └── search_pdfs.ipynb       # Hybrid search: exact text + meaning
├── src/complete_agentic_ai_course_03/
│   ├── data_loader.py          # Loads PDF, TXT, CSV, Excel, Word and JSON
│   ├── embedding.py            # Splits documents and creates embeddings
│   ├── vectorstore.py          # FAISS index: build, save, load, query
│   └── search.py               # Retrieves chunks and asks the LLM
├── pyproject.toml
└── requirements.txt
```

The project has two versions of the pipeline:

| | Notebooks | Python modules |
|---|---|---|
| Vector store | ChromaDB | FAISS |
| Saved in | `data/vector_store/` | `faiss_store/` |
| Search | Exact text, then meaning | Meaning only |
| Best for | Learning and experimenting | Running as an app |

## Setup

You need [uv](https://docs.astral.sh/uv/), Python 3.13 and a [Groq API key](https://console.groq.com/keys).

1. Clone the repository, open its folder and install the packages:

   ```bash
   uv sync
   ```

2. Create a `.env` file in the project folder:

   ```text
   GROQ_API_KEY=your_key_here
   ```

3. Put your PDFs in `data/pdf/`. The folder isn't in git, so create it first:

   ```bash
   mkdir -p data/pdf
   ```

The embedding model, `all-MiniLM-L6-v2`, downloads automatically the first time you run the project.

> **Privacy:** embeddings are created on your computer, but the chunks that match your question are sent to Groq to write the answer. Don't index documents you wouldn't want to share with it.

## Usage

### As an app

Set your question in `app.py`:

```python
query = "Your question about your documents"
```

Then run it from the project folder:

```bash
uv run app.py
```

The first run builds `faiss_store/`, and later runs load it. **If you add or remove documents, delete `faiss_store/`** so it gets rebuilt.

### In the notebooks

Open a notebook, choose the `.venv` (Python 3.13) kernel and click **Run All**. Run `pdf_loader.ipynb` before `search_pdfs.ipynb`, because it creates the database that the second one searches.

## How each step works

### 1. Load

Loaders turn files into LangChain `Document` objects. Each has two parts:

- `page_content`: the text
- `metadata`: details such as the file name and page number, used to trace an answer back to its source

A PDF gives one `Document` per page. Scanned PDFs usually come out empty because they contain images rather than text.

### 2. Split

Whole pages can mix several topics, so `RecursiveCharacterTextSplitter` cuts them into smaller chunks. It tries to split at paragraphs first, then lines, then words.

- `chunk_size=1000`: the maximum number of characters per chunk
- `chunk_overlap=200`: the characters repeated between neighbouring chunks, so an idea cut at the edge isn't lost

### 3. Embed

An embedding is a list of numbers that represents the meaning of a text. `all-MiniLM-L6-v2` turns each chunk into 384 numbers, and texts with similar meanings get similar numbers.

Questions must be embedded with the **same model** as the documents, or the numbers can't be compared.

### 4. Store

A vector store saves the embeddings and quickly finds the ones closest to a question.

- **ChromaDB** stores text, metadata and embeddings together.
- **FAISS** stores only the embeddings, so this project keeps the text in a separate `metadata.pkl` file.

### 5. Retrieve

The question is embedded, and the store returns the `top_k` closest chunks with a **distance** for each. A smaller distance means a closer match.

### 6. Generate

The chunks and the question go into one prompt, and the LLM answers from that context. The notebook builds this up in three stages:

| Version | What it adds |
|---|---|
| `rag_simple` | A basic answer |
| `rag_advanced` | Sources, a confidence score and a minimum score |
| `AdvancedRAGPipeline` | Citations, question history and a short summary |

## Lessons learned

### Distance is not the same as similarity

The biggest bug in this project was one line:

```python
similarity_score = 1 - distance          # wrong here
similarity_score = 1 - (distance / 2)    # correct here
```

`1 - distance` is right for cosine distance, but ChromaDB uses **squared L2 distance** by default. That made good matches score below zero, and the score threshold then removed them. The search looked broken even though it had found the right pages.

The corrected version equals cosine similarity because this model's embeddings all have a length of 1. Always check which distance your vector store uses.

### Meaning-based search is weak on names and addresses

Embeddings capture meaning, and an address or ID number has very little. A search for one address ranked a different document with a similar address first.

The fix was **hybrid search**: look for the exact text first, then search by meaning.

### Search always returns something

A vector store returns the closest chunks even when none are relevant. A minimum score helps, but if it's too high it hides useful results. In this project, good answers to normal questions often scored only 0.3 to 0.6.

### Re-running a cell can duplicate data

Each chunk was saved under a new random ID, so running the embedding cell again added every chunk again. Search results then filled up with copies of the same text. The cell now empties the collection before adding anything.

### Restart the kernel after big changes

Editing a notebook cell does nothing until you run it. After changing a class, also re-run the cells that create objects from it. When in doubt, use **Restart** and then **Run All**.

### The newest Python isn't always the best choice

Python 3.15 was too new for some packages. The installer silently picked a very old ChromaDB that crashed on import. Python 3.13 fixed it.

### LangChain imports have moved

Older tutorials use paths that no longer work:

| Old import | Current import |
|---|---|
| `langchain.text_splitter` | `langchain_text_splitters` |
| `langchain.document_loaders` | `langchain_community.document_loaders` |
| `langchain.schema` (for `Document`) | `langchain_core.documents` |
| `langchain.prompts` | `langchain_core.prompts` |
| `langchain_community.vectorstores` (for `Chroma`) | `langchain_chroma` |
| `langchain_community.embeddings` (for `HuggingFaceEmbeddings`) | `langchain_huggingface` |

### Don't call `.format()` on an f-string

An f-string has already filled in its values. Calling `.format()` on it again can crash if a document contains `{` or `}`. Send the prompt as it is:

```python
response = llm.invoke(prompt)
```

### Notebooks can leak private data

Notebooks save their output, so text from private PDFs can end up on GitHub even when the PDFs are ignored. Before committing:

- Click **Clear All Outputs** and save.
- Keep API keys in `.env`, never in code.
- Check `git status` before every commit.
- Ignore vector stores too, because they contain the text of your documents.

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `faiss-cpu` won't install on macOS 14 | Version 1.16.1 needs macOS 15 | Use `faiss-cpu<1.16`, as this project does |
| `language version 3.2 which is incompatible with this OS` | This PyTorch version can't use the GPU on macOS 14 | Pass `device="cpu"` to `SentenceTransformer` |
| Python crashes with no error message on macOS | `faiss` was loaded before PyTorch | Import `sentence_transformers` before `faiss` |
| `could not open faiss_store/faiss.index` | The store was loaded before it was built | Use `RAGSearch()`, which builds it if needed |
| `ModuleNotFoundError` in a notebook | Wrong or outdated kernel | Choose the `.venv` kernel and restart |
| `NameError: name '...' is not defined` | An earlier cell wasn't run | Click **Run All** |
| A script prints nothing | A typo in the last block | Use `if __name__ == "__main__":` |
| New documents don't show up | The app loaded the old saved index | Delete `faiss_store/` and run it again |

## Known limitations

- The app searches by meaning only. Hybrid search is only in the notebooks.
- The app has no minimum score, so an unrelated question still gets a summary of the closest chunks.
- `app.py` doesn't show which file or page an answer came from, because the FAISS version saves only the text.
- In `AdvancedRAGPipeline`, `stream=True` prints the prompt rather than streaming the answer, and it still calls `.format()` on an f-string.
- Page numbers in the notebook's sources and citations start at 0.
- Word, Excel and JSON files need extra packages that aren't installed, and JSON also needs a `jq_schema` setting in `data_loader.py`.
- `langchain-community`, used for loading files, is no longer actively maintained.
- `metadata.pkl` is a pickle file. Only load ones you created, because a pickle file from someone else can run harmful code.

## Next steps

- [ ] Add hybrid search and a minimum score to the app
- [ ] Save file names and page numbers in FAISS, and show sources with each answer
- [ ] Stream the real answer from the LLM
- [ ] Take the question from the command line or a web page
- [ ] Update the index when documents change, without a full rebuild
- [ ] Measure answer quality with a set of test questions
