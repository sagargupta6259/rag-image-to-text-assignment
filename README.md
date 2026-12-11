# RAG Assignment · Image-to-Text Hybrid RAG Pipeline

An end-to-end **Image-to-Text Retrieval-Augmented Generation (RAG)** assistant over scanned PDF documents (`>= 10` pages) whose text resides strictly inside rasterized page images (`0` embedded text-layer characters per page).

---

## Pipeline Architecture

```mermaid
flowchart LR
    subgraph Indexing["INDEXING (BUILD ONCE)"]
        A["Scanned PDF (14 Image Pages @ 300 DPI)"] --> B["1. Load & Extract (PyTesseract OCR + Page #)"]
        B --> C["2. Clean (ONLY 5 Required Topics)"]
        C --> D["3. Semantic Chunking (SBERT Cosine Breakpoints)"]
        D --> E["4. Embed (SentenceTransformer all-MiniLM-L6-v2)"]
        E --> F["5. Vector Store (ChromaDB)"]
    end

    subgraph Query["QUERY TIME (EVERY QUESTION)"]
        Q["User Problem Question"] --> G["6. Hybrid Search (BM25 + Dense -> RRF Top-3)"]
        F --> G
        G --> H["7. Generate Answer (Context-Only + [Page X] Citation + Refusal)"]
    end

    subgraph Eval["EVALUATION (ONLY 5 METRICS @ K = 3)"]
        T["golden_test_set.csv"] --> I["8. Naive Dense Top-3 vs Required Hybrid Pipeline"]
        I --> M["Hit Rate@3 | MRR | Answer Correctness | Faithfulness | Refusal Rate"]
    end
```

---

## Deliverables & Repository Structure

| File | Description |
| :--- | :--- |
| `Terminal_Output_Screenshots.docx` | **Ready for Google Drive**: Word document containing terminal screenshots of every step (`STEP 0`–`STEP 8`). |
| `Terminal_Output_Screenshots.pdf` | **Ready for Google Drive**: PDF version of all terminal output screenshots (`STEP 0`–`STEP 8`). |
| `screenshots/` | Individual high-DPI macOS Terminal PNG screenshots (`01` through `06`) for every step. |
| `main.py` | Main CLI runner. Executes Steps 0–8 from a fresh start, runs 3 demo questions (+1 live instructor question), and saves `terminal_output.txt` and `results.csv`. |
| `rag_pipeline.py` | Core implementation of PyTesseract OCR, strictly the 5 required cleaning steps, SBERT semantic chunking, ChromaDB vector database, Hybrid Search (`BM25 + Dense + RRF`, `Top K=3`), grounded generation/refusal, and strictly the 5 required evaluation metrics. |
| `prepare_scanned_pdf.py` | Generates `data/graphs_course_scanned.pdf` (14 image-only scanned pages at 300 DPI). |
| `generate_screenshot_docs.py` | Renders `terminal_output.txt` into terminal screenshots and builds `.docx` and `.pdf` submission docs. |
| `data/graphs_course_scanned.pdf` | 14-page 300-DPI scanned image PDF (*Graphs and Graph Algorithms*). |
| `golden_test_set.csv` | Golden evaluation benchmark (15 questions: 10 answerable + 5 out-of-document refusal tests). |
| `results.csv` | Detailed per-question evaluation output across both pipelines. |
| `terminal_output.txt` | Raw captured terminal output across `STEP 0` through `STEP 8`. |

---

## How to Run from a Fresh Start

```bash
# Install prerequisites (macOS)
brew install tesseract
pip install -r requirements.txt

# Run full pipeline (Steps 0-8)
python3 main.py

# Live Demo Mode (prompts interactively for the +1 instructor question)
python3 main.py --interactive

# Regenerate terminal screenshots + Word/PDF documents
python3 generate_screenshot_docs.py
```

---

## Step 8 Evaluation Results (5 Required Metrics at `K = 3`)

| Pipeline | Hit Rate @ 3 | MRR @ 3 | Answer Correctness | Faithfulness | Refusal Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Naive RAG Baseline (Plain Top-3 Dense)** | `1.0000` | `1.0000` | `0.5055` | `0.8667` | `0.6000` |
| **B. Required Pipeline (Hybrid BM25 + Dense + RRF)** | **`1.0000`** | **`1.0000`** | **`0.5859`** | **`1.0000`** | **`1.0000`** |
