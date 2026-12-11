"""
Main CLI Runner for RAG Assignment · Image-to-Text Pipeline.
Runs from a fresh start, outputs one formatted block per Step 0-8 as in the
Terminal Output Guide, saves `terminal_output.txt` and `results.csv`, and
supports the 3 demo questions + 1 live question from the instructor.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import platform
import sys
from pathlib import Path

from dotenv import load_dotenv

from rag_pipeline import (
    AnswerResult,
    HybridRetriever,
    LLMBackend,
    RetrievedChunk,
    build_chroma_store,
    clean_pages,
    configure_tesseract,
    embed_chunks,
    evaluate_both_pipelines,
    generate_answer_hybrid,
    get_library_versions,
    load_and_extract_ocr,
    semantic_chunk_pages,
)
from sentence_transformers import SentenceTransformer


DEMO_QUESTIONS = [
    (
        "Every road in my city network has a travel cost of either 0 or 1. "
        "How can I find shortest paths faster than Dijkstra without using a heap?"
    ),
    (
        "I want to detect single critical edges (bridges) and critical vertices "
        "(articulation points) in an undirected graph using DFS tin and low values. "
        "What exact inequality tests each one and why do > and >= differ?"
    ),
    (
        "How do I implement Dinic's maximum flow algorithm using level graphs and "
        "blocking flows, and what is its O(V^2 E) worst-case proof?"
    ),
]


class TeePrinter:
    """Writes every line simultaneously to stdout and terminal_output.txt."""

    def __init__(self, output_file: Path) -> None:
        self.output_file = output_file
        self._buffer: list[str] = []

    def println(self, text: str = "") -> None:
        print(text, flush=True)
        self._buffer.append(text)

    def save(self) -> None:
        self.output_file.write_text("\n".join(self._buffer) + "\n", encoding="utf-8")


def _preview(text: str, limit: int = 72) -> str:
    single = " ".join(text.split())
    return single if len(single) <= limit else single[: limit - 3] + "..."


def _print_retrieval_table(out: TeePrinter, q_label: str, question: str, retrieved: list[RetrievedChunk]) -> None:
    out.println(f"--- {q_label}: {question} ---")
    out.println("Rank | Chunk ID   | Page | Dense Rank | Dense Sim | BM25 Rank | RRF Score | Preview")
    for ch in retrieved:
        d_rk = str(ch.dense_rank) if ch.dense_rank is not None else "-"
        b_rk = str(ch.bm25_rank) if ch.bm25_rank is not None else "-"
        out.println(
            f"{ch.rank:<4} | {ch.chunk_id:<10} | {ch.page_num:<4} | "
            f"{d_rk:<10} | {ch.dense_sim:<9.4f} | {b_rk:<9} | "
            f"{ch.rrf_score:<9.5f} | {_preview(ch.text, 58)}"
        )


def _print_answer_block(out: TeePrinter, q_label: str, res: AnswerResult) -> None:
    status = "REFUSED (Not in document)" if res.refused else f"ANSWERED (Cited: {', '.join(f'Page {p}' for p in res.cited_pages)})"
    out.println(f"[{q_label}] Question : {res.question}")
    out.println(f"Status   : {status} | Max Dense Sim: {res.confidence_sim:.4f} | Term Coverage: {res.term_coverage:.2%}")
    out.println(f"Answer   : {res.answer}")
    out.println("")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="RAG Assignment - Image-to-Text Pipeline (Steps 0-8)")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("data/graphs_course_scanned.pdf"),
        help="Path to scanned PDF (default: data/graphs_course_scanned.pdf)",
    )
    parser.add_argument(
        "--student",
        type=str,
        default=os.getenv("STUDENT_NAME", "Sagar Kumar Gupta (R-001)"),
        help="Student / team name and roll number",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=Path("golden_test_set.csv"),
        help="Path to golden_test_set.csv",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results.csv"),
        help="Output CSV path for Step 8 evaluation results",
    )
    parser.add_argument(
        "--terminal-out",
        type=Path,
        default=Path("terminal_output.txt"),
        help="Output text file capturing terminal blocks for Steps 0-8",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=Path("chroma_db"),
        help="ChromaDB persistence directory",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional limit on number of pages to OCR",
    )
    parser.add_argument(
        "--instructor-question",
        type=str,
        default=None,
        help="Optional +1 live question from the instructor",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt interactively for the +1 instructor question during live demo",
    )
    args = parser.parse_args()

    if not args.pdf.exists():
        sys.exit(f"Error: Scanned PDF not found at {args.pdf}. Run prepare_scanned_pdf.py first.")

    out = TeePrinter(args.terminal_out)
    tess_version = configure_tesseract()
    llm_backend = LLMBackend()
    run_started = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ==================== STEP 0: RUN INFO ====================
    out.println("========== STEP 0: RUN INFO ==========")
    out.println(f"Student / team : {args.student}")
    out.println(f"Document       : {args.pdf.name}")
    out.println(f"Python version : {platform.python_version()}")
    out.println(f"Libraries      : {get_library_versions()}")
    out.println(f"OCR engine     : {tess_version}")
    out.println(f"LLM used       : {llm_backend.description}")
    out.println(f"Run started    : {run_started}")
    out.println("\n")

    # ==================== STEP 1: LOAD & EXTRACT ====================
    pages = load_and_extract_ocr(args.pdf, dpi=300, max_pages=args.max_pages)
    total_raw_chars = sum(p.ocr_chars for p in pages)

    out.println("========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    out.println(f"File: {args.pdf.name}")
    out.println(f"Pages loaded: {len(pages)}")
    out.println("Page | Text layer chars | Images | OCR chars | Method")
    for p in pages:
        out.println(
            f"{p.page_num:<4} | {p.text_layer_chars:<16} | {p.image_count:<6} | "
            f"{p.ocr_chars:<9} | {p.method}"
        )
    out.println(f"Total characters: {total_raw_chars}")
    out.println("\n")

    # ==================== STEP 2: CLEAN ====================
    clean_stats = clean_pages(pages)

    out.println("========== STEP 2: CLEAN ==========")
    out.println(f"Characters before cleaning: {clean_stats.chars_before}")
    out.println(f"Characters after cleaning : {clean_stats.chars_after}")
    out.println("Method                      | Count")
    out.println(f"{'Whitespace Removal':<27} | {clean_stats.whitespace_removal}")
    out.println(f"{'Header and Footer Removal':<27} | {clean_stats.header_footer_removal}")
    out.println(f"{'Page Number Removal':<27} | {clean_stats.page_number_removal}")
    out.println(f"{'Duplicate Text Removal':<27} | {clean_stats.duplicate_text_removal}")
    out.println(f"{'Text Normalization':<27} | {clean_stats.text_normalization}")
    out.println(f"--- Sample BEFORE (page {clean_stats.sample_page}, first 300 characters) ---")
    out.println(clean_stats.sample_before)
    out.println(f"--- Sample AFTER (page {clean_stats.sample_page}, first 300 characters) ---")
    out.println(clean_stats.sample_after)
    out.println("\n")

    # ==================== STEP 3: CHUNK (SEMANTIC CHUNKING) ====================
    sbert_model_name = "all-MiniLM-L6-v2"
    sbert_model = SentenceTransformer(sbert_model_name)
    chunks, sim_threshold = semantic_chunk_pages(
        pages=pages,
        sbert_model=sbert_model,
        source_name=args.pdf.name,
        percentile_breakpoint=25.0,
    )
    char_lengths = [c.char_count for c in chunks]

    out.println("========== STEP 3: CHUNK (SEMANTIC CHUNKING) ==========")
    out.println("Method               : Semantic Chunking (SBERT adjacent sentence cosine similarity)")
    out.println(f"Similarity model     : {sbert_model_name}")
    out.println(f"Breakpoint threshold : {sim_threshold:.4f} (25th percentile cosine similarity)")
    out.println(f"Total chunks created : {len(chunks)}")
    out.println(
        f"Chunk length (chars) : avg={sum(char_lengths)/max(len(char_lengths),1):.1f}, "
        f"min={min(char_lengths, default=0)}, max={max(char_lengths, default=0)}"
    )
    out.println("Chunk ID   | Page | Sentences | Chars | Preview")
    for ch in chunks[:8]:
        out.println(
            f"{ch.chunk_id:<10} | {ch.page_num:<4} | {ch.sentence_count:<9} | "
            f"{ch.char_count:<5} | {_preview(ch.text, 64)}"
        )
    if len(chunks) > 8:
        out.println(f"... ({len(chunks) - 8} additional semantic chunks indexed across pages 1-{len(pages)})")
    out.println("\n")

    # ==================== STEP 4: EMBED ====================
    emb_matrix = embed_chunks(chunks, sbert_model)
    sample_norm = float((emb_matrix[0] ** 2).sum() ** 0.5) if len(emb_matrix) else 0.0
    sample_dims = ", ".join(f"{v:+.4f}" for v in emb_matrix[0][:8]) if len(emb_matrix) else ""

    out.println("========== STEP 4: EMBED (SENTENCE TRANSFORMERS) ==========")
    out.println(f"Embedding model      : sentence-transformers/{sbert_model_name}")
    out.println(f"Chunks embedded      : {emb_matrix.shape[0]}")
    out.println(f"Embedding dimension  : {emb_matrix.shape[1]}")
    out.println(f"L2 normalized        : True (sample norm = {sample_norm:.4f})")
    out.println(f"Sample vector ({chunks[0].chunk_id}, first 8 dims): [{sample_dims}]")
    out.println("\n")

    # ==================== STEP 5: VECTOR STORE (CHROMADB) ====================
    collection_name = "graphs_rag_chunks"
    collection = build_chroma_store(
        chunks=chunks,
        persist_dir=args.chroma_dir,
        collection_name=collection_name,
        fresh_start=True,
    )

    out.println("========== STEP 5: VECTOR STORE (CHROMADB) ==========")
    out.println("Vector store         : ChromaDB (PersistentClient, fresh build)")
    out.println(f"Persist directory    : {args.chroma_dir}")
    out.println(f"Collection name      : {collection_name}")
    out.println("Distance metric      : cosine")
    out.println("Metadata fields      : page, source, sentences, chars")
    out.println(f"Vectors stored       : {collection.count()}")
    out.println("\n")

    # ==================== STEP 6 & STEP 7: RETRIEVE + GENERATE (DEMO QUESTIONS) ====================
    retriever = HybridRetriever(
        chunks=chunks,
        collection=collection,
        sbert_model=sbert_model,
        rrf_k=60,
    )

    questions_to_run = list(DEMO_QUESTIONS)
    if args.instructor_question:
        questions_to_run.append(args.instructor_question)

    out.println("========== STEP 6: RETRIEVE (HYBRID SEARCH: BM25 + DENSE + RRF) ==========")
    out.println("Sparse retriever     : BM25Okapi (rank-bm25)")
    out.println("Dense retriever      : ChromaDB cosine similarity (all-MiniLM-L6-v2)")
    out.println("Fusion algorithm     : Reciprocal Rank Fusion (RRF, k=60)")
    out.println("Top K returned       : 3 chunks per query")
    out.println("")

    demo_results: list[tuple[str, AnswerResult]] = []
    for idx, q_text in enumerate(questions_to_run, start=1):
        label = f"Demo Q{idx}" if idx <= 3 else "Instructor Q4"
        top3 = retriever.retrieve_hybrid_rrf(q_text, top_k=3)
        _print_retrieval_table(out, label, q_text, top3)
        out.println("")
        ans = generate_answer_hybrid(q_text, top3, retriever, sbert_model, llm_backend)
        demo_results.append((label, ans))

    out.println("")
    out.println("========== STEP 7: GENERATE ANSWER (CONTEXT-ONLY + CITATION + REFUSAL) ==========")
    out.println(f"Generator mode       : {llm_backend.description}")
    out.println("Guardrails           : Context-only grounding | Mandatory [Page X] citation | Out-of-doc refusal")
    out.println("")
    for label, ans_res in demo_results:
        _print_answer_block(out, label, ans_res)
    out.println("")

    # ==================== STEP 8: EVALUATION ====================
    naive_metrics, hybrid_metrics, eval_rows = evaluate_both_pipelines(
        golden_csv=args.golden,
        results_csv=args.results,
        retriever=retriever,
        sbert_model=sbert_model,
        llm_backend=llm_backend,
    )

    total_q = len(eval_rows) // 2
    refuse_q = sum(1 for r in eval_rows[:total_q] if r.should_refuse)
    answer_q = total_q - refuse_q

    out.println("========== STEP 8: EVALUATION (K = 3) ==========")
    out.println(f"Golden test set      : {args.golden.name} ({total_q} questions: {answer_q} answerable, {refuse_q} to refuse)")
    out.println(f"Detailed CSV saved   : {args.results.name}")
    out.println("")
    out.println(
        f"{'Pipeline':<44} | {'Hit Rate@3':<10} | {'MRR@3':<8} | "
        f"{'Ans Correct':<11} | {'Faithful':<8} | {'Refusal Rate':<12}"
    )
    out.println("-" * 107)
    for m in (naive_metrics, hybrid_metrics):
        out.println(
            f"{m.name:<44} | {m.hit_rate_at_3:<10.4f} | {m.mrr_at_3:<8.4f} | "
            f"{m.answer_correctness:<11.4f} | {m.faithfulness:<8.4f} | {m.refusal_rate:<12.4f}"
        )
    out.println("")
    out.println("--- Per-Question Comparison (Pipeline A vs Pipeline B) ---")
    out.println("QID | Type   | A:Hit | A:MRR | A:Refused | B:Hit | B:MRR | B:Refused | B:Top-3 Pages")
    naive_rows = eval_rows[:total_q]
    hybrid_rows = eval_rows[total_q:]
    for nr, hr in zip(naive_rows, hybrid_rows):
        qtype = "REFUSE" if hr.should_refuse else "ANSWER"
        a_hit = "-" if nr.should_refuse else f"{nr.hit_at_3:.1f}"
        a_rr = "-" if nr.should_refuse else f"{nr.reciprocal_rank:.2f}"
        b_hit = "-" if hr.should_refuse else f"{hr.hit_at_3:.1f}"
        b_rr = "-" if hr.should_refuse else f"{hr.reciprocal_rank:.2f}"
        b_pages = ",".join(map(str, hr.retrieved_pages))
        out.println(
            f"{hr.question_id:<3} | {qtype:<6} | {a_hit:<5} | {a_rr:<5} | "
            f"{str(nr.refused):<9} | {b_hit:<5} | {b_rr:<5} | "
            f"{str(hr.refused):<9} | [{b_pages}]"
        )

    out.save()

    # Interactive live demo loop for the +1 instructor question if requested
    if args.interactive:
        print("\n========== LIVE DEMO: INSTRUCTOR QUESTION ==========")
        while True:
            try:
                user_q = input("\nAsk a question (or press Enter to exit): ").strip()
            except EOFError:
                break
            if not user_q or user_q.lower() in {"exit", "quit", "q"}:
                break
            top3 = retriever.retrieve_hybrid_rrf(user_q, top_k=3)
            _print_retrieval_table(out, "Instructor Question", user_q, top3)
            print()
            ans = generate_answer_hybrid(user_q, top3, retriever, sbert_model, llm_backend)
            _print_answer_block(out, "Instructor Question", ans)
            out.save()


if __name__ == "__main__":
    main()
