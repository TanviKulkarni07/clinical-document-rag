import argparse
import json
import sys
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from typing import Any, Dict, List


def chunk_text(text: str, max_chars: int = 900, overlap: int = 200) -> List[str]:
    """Splits dense text into overlapping blocks to fit embedding token limits

    and prevent cutting sentences or data tables completely in half.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end])
        start += max_chars - overlap
    return chunks


def build_vector_db(pdf_path: str, output_json_path: str) -> None:
    """Reads a PDF, extracts text, breaks it into semantic chunks,

    generates embeddings using all-MiniLM-L6-v2, and saves it to JSON.
    """
    print(f"[*] Initializing PDF Reader for: {pdf_path}")
    try:
        reader = PdfReader(pdf_path)
    except Exception as e:
        print(f"[!] Error reading PDF file: {e}")
        sys.exit(1)

    print("[*] Loading local embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("google/embeddinggemma-300m")

    vector_db = {"document_name": pdf_path, "chunks": []}

    chunk_counter = 0
    print("[*] Processing pages and extracting chunks...")

    for page_idx, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if not page_text or not page_text.strip():
            continue

        # Chunk the page text properly
        page_chunks = chunk_text(page_text.strip(), max_chars=900, overlap=200)

        for chunk in page_chunks:
            chunk_counter += 1
            # Generate the vector embedding array
            embedding = model.encode(chunk).tolist()

            vector_db["chunks"].append(
                {
                    "chunk_id": chunk_counter,
                    "page_number": page_idx + 1,
                    "content": chunk,
                    "embedding": embedding,
                }
            )

    print(f"[*] Writing {chunk_counter} vectorized chunks to {output_json_path}...")
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(vector_db, f, indent=4, ensure_ascii=False)

    print("[+] Vector database built successfully!")


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Calculates spatial similarity between two numeric vectors."""
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


def retrieve_relevant_context(
    query: str, db_json_path: str, top_k: int = 3
) -> List[Dict[str, Any]]:
    """Vectorizes user query and retrieves top K matching entries from JSON."""
    print(f"[*] Loading vector database: {db_json_path}")
    try:
        with open(db_json_path, "r", encoding="utf-8") as f:
            db = json.load(f)
    except Exception as e:
        print(f"[!] Error loading JSON database: {e}")
        sys.exit(1)

    print(f"[*] Encoding query: '{query}'")
    model = SentenceTransformer("google/embeddinggemma-300m")
    query_vector = model.encode(query)

    rankings = []
    for chunk in db["chunks"]:
        score = cosine_similarity(query_vector, chunk["embedding"])
        rankings.append(
            {
                "page_number": chunk["page_number"],
                "content": chunk["content"],
                "score": float(score),
            }
        )

    # Sort items based on highest similarity score
    rankings.sort(key=lambda x: x["score"], reverse=True)
    top_matches = rankings[:top_k]

    print(f"\n[+] Top {top_k} Most Relevant Context Chunks Found:\n" + "=" * 50)
    for i, match in enumerate(top_matches):
        print(
            f"\n[Match {i+1}] Page {match['page_number']} | Match Score: {match['score']:.4f}"
        )
        print("-" * 50)
        print(match["content"])
        print("-" * 50)

    return top_matches


def main() -> int:
    parser = argparse.ArgumentParser(description="Medical CRO Document RAG Pipeline")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Parser for building the JSON vector database
    build_parser = subparsers.add_parser(
        "build", help="Parse PDF and build vectorized JSON file."
    )
    build_parser.add_argument("--pdf", required=True, help="Path to input PDF file.")
    build_parser.add_argument(
        "--output", required=True, help="Path to save output JSON vector database."
    )

    # Parser for running query retrieval
    query_parser = subparsers.add_parser(
        "query", help="Query the vectorized JSON file for context matching."
    )
    query_parser.add_argument(
        "--db", required=True, help="Path to the vectorized JSON database file."
    )
    query_parser.add_argument(
        "--query", required=True, help="The search query or question."
    )
    query_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of chunks to retrieve (Default: 3).",
    )

    args = parser.parse_args()

    if args.mode == "build":
        build_vector_db(args.pdf, args.output)
        return 0
    elif args.mode == "query":
        retrieve_relevant_context(args.query, args.db, args.top_k)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
