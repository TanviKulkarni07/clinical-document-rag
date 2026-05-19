#!/usr/bin/env python3
import argparse
import json
import os
import sys
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_text_from_page(page):
    if hasattr(page, "extract_text"):
        return page.extract_text() or ""
    if hasattr(page, "get_text"):
        return page.get_text() or ""
    raise RuntimeError("PDF page object does not support text extraction")


def read_pdf(pdf_path: Path) -> dict:

    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = extract_text_from_page(page)
        pages.append(
            {
                "page_number": page_number,
                "text": text,
            }
        )

    metadata = {}
    if hasattr(reader, "metadata") and reader.metadata is not None:
        metadata = {k: v for k, v in reader.metadata.items() if v is not None}

    return {
        "source": str(pdf_path.resolve()),
        "num_pages": len(reader.pages),
        "metadata": metadata,
        "pages": pages,
    }


def write_json(data: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vectorize a parsed PDF JSON file into embeddings & "
        "Retrieve the most relevant page(s) from the vectorized JSON document"
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default="../data/SAP_005.pdf",
        help="Path to the PDF file to parse. Defaults to data/SAP_005.pdf when run from src/.",
    )
    parser.add_argument(
        "--json_path",
        "-i",
        default="../data/SAP_005.json",
        help="Path to the parsed JSON document.",
    )
    parser.add_argument(
        "--vectorized_output",
        "-o",
        default="../data/SAP_005_embeddings.json",
        help="Path for the output JSON file containing embeddings.",
    )

    parser.add_argument(
        "--query",
        "-q",
        required=True,
        help="The user query to search for in the document embeddings.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top matching pages to return.",
    )

    return parser.parse_args()


def vectorize_json(input_json_path, output_json_path):
    # 1. Load the lightweight, high-performing local embedding model
    print("Loading embedding model...")
    model = SentenceTransformer("google/embeddinggemma-300m")

    # 2. Read your existing parsed JSON file
    with open(input_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Vectorizing document text...")
    # 3. Loop through each page and convert text to a vector embedding
    for page in data["pages"]:
        text_content = page["text"]

        if text_content.strip():  # Verify the page isn't empty
            # Generate the embedding (outputs a NumPy array)
            embedding_vector = model.encode(text_content)

            # Convert the NumPy array to a standard Python list so it can be saved as JSON
            page["embedding"] = embedding_vector.tolist()
        else:
            page["embedding"] = []

    # 4. Save the updated data structure containing the vectors
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

    print(f"Successfully vectorized and saved to {output_json_path}!")


def cosine_similarity(v1, v2):
    # Calculates how close two vectors are in high-dimensional space
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2)


def retrieve_relevant_context(query, vectorized_json_path, top_k=1):
    # 1. Load the same embedding model
    model = SentenceTransformer("google/embeddinggemma-300m")

    # 2. Vectorize the user's incoming question
    query_vector = model.encode(query)

    # 3. Load your vectorized document data
    with open(vectorized_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []

    # 4. Compare the query vector against every page vector
    for page in data["pages"]:
        if page["embedding"]:  # Skip pages with no text/embeddings
            sim_score = cosine_similarity(query_vector, page["embedding"])
            results.append(
                {
                    "page_number": page["page_number"],
                    "content": page["text"],
                    "score": sim_score,
                }
            )

    # Sort results by the highest similarity score
    results.sort(key=lambda x: x["score"], reverse=True)

    # Return the top K matching pages
    return results[:top_k]


def main() -> int:
    args = parse_args()
    pdf_path = Path(args.pdf_path)
    input_path = Path(args.json_path)
    output_path = Path(args.vectorized_output)

    parsed = read_pdf(pdf_path)

    write_json(parsed, input_path)
    vectorize_json(input_path, output_path)

    matches = retrieve_relevant_context(args.query, output_path, top_k=args.top_k)
    for idx, match in enumerate(matches, start=1):
        print(f"Match {idx} | Page {match['page_number']}): | Score: {match['score']:.4f}")
        print(match["content"])
        print("---")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())