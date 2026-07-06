import argparse
import json
import os
from pathlib import Path


def generate_synthetic_queries(chunks: list[dict]) -> list[dict]:
    """Generate synthetic queries for each chunk using Inverse-HyDE."""
    results = []
    for chunk in chunks:
        original = chunk.get("original_content") or chunk.get("content") or ""
        snippet = original[:30]
        query = f"What is the context regarding: {snippet}...?"
        results.append(
            {
                "chunk_id": chunk.get("id"),
                "synthetic_query": query,
                "chunk_content": chunk.get("content") or original,
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description="Generate Inverse-HyDE queries")
    parser.add_argument("input", help="Path to enriched chunks JSON")
    parser.add_argument("--output_dir", default="./output", help="Output directory")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: {args.input} not found.")
        return

    with open(args.input, encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Running Inverse-HyDE for {len(chunks)} chunks...")
    queries = generate_synthetic_queries(chunks)

    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"{Path(args.input).stem}_queries.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2)

    print(f"Synthetic queries saved to {out_file}")


if __name__ == "__main__":
    main()
