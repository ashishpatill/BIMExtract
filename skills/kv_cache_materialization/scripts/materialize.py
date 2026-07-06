import argparse
import hashlib
import json
import os
from pathlib import Path


def materialize_kv_cache(queries: list[dict], *, output_dir: str | None = None) -> list[dict]:
    """Materialize KV-cache keys for chunk queries and optionally persist to disk."""
    cached_states: list[dict] = []

    for item in queries:
        content = item.get("chunk_content") or item.get("content") or ""
        chunk_id = item.get("chunk_id") or item.get("id") or "unknown"
        state_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

        cached_states.append(
            {
                "chunk_id": chunk_id,
                "kv_cache_key": f"kv_{state_hash}",
                "content_length": len(content),
                "status": "materialized",
            }
        )

    if output_dir and cached_states:
        cache_dir = Path(output_dir) / "kv_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        out_file = cache_dir / "materialized_states.json"
        out_file.write_text(json.dumps(cached_states, indent=2), encoding="utf-8")

    return cached_states

def main():
    parser = argparse.ArgumentParser(description="Materialize KV Cache")
    parser.add_argument("input", help="Path to queries JSON")
    parser.add_argument("--output_dir", default="./output", help="Output directory")
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: {args.input} not found.")
        return
        
    with open(args.input, 'r') as f:
        data = json.load(f)
        
    print(f"Materializing KV cache for {len(data)} items...")
    cache_states = materialize_kv_cache(data)
    
    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"{Path(args.input).stem}_kvcache.json")
    with open(out_file, 'w') as f:
        json.dump(cache_states, f, indent=2)
        
    print(f"KV cache states saved to {out_file}")

if __name__ == "__main__":
    main()
