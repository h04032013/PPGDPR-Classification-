import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
import numpy as np

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed each sentence in a PPGDPR JSON file with an Ollama embedding model")
    parser.add_argument("--input_json", type=Path, required=True, help="JSON from the preprocessing/slicing scripts")
    #Begin AI Assisted Code Claude Sonnet 5.5: "[Give original embedding script] If I make a field which will be the sentence's embeddings in a JSON file using  embeddinggemma with ollama for this, will saving the embeddings for each sentnce be too much?"
    parser.add_argument("--output_npz", type=Path, required=True, help="Output .npz (embeddings + labels + record_index + filename)")
    #End AI Assisted Code
    parser.add_argument("--model", type=str, default="embeddinggemma", help="Ollama model name (default: embeddinggemma)")
    parser.add_argument("--host", type=str, default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument("--dim", type=int, default=None, help="Optional Matryoshka truncation (512, 256 or 128); embeddings are re-normalised")
    parser.add_argument("--batch_size", type=int, default=32)
    #this is specific to gemma, may vary based on model
    parser.add_argument("--prompt_prefix", type=str, default="task: classification | query: ", help="Task prefix for Gemma formatting")    
    parser.add_argument("--limit", type=int, default=None, help="Only embed the first N records (quick test)")
    return parser.parse_args()

def load_records(path: Path, limit):
    with path.open(encoding="utf-8") as f:
        records = json.load(f)["records"]
    for i, rec in enumerate(records):
        rec.setdefault("record_index", i)
    return records[:limit] if limit else records

def embed_batch(host: str, model: str, texts: list,) -> np.ndarray:
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/embed", data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, ) as response:
            data = json.load(response)
    except urllib.error.HTTPError as e:
        sys.exit(f"Ollama returned HTTP {e.code}: {e.read().decode('utf-8', 'ignore')}\n"
                 f"If the model is missing, run: ollama pull {model}")
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach Ollama at {host} ({e.reason}). Is it running? (ollama serve)")

    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    if len(embeddings) != len(texts):
        raise RuntimeError(f"Sent {len(texts)} texts but got {len(embeddings)} embeddings back")
    return embeddings

def normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)

def main() -> None:
    args = parse_args()
    records = load_records(args.input_json, args.limit)
    texts = [ args.prompt_prefix + (r["sentence"] or "") for r in records]

    chunks = []
    for start in range(0, len(texts), args.batch_size):
        chunks.append(embed_batch(args.host, args.model, texts[start:start + args.batch_size],))
        done = min(start + args.batch_size, len(texts))
        print(f"\rEmbedded {done}/{len(texts)}", end="", flush=True)
    print()

    embeddings = np.vstack(chunks)
    if args.dim is not None:
        if args.dim > embeddings.shape[1]:
            sys.exit(f"--dim {args.dim} is larger than the model's output size {embeddings.shape[1]}")
        embeddings = embeddings[:, :args.dim]
    embeddings = normalize(embeddings).astype(np.float32)

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        embeddings=embeddings,
        label=np.array([str(r["label"]) for r in records]),
        record_index=np.array([r["record_index"] for r in records], dtype=np.int64),
        filename=np.array([r["filename"] for r in records]),
        model=np.array(args.model),
        prompt_prefix = np.array(args.prompt_prefix)
    )
    size_mb = args.output_npz.stat().st_size / 1e6
    print(f"Saved {embeddings.shape} float32 embeddings to {args.output_npz} ({size_mb:.1f} MB)")

if __name__ == "__main__":
    main()