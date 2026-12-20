"""
build_rag_index_set.py — TF-IDF index over the v2 source papers, built in resumable steps.

  python scripts/build_rag_index_set.py --pdf-dir ~/Downloads/mvkg
  python scripts/build_rag_index_set.py --pdf-dir ~/Downloads/mvkg --max-seconds 300

Why not `simple_rag.py index`: that extracts every PDF in one pass, and a couple of the
v2 papers are tens of megabytes, so a single pass can run for many minutes and lose
everything if it is interrupted. Here each PDF's text is cached the moment it is
extracted, so re-running continues from where it stopped. The index it writes is the
same pickle `simple_rag.py query` expects: {"chunks": [...], "tfidf": TFIDFIndex}.

The corpus is deliberately separate from v1's data/rag_index.pkl: v2 asks about nine
specific papers, and retrieving over v1's corpus would score the missing corpus rather
than the retrieval method.
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
from simple_rag import TFIDFIndex, extract_pdf_text, chunk_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", default=None, help="Folder with the v2 source PDFs")
    ap.add_argument("--pdf-list", default=None,
                    help="text file, one PDF path per line (relative to the repo root); instead of --pdf-dir")
    ap.add_argument("--index", default=str(ROOT / "data" / "rag_index_phonons.pkl"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "rag_phonons_text"),
                    help="Where extracted text is cached (one .txt per PDF)")
    ap.add_argument("--chunk-size", type=int, default=1200)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="Stop cleanly after this long; re-run to continue")
    args = ap.parse_args()

    cache = Path(args.cache); cache.mkdir(parents=True, exist_ok=True)
    if args.pdf_list:
        pdfs = sorted((ROOT / l.strip() for l in open(args.pdf_list) if l.strip()), key=lambda p: p.name)
        missing = [p for p in pdfs if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} listed PDFs missing, e.g. {missing[0]}")
    elif args.pdf_dir:
        pdfs = sorted(Path(args.pdf_dir).expanduser().glob("*.pdf"))
    else:
        raise SystemExit("give --pdf-dir or --pdf-list")
    if not pdfs:
        raise SystemExit("no PDFs")

    started = time.monotonic()
    pending = []
    for pdf in pdfs:
        txt = cache / (pdf.stem + ".txt")
        if txt.exists() and txt.stat().st_size > 0:
            continue
        pending.append((pdf, txt))
    print(f"{len(pdfs)} PDFs, {len(pdfs) - len(pending)} already extracted, {len(pending)} to go")

    for pdf, txt in pending:
        if args.max_seconds and time.monotonic() - started > args.max_seconds:
            print("time budget reached — re-run to continue")
            return
        print(f"  extracting {pdf.name} ({pdf.stat().st_size // 1024 // 1024} MB) …",
              end=" ", flush=True)
        t0 = time.monotonic()
        try:
            text = extract_pdf_text(pdf)
        except Exception as e:
            print(f"ERROR: {e}")
            continue
        txt.write_text(text)
        print(f"{len(text)} chars in {time.monotonic() - t0:.0f}s")

    # Only the PDFs in --pdf-dir: a cache shared with an earlier corpus (other file names,
    # other editions) would otherwise leak stale papers into the index.
    ready = sorted(cache / (p.stem + ".txt") for p in pdfs
                   if (cache / (p.stem + ".txt")).exists() and (cache / (p.stem + ".txt")).stat().st_size > 0)
    if len(ready) < len(pdfs):
        print(f"{len(ready)}/{len(pdfs)} extracted — run again to finish before indexing")
        return

    all_chunks = []
    for txt in ready:
        chunks = chunk_text(txt.read_text(), args.chunk_size, args.overlap)
        print(f"  {txt.stem}: {len(chunks)} chunks")
        for i, c in enumerate(chunks):
            all_chunks.append({"text": c, "source_file": txt.stem + ".pdf",
                               "question_id": "V2", "chunk_idx": i})

    print(f"\nTotal chunks: {len(all_chunks)}\nBuilding TF-IDF index …")
    tfidf = TFIDFIndex()
    tfidf.fit([c["text"] for c in all_chunks])
    print(f"Vocabulary size: {len(tfidf.vocab)}")

    out = Path(args.index)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"chunks": all_chunks, "tfidf": tfidf}, f)
    print(f"Index saved to {out} ({out.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
