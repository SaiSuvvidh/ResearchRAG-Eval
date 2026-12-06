"""Download the reproducible seed corpus of research papers from arXiv."""

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path("data/raw_pdfs")
IDS = {
    "rag_lewis": "2005.11401",
    "dpr": "2004.04906",
    "bert": "1810.04805",
    "sbert": "1908.10084",
    "realm": "2002.08909",
    "colbert": "2004.12832",
    "contriever": "2112.09118",
    "self_rag": "2310.11511",
    "rag_survey": "2312.10997",
    "ragas": "2309.15217",
    "fid": "2007.01282",
    "retro": "2112.04426",
    "bert_rerank": "1901.04085",
    "beir": "2104.08663",
    "hyde": "2212.10496",
    "lost_in_middle": "2307.03172",
    "crag": "2401.15884",
    "query_rewrite_rag": "2305.14283",
    "bge_cpack": "2309.07597",
    "mteb": "2210.07316",
    "colbertv2": "2112.01488",
    "minilm": "2002.10957",
    "raft": "2403.10131",
    "graphrag": "2404.16130",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, arxiv_id in IDS.items():
        dest = OUT / f"{name}.pdf"
        if dest.exists():
            continue

        request = urllib.request.Request(
            f"https://arxiv.org/pdf/{arxiv_id}.pdf",
            headers={"User-Agent": "researchrag-eval/0.1"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                dest.write_bytes(response.read())
            print("ok  ", name)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print("FAIL", name, exc, file=sys.stderr)
        time.sleep(3)


if __name__ == "__main__":
    main()
