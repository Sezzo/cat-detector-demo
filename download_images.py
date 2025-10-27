# download_images.py
from icrawler.builtin import BingImageCrawler
from pathlib import Path

OUT = Path("data/raw")

QUERIES = {
    "cat": [
        "cat", "house cat", "tabby cat", "kitten", "close up cat face",
        "cat indoors", "cat sitting", "cat portrait", "cat lying on sofa"
    ],
    "not_cat": [
        "dog", "car", "sofa", "chair", "tree", "house interior", "person portrait",
        "stuffed animal", "lion statue", "tiger toy", "blanket texture", "carpet texture"
    ],
}

PER_QUERY = 150   # 150 * ca. 7 = ~1000 (pro Klasse anpassbar)

def crawl_one(label: str, queries: list[str], per_query: int):
    outdir = OUT / label
    outdir.mkdir(parents=True, exist_ok=True)
    for q in queries:
        crawler = BingImageCrawler(storage={"root_dir": str(outdir)})
        crawler.crawl(keyword=q, max_num=per_query, file_idx_offset="auto",
                      filters={"license": "noncommercial,modify"})
        print(f"[{label}] +{per_query} aus '{q}'")

if __name__ == "__main__":
    for label, queries in QUERIES.items():
        crawl_one(label, queries, PER_QUERY)
    print("Fertig. Dateien liegen unter data/raw/<label>/")
