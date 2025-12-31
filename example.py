import sys
import feedparser
from datetime import datetime
# IMPORT CORE FROM FILE 1
from hnsw_core import HNSW

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("Please install libraries: pip install sentence-transformers feedparser")
    sys.exit(1)

# --- CONFIGURATION ---
# We aggregate ALL these feeds to get a massive list of live news
FEED_URLS = [
    ("TOP STORIES", "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"),
    ("WORLD",       "https://news.google.com/rss/headlines/section/topic/WORLD"),
    ("BUSINESS",    "https://news.google.com/rss/headlines/section/topic/BUSINESS"),
    ("TECHNOLOGY",  "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY"),
    ("ENTERTAINMENT","https://news.google.com/rss/headlines/section/topic/ENTERTAINMENT"),
    ("SPORTS",      "https://news.google.com/rss/headlines/section/topic/SPORTS"),
    ("SCIENCE",     "https://news.google.com/rss/headlines/section/topic/SCIENCE"),
    ("HEALTH",      "https://news.google.com/rss/headlines/section/topic/HEALTH")
]

def fetch_aggregated_news():
    print(f"\n[LIVE] Aggregating news from {len(FEED_URLS)} global feeds...")
    
    all_articles = []
    seen_titles = set()
    
    for category, url in FEED_URLS:
        print(f" -> Fetching {category}...", end='')
        feed = feedparser.parse(url)
        count = 0
        
        for entry in feed.entries:
            title = entry.title
            # Deduplicate: Don't add if we already saw this headline in "Top Stories"
            if title not in seen_titles:
                seen_titles.add(title)
                # Combine Title + Date for context
                full_text = f"[{category}] {entry.title} ({entry.published})"
                all_articles.append(full_text)
                count += 1
        
        print(f" Got {count} new items.")
        
    print(f"\n[DONE] Total Unique Live Articles: {len(all_articles)}")
    return all_articles

def main():
    print("Initializing Massive Live News Engine...")
    
    # 1. FETCH DATA
    texts = fetch_aggregated_news()
    
    if not texts:
        print("Error: No news found. Check internet connection.")
        sys.exit(1)

    # 2. VECTORIZE
    print("Loading AI Model (Sentence-BERT)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print(f"Vectorizing {len(texts)} articles...")
    embeddings = model.encode(texts)
    vectors = embeddings.tolist()
    
    # 3. BUILD GRAPH
    # m=16, ef=100 is standard for <100k items
    index = HNSW(m=16, ef_construction=100)
    
    print(f"Building HNSW Graph in RAM...")
    for i, vec in enumerate(vectors):
        index.insert(vec, i)
    print(f"[Success] Live Index Ready with {len(texts)} nodes.")

    # 4. SEARCH LOOP
    print("\n" + "="*50)
    print(f" LIVE 2025 NEWS SEARCH (Data from {datetime.now().strftime('%Y-%m-%d %H:%M')})")
    print("="*50)
    
    while True:
        query_text = input("\nEnter search topic (e.g., 'stocks', 'AI', 'football'): ")
        if not query_text: break
        if query_text.lower() in ['exit', 'quit']: break
        
        # Encode Query
        query_vec = model.encode([query_text])[0].tolist()
        
        # Search HNSW
        results = index.knn_search(query_vec, k=5)
        
        print(f"\n--- Top 5 Matches ---")
        for dist, nid in results:
            if nid < len(texts):
                article = texts[nid]
                print(f"[Dist: {dist:.4f}] {article}")
        print("-" * 20)

if __name__ == "__main__":
    main()