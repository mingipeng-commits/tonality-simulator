#!/usr/bin/env python3
"""
Step 2: Build a TF-IDF based vector search engine from 436 posts.
Uses character n-grams (bigrams/trigrams) which work well for Chinese without word segmentation.
Stores everything in a single pickle file — no external model download needed.
"""

import os
import re
import json
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POSTS_DIR = "/sessions/zealous-funny-ramanujan/mnt/Facebook/extracted_posts"
DB_PATH = "/sessions/zealous-funny-ramanujan/vectordb.pkl"


def load_posts(posts_dir):
    posts = []
    for fname in sorted(os.listdir(posts_dir)):
        if not fname.endswith('.txt'):
            continue
        filepath = os.path.join(posts_dir, fname)
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        date = lines[0].strip().replace("發文日期: ", "") if lines else ""
        content = ''.join(lines[3:]).strip()

        # Skip generic header lines
        content_lines = content.split('\n')
        if content_lines and content_lines[0].strip() in ['相片', '手機上傳', '點擊觀看影片：']:
            content = '\n'.join(content_lines[1:]).strip()

        if content:
            posts.append({
                'filename': fname,
                'date': date,
                'content': content,
            })
    return posts


def chunk_text(text, max_chars=800, overlap=100):
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    chunks = []
    current = []
    current_len = 0

    for para in paragraphs:
        if current_len + len(para) > max_chars and current:
            chunks.append('\n'.join(current))
            if len(current) > 1:
                current = [current[-1]]
                current_len = len(current[0])
            else:
                current = []
                current_len = 0
        current.append(para)
        current_len += len(para)

    if current:
        chunks.append('\n'.join(current))
    return chunks if chunks else [text[:max_chars]]


# Load posts
print("Loading posts...")
posts = load_posts(POSTS_DIR)
print(f"Loaded {len(posts)} posts")

# Build chunks
print("Chunking posts...")
all_chunks = []
chunk_metadata = []

for post in posts:
    if len(post['content']) > 1000:
        chunks = chunk_text(post['content'])
    else:
        chunks = [post['content']]

    for ci, chunk in enumerate(chunks):
        all_chunks.append(chunk)
        chunk_metadata.append({
            'filename': post['filename'],
            'date': post['date'],
            'chunk_index': ci,
            'total_chunks': len(chunks),
        })

print(f"Total chunks: {len(all_chunks)}")

# Build TF-IDF vectorizer using character n-grams (works great for Chinese)
print("Building TF-IDF vectors with character n-grams...")
vectorizer = TfidfVectorizer(
    analyzer='char',
    ngram_range=(2, 4),  # bigrams to 4-grams of characters
    max_features=50000,
    sublinear_tf=True,
    min_df=2,
    max_df=0.95,
)

tfidf_matrix = vectorizer.fit_transform(all_chunks)
print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

# Save everything
print(f"Saving to {DB_PATH}...")
db = {
    'vectorizer': vectorizer,
    'tfidf_matrix': tfidf_matrix,
    'chunks': all_chunks,
    'metadata': chunk_metadata,
}
with open(DB_PATH, 'wb') as f:
    pickle.dump(db, f)

print(f"Database saved ({os.path.getsize(DB_PATH) / 1024 / 1024:.1f} MB)")

# Test queries
print("\n--- Test Queries ---")
test_queries = [
    "電動車充電站的未來發展",
    "品牌行銷策略",
    "日本旅行美食推薦",
    "AI 人工智慧對工作的影響",
]

for query in test_queries:
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, tfidf_matrix)[0]
    top_indices = np.argsort(similarities)[::-1][:3]

    print(f"\nQuery: '{query}'")
    for rank, idx in enumerate(top_indices):
        meta = chunk_metadata[idx]
        score = similarities[idx]
        preview = all_chunks[idx][:100].replace('\n', ' ')
        print(f"  #{rank+1} [{score:.3f}] {meta['filename']}: {preview}...")

print("\nDone!")
