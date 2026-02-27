# 彭明義風格模擬器 — Tonality Simulator

A RAG-powered writing style simulator that rewrites any text in your personal voice, built from 436 Facebook posts spanning 2012–2026.

## How It Works

1. **Style Profile Extraction** — Analyzes all posts to build a "Writing DNA" (vocabulary, sentence structure, rhetorical patterns, bilingual habits)
2. **Vector Search (RAG)** — Uses TF-IDF with character n-grams to find the most similar past posts for any input text
3. **Claude API Rewriting** — Sends the style profile + retrieved examples + input text to Claude, which rewrites in the author's voice

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Build the vector database (only needed once)
# Place your extracted_posts/ folder in the parent directory first
python3 analyze_style.py
python3 build_vectordb.py

# Start the server
python3 app.py
# Open http://localhost:8000
```

## Project Structure

```
tonality_simulator/
├── app.py                 # FastAPI backend (RAG + Claude API)
├── index.html             # Frontend UI
├── analyze_style.py       # Step 1: Extract writing style profile
├── build_vectordb.py      # Step 2: Build vector search database
├── start.sh               # One-click startup script
├── requirements.txt       # Python dependencies
├── .gitignore
├── style_profile.json     # Generated: quantitative style analysis
├── writing_dna.txt        # Generated: natural-language style guide
└── vectordb.pkl           # Generated: TF-IDF vector database (not in git)
```

## Three Modes

- **改寫 Rewrite** — Rewrites input text in the author's style
- **審閱 Review** — Scores text 1-10 for style match with specific suggestions
- **分析 Analyze** — Detailed comparison across 6 style dimensions

## Requirements

- Python 3.9+
- Anthropic API key (for Claude)
- Your extracted Facebook posts in `../extracted_posts/`

## Tech Stack

- **Backend**: FastAPI + scikit-learn (TF-IDF vectors)
- **Frontend**: Vanilla HTML/CSS/JS (no build step)
- **LLM**: Claude API (Anthropic)
- **Search**: TF-IDF with character n-grams (works great for Chinese without word segmentation)
