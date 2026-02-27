#!/usr/bin/env python3
"""
Tonality Simulator — FastAPI backend
Rewrites and reviews text in Ming-I's writing style using RAG + Claude API.
"""

import os
import json
import pickle
import numpy as np
from typing import Optional
from sklearn.metrics.pairwise import cosine_similarity

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import anthropic

# --- Configuration ---
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(APP_DIR)
VECTORDB_PATH = os.path.join(os.path.dirname(PARENT_DIR), "vectordb.pkl")
STYLE_PROFILE_PATH = os.path.join(os.path.dirname(PARENT_DIR), "style_profile.json")
WRITING_DNA_PATH = os.path.join(os.path.dirname(PARENT_DIR), "writing_dna.txt")

# Try multiple possible paths
for base in ["/sessions/zealous-funny-ramanujan", os.path.dirname(PARENT_DIR)]:
    if os.path.exists(os.path.join(base, "vectordb.pkl")):
        VECTORDB_PATH = os.path.join(base, "vectordb.pkl")
        STYLE_PROFILE_PATH = os.path.join(base, "style_profile.json")
        WRITING_DNA_PATH = os.path.join(base, "writing_dna.txt")
        break

# --- Load resources ---
print("Loading vector database...")
with open(VECTORDB_PATH, 'rb') as f:
    db = pickle.load(f)
vectorizer = db['vectorizer']
tfidf_matrix = db['tfidf_matrix']
chunks = db['chunks']
chunk_metadata = db['metadata']
print(f"Loaded {len(chunks)} chunks")

print("Loading writing DNA...")
with open(WRITING_DNA_PATH, 'r', encoding='utf-8') as f:
    writing_dna = f.read()

with open(STYLE_PROFILE_PATH, 'r', encoding='utf-8') as f:
    style_profile = json.load(f)

print("Resources loaded.")

# --- FastAPI app ---
app = FastAPI(title="Tonality Simulator — 彭明義風格模擬器")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Models ---
class TextInput(BaseModel):
    text: str
    mode: str = "rewrite"  # "rewrite", "review", "analyze"
    api_key: str = ""
    num_examples: int = 5
    model: str = "claude-sonnet-4-5-20250929"


class ProfileResponse(BaseModel):
    writing_dna: str
    stats: dict


# --- Helper functions ---
def search_similar(query: str, n: int = 5) -> list:
    """Find the most similar post chunks to the query."""
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, tfidf_matrix)[0]
    top_indices = np.argsort(similarities)[::-1][:n]

    results = []
    for idx in top_indices:
        if similarities[idx] > 0.01:  # minimum threshold
            results.append({
                'text': chunks[idx],
                'score': float(similarities[idx]),
                'filename': chunk_metadata[idx]['filename'],
                'date': chunk_metadata[idx]['date'],
            })
    return results


def build_rewrite_prompt(text: str, examples: list) -> list:
    """Build the Claude API messages for rewriting."""
    # System prompt with writing DNA (truncated to key sections)
    system = """你是「彭明義風格模擬器」。你的任務是將輸入的文字改寫成彭明義的寫作風格。

核心風格特徵：
- 語調：知性、直接、溫暖但不油膩。像一個有深度的朋友在分享見解。
- 句式：偏好中長句，善用逗號串接子句，大量使用括號（）做即時補充說明，像腦中的旁白。
- 詞彙：中英自然混搭，專有名詞和技術術語保留英文，數字要具體精確（不說「很多」，說「120 萬」）。
- 修辭：先觀點後證據，數據導向，穿插個人經驗（「我曾經」「記得當時」），善用比較和反問。
- 常用語：「老實說」「我認為」「值得一提」「問題是」「重點是」「話說回來」「不只是...更是...」「換句話說」。
- 結構：開場直接切入觀點 → 數據+經驗支撐 → 括號旁白調節節奏 → 總結性觀點收尾。
- 禁忌：避免官腔（不說「據悉」「有鑑於此」）、避免空洞讚美、避免過多感嘆號、要有實質內容。

重要規則：
1. 保留原文的核心意思和資訊，但用彭明義的語氣和風格改寫
2. 加入合理的括號補充說明
3. 適當混入英文專有名詞
4. 數字要具體，不要模糊用詞
5. 不要改變事實，只改變表達方式
6. 輸出改寫後的完整文章，不要加任何額外說明或標記"""

    # Add examples from similar posts
    examples_text = ""
    if examples:
        examples_text = "\n\n以下是彭明義過去的寫作範例，請參考這些範例的語氣和風格：\n"
        for i, ex in enumerate(examples[:5]):
            examples_text += f"\n--- 範例 {i+1} ({ex['filename']}) ---\n{ex['text'][:600]}\n"

    messages = [
        {
            "role": "user",
            "content": f"{examples_text}\n\n請將以下文字改寫成彭明義的風格：\n\n{text}"
        }
    ]

    return system, messages


def build_review_prompt(text: str, examples: list) -> tuple:
    """Build the Claude API messages for reviewing."""
    system = """你是「彭明義風格顧問」。你的任務是分析一段文字，並給出如何讓它更接近彭明義寫作風格的具體建議。

彭明義的核心風格：
- 知性直接，溫暖有深度
- 大量使用括號做旁白式補充
- 中英混搭自然（專有名詞用英文）
- 數據導向，數字具體
- 善用「老實說」「問題是」「值得一提」「換句話說」等過渡語
- 長句用逗號串接，有節奏感
- 個人經驗穿插在分析中

請用繁體中文回答，給出：
1. 整體評分（1-10，10分最接近彭明義風格）
2. 3-5 條具體的修改建議
3. 挑出 1-2 句示範改寫"""

    examples_text = ""
    if examples:
        examples_text = "\n\n以下是彭明義的寫作範例供參考：\n"
        for i, ex in enumerate(examples[:3]):
            examples_text += f"\n--- 範例 {i+1} ---\n{ex['text'][:400]}\n"

    messages = [
        {
            "role": "user",
            "content": f"{examples_text}\n\n請分析以下文字，並給出讓它更接近彭明義風格的建議：\n\n{text}"
        }
    ]

    return system, messages


def build_analyze_prompt(text: str, examples: list) -> tuple:
    """Build prompt for style analysis comparison."""
    system = """你是「寫作風格分析師」。你的任務是比較一段文字與彭明義寫作風格的異同。

請從以下維度分析：
1. 語調匹配度
2. 句式結構相似度
3. 詞彙選擇
4. 修辭手法
5. 中英混搭程度
6. 數據使用程度

請用繁體中文回答，給出詳細的風格比較分析。使用表格或條列方式呈現。"""

    examples_text = ""
    if examples:
        examples_text = "\n\n彭明義的寫作範例：\n"
        for i, ex in enumerate(examples[:3]):
            examples_text += f"\n--- 範例 {i+1} ---\n{ex['text'][:400]}\n"

    messages = [
        {
            "role": "user",
            "content": f"{examples_text}\n\n請分析以下文字與彭明義風格的異同：\n\n{text}"
        }
    ]

    return system, messages


# --- API Endpoints ---
@app.get("/")
async def index():
    return FileResponse(os.path.join(APP_DIR, "index.html"))


@app.get("/api/profile")
async def get_profile():
    stats = {
        'total_posts': style_profile.get('total_posts', 0),
        'total_chunks': len(chunks),
        'top_signature_phrases': [
            {'phrase': p[0], 'count': p[1]}
            for p in style_profile.get('rhetorical_patterns', {}).get('signature_phrases', [])[:10]
        ],
        'sentence_structure': style_profile.get('sentence_structure', {}),
        'topic_distribution': style_profile.get('topic_analysis', {}).get('topic_distribution', {}),
    }
    return {"writing_dna": writing_dna, "stats": stats}


@app.post("/api/search")
async def search(input: TextInput):
    """Search for similar posts."""
    results = search_similar(input.text, n=input.num_examples)
    return {"results": results}


@app.post("/api/process")
async def process_text(input: TextInput):
    """Main endpoint: rewrite, review, or analyze text."""
    if not input.api_key:
        raise HTTPException(status_code=400, detail="請提供 Anthropic API Key")

    if not input.text.strip():
        raise HTTPException(status_code=400, detail="請輸入文字")

    # Search for similar posts
    examples = search_similar(input.text, n=input.num_examples)

    # Build prompt based on mode
    if input.mode == "rewrite":
        system, messages = build_rewrite_prompt(input.text, examples)
    elif input.mode == "review":
        system, messages = build_review_prompt(input.text, examples)
    elif input.mode == "analyze":
        system, messages = build_analyze_prompt(input.text, examples)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown mode: {input.mode}")

    # Call Claude API
    try:
        client = anthropic.Anthropic(api_key=input.api_key)
        response = client.messages.create(
            model=input.model,
            max_tokens=4096,
            system=system,
            messages=messages,
        )
        result_text = response.content[0].text
    except anthropic.AuthenticationError:
        raise HTTPException(status_code=401, detail="API Key 無效，請確認你的 Anthropic API Key")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Claude API 錯誤: {str(e)}")

    return {
        "result": result_text,
        "mode": input.mode,
        "similar_posts": [
            {"filename": ex['filename'], "score": round(ex['score'], 3), "preview": ex['text'][:150]}
            for ex in examples[:3]
        ],
        "model_used": input.model,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
