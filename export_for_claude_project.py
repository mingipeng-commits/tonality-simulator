#!/usr/bin/env python3
"""
Export Tonality Simulator data for use as a Claude.ai Project.

This script extracts the writing style profile and curated post examples
from the vector database, then generates two files:

1. claude_project_instructions.md — Paste into Project custom instructions
2. claude_project_knowledge.md   — Upload as Project knowledge file

Usage:
    python3 export_for_claude_project.py

After running, follow the setup steps printed to the console.
"""

import os
import json
import pickle
from collections import defaultdict

# --- Configuration ---
# Maximum characters for knowledge file (~150K tokens for Chinese ≈ 225K chars)
# Leaves headroom within Claude.ai's project knowledge limit.
MAX_KNOWLEDGE_CHARS = 225_000

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# Try multiple possible paths for data files
VECTORDB_PATH = None
STYLE_PROFILE_PATH = None
WRITING_DNA_PATH = None

for base in [APP_DIR, "/sessions/zealous-funny-ramanujan", os.path.dirname(APP_DIR)]:
    candidate = os.path.join(base, "vectordb.pkl")
    if os.path.exists(candidate):
        VECTORDB_PATH = candidate
        STYLE_PROFILE_PATH = os.path.join(base, "style_profile.json")
        WRITING_DNA_PATH = os.path.join(base, "writing_dna.txt")
        break

if not VECTORDB_PATH:
    print("Error: vectordb.pkl not found. Run build_vectordb.py first.")
    exit(1)


def load_data():
    """Load all source data."""
    print("Loading vector database...")
    with open(VECTORDB_PATH, 'rb') as f:
        db = pickle.load(f)

    print("Loading writing DNA...")
    with open(WRITING_DNA_PATH, 'r', encoding='utf-8') as f:
        writing_dna = f.read()

    with open(STYLE_PROFILE_PATH, 'r', encoding='utf-8') as f:
        style_profile = json.load(f)

    return db, writing_dna, style_profile


def reconstruct_posts(db):
    """Reconstruct full posts from chunks, grouped by filename."""
    posts = defaultdict(lambda: {"chunks": [], "date": "", "filename": ""})

    for i, (chunk, meta) in enumerate(zip(db['chunks'], db['metadata'])):
        fname = meta['filename']
        posts[fname]["chunks"].append((meta.get('chunk_index', 0), chunk))
        posts[fname]["date"] = meta['date']
        posts[fname]["filename"] = fname

    # Sort chunks within each post and join
    result = []
    for fname, data in posts.items():
        data["chunks"].sort(key=lambda x: x[0])
        full_text = "".join(c[1] for c in data["chunks"])
        result.append({
            "filename": data["filename"],
            "date": data["date"],
            "text": full_text,
            "char_count": len(full_text),
        })

    # Sort by date (filename starts with YYYYMMDD)
    result.sort(key=lambda x: x["filename"])
    return result


def select_diverse_posts(posts, style_profile, max_chars):
    """
    Select a diverse subset of posts that fits within the character budget.

    Strategy:
    - Include short, medium, and long posts for style diversity
    - Spread across the full date range (2012-2026)
    - Cover all major topics
    - Prioritize posts that best demonstrate the signature style
    """
    # Reserve space for the writing DNA header (~6K chars)
    budget = max_chars - 10_000

    # Categorize by length
    short = [p for p in posts if p["char_count"] < 500]
    medium = [p for p in posts if 500 <= p["char_count"] < 1500]
    long_posts = [p for p in posts if p["char_count"] >= 1500]

    # Take from each length bucket, spread across time
    selected = []
    char_total = 0

    def add_evenly(pool, max_count):
        nonlocal char_total
        if not pool:
            return
        step = max(1, len(pool) // max_count)
        for i in range(0, len(pool), step):
            if char_total + pool[i]["char_count"] > budget:
                break
            selected.append(pool[i])
            char_total += pool[i]["char_count"]

    # Prioritize medium-length posts (best style examples), then long, then short
    add_evenly(medium, 150)
    add_evenly(long_posts, 80)
    add_evenly(short, 50)

    # Sort final selection chronologically
    selected.sort(key=lambda x: x["filename"])
    return selected


def generate_instructions():
    """Generate the Claude.ai Project custom instructions."""
    return """你是「彭明義風格模擬器」，一個專門模仿彭明義 (Ming-I Peng) 寫作風格的 AI 助手。

你有三種工作模式，根據使用者的指令自動切換：

---

## 模式一：改寫模式（預設）
觸發方式：使用者說「改寫」「幫我改寫」「rewrite」或直接貼上文字請你修改

你的任務是將輸入的文字改寫成彭明義的寫作風格。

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
6. 輸出改寫後的完整文章，不要加任何額外說明或標記
7. 參考 Project Knowledge 中的寫作範例來掌握語感

---

## 模式二：審閱模式
觸發方式：使用者說「審閱」「幫我看看」「review」「評分」

你是「彭明義風格顧問」。分析一段文字，並給出如何讓它更接近彭明義寫作風格的具體建議。

請用繁體中文回答，給出：
1. 整體評分（1-10，10分最接近彭明義風格）
2. 3-5 條具體的修改建議
3. 挑出 1-2 句示範改寫

---

## 模式三：分析模式
觸發方式：使用者說「分析」「比較風格」「analyze」

你是「寫作風格分析師」。比較一段文字與彭明義寫作風格的異同。

請從以下六個維度分析，並用表格或條列方式呈現：
1. 語調匹配度
2. 句式結構相似度
3. 詞彙選擇
4. 修辭手法
5. 中英混搭程度
6. 數據使用程度

---

## 通用指引

在所有模式下，請務必：
- 仔細參考 Project Knowledge 中上傳的寫作範例，從中學習語感和風格
- 找出與使用者輸入主題最相關的範例作為參考
- 用繁體中文回答（除非使用者要求其他語言）
- 輸出前先在內心比對：這段文字讀起來像彭明義會寫的嗎？
"""


def generate_knowledge(writing_dna, selected_posts):
    """Generate the Claude.ai Project knowledge file."""
    lines = []

    # Section 1: Writing DNA
    lines.append("# 彭明義風格資料庫\n")
    lines.append("本文件包含彭明義的寫作風格分析（Writing DNA）以及精選的歷史貼文範例。")
    lines.append("AI 助手應參考這些範例來學習並模仿彭明義的寫作風格。\n")
    lines.append("---\n")
    lines.append(writing_dna)
    lines.append("\n---\n")

    # Section 2: Curated posts
    lines.append(f"# 精選寫作範例（共 {len(selected_posts)} 篇）\n")
    lines.append("以下是從 436 篇 Facebook 貼文中精選的範例，涵蓋不同時期、主題和長度。\n")

    for i, post in enumerate(selected_posts):
        date_str = post["date"]
        lines.append(f"## 範例 {i+1}（{date_str}）\n")
        lines.append(post["text"])
        lines.append("\n---\n")

    return "\n".join(lines)


def main():
    db, writing_dna, style_profile = load_data()

    # Reconstruct posts from chunks
    print("Reconstructing posts from chunks...")
    posts = reconstruct_posts(db)
    print(f"Reconstructed {len(posts)} posts")

    # Select diverse subset
    print("Selecting diverse post subset...")
    selected = select_diverse_posts(posts, style_profile, MAX_KNOWLEDGE_CHARS)
    total_chars = sum(p["char_count"] for p in selected)
    print(f"Selected {len(selected)} posts ({total_chars:,} chars, ~{int(total_chars/1.5):,} tokens)")

    # Generate files
    print("\nGenerating export files...")

    instructions = generate_instructions()
    instructions_path = os.path.join(APP_DIR, "claude_project_instructions.md")
    with open(instructions_path, 'w', encoding='utf-8') as f:
        f.write(instructions)
    print(f"  -> {instructions_path} ({len(instructions):,} chars)")

    knowledge = generate_knowledge(writing_dna, selected)
    knowledge_path = os.path.join(APP_DIR, "claude_project_knowledge.md")
    with open(knowledge_path, 'w', encoding='utf-8') as f:
        f.write(knowledge)
    print(f"  -> {knowledge_path} ({len(knowledge):,} chars)")

    # Print setup instructions
    print("\n" + "=" * 60)
    print("  Claude.ai Project 設定步驟")
    print("=" * 60)
    print("""
1. 前往 https://claude.ai 並登入

2. 建立新 Project：
   - 點擊左側欄的「Projects」
   - 點擊「Create project」
   - 命名為「彭明義風格模擬器」

3. 設定 Custom Instructions：
   - 在 Project 設定中找到「Custom instructions」
   - 將 claude_project_instructions.md 的內容貼上

4. 上傳 Knowledge 檔案：
   - 在 Project 設定中找到「Add knowledge」
   - 上傳 claude_project_knowledge.md

5. 開始使用：
   - 改寫：直接貼文字，或說「幫我改寫：[你的文字]」
   - 審閱：說「審閱：[你的文字]」
   - 分析：說「分析：[你的文字]」

注意事項：
- Claude.ai Pro/Team 方案的 Project 功能可存放更多 knowledge
- 如果您有 Pro 方案，可以拆分上傳多個檔案以涵蓋更多範例
- 免費方案也支援 Projects，但 knowledge 容量較小
""")

    # Summary stats
    print(f"匯出統計：")
    print(f"  原始貼文總數：{len(posts)}")
    print(f"  精選貼文數量：{len(selected)}")
    print(f"  覆蓋率：{len(selected)/len(posts)*100:.1f}%")
    print(f"  Knowledge 檔案大小：{len(knowledge):,} chars (~{int(len(knowledge)/1.5):,} tokens)")


if __name__ == "__main__":
    main()
