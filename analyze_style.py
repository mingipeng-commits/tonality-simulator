#!/usr/bin/env python3
"""
Step 1: Analyze 436 Facebook posts to extract a comprehensive writing style profile.
This becomes the "Writing DNA" used as a system prompt for Claude.
"""

import os
import re
import json
from collections import Counter

POSTS_DIR = "/sessions/zealous-funny-ramanujan/mnt/Facebook/extracted_posts"
OUTPUT_PROFILE = "/sessions/zealous-funny-ramanujan/style_profile.json"
OUTPUT_DNA = "/sessions/zealous-funny-ramanujan/writing_dna.txt"


def load_posts(posts_dir):
    """Load all posts with metadata."""
    posts = []
    for fname in sorted(os.listdir(posts_dir)):
        if not fname.endswith('.txt'):
            continue
        filepath = os.path.join(posts_dir, fname)
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # Parse metadata
        date_line = lines[0].strip() if len(lines) > 0 else ""
        count_line = lines[1].strip() if len(lines) > 1 else ""

        date = date_line.replace("發文日期: ", "")
        cn_count = 0
        m = re.search(r'(\d+)', count_line)
        if m:
            cn_count = int(m.group(1))

        # Content starts after the separator line
        content = ''.join(lines[3:]).strip()

        posts.append({
            'filename': fname,
            'date': date,
            'chinese_count': cn_count,
            'content': content,
        })
    return posts


def is_chinese(ch):
    return '\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf' or '\uf900' <= ch <= '\ufaff'


def is_chinese_punct(ch):
    return ch in '，。！？、；：「」『』（）—…──～《》〈〉【】'


def analyze_vocabulary(posts):
    """Analyze vocabulary patterns."""
    # Chinese word frequency (bigrams and trigrams as proxy for words)
    bigrams = Counter()
    trigrams = Counter()
    quadgrams = Counter()

    # English word frequency
    english_words = Counter()

    # Punctuation usage
    punct_counter = Counter()

    # Hashtags
    hashtags = Counter()

    for post in posts:
        text = post['content']

        # Chinese n-grams
        chinese_chars = [ch for ch in text if is_chinese(ch)]
        for i in range(len(chinese_chars) - 1):
            bigrams[chinese_chars[i] + chinese_chars[i+1]] += 1
        for i in range(len(chinese_chars) - 2):
            trigrams[chinese_chars[i] + chinese_chars[i+1] + chinese_chars[i+2]] += 1
        for i in range(len(chinese_chars) - 3):
            quadgrams[''.join(chinese_chars[i:i+4])] += 1

        # English words
        eng_matches = re.findall(r'[A-Za-z][A-Za-z\'-]+[A-Za-z]', text)
        for word in eng_matches:
            english_words[word.lower()] += 1

        # Punctuation
        for ch in text:
            if is_chinese_punct(ch) or ch in '!?.,;:()[]{}#@':
                punct_counter[ch] += 1

        # Hashtags
        ht_matches = re.findall(r'#(\S+)', text)
        for ht in ht_matches:
            hashtags[ht] += 1

    return {
        'top_bigrams': bigrams.most_common(100),
        'top_trigrams': trigrams.most_common(100),
        'top_quadgrams': quadgrams.most_common(60),
        'top_english_words': english_words.most_common(100),
        'punctuation_usage': punct_counter.most_common(30),
        'top_hashtags': hashtags.most_common(30),
    }


def analyze_sentence_structure(posts):
    """Analyze sentence patterns."""
    sentence_lengths = []  # in characters
    sentences_per_post = []
    parenthetical_count = 0
    total_posts = len(posts)
    posts_with_numbers = 0
    posts_with_english = 0
    posts_with_links = 0
    posts_with_hashtags = 0

    # Opening patterns
    opening_patterns = Counter()
    # Closing patterns
    closing_patterns = Counter()

    for post in posts:
        text = post['content']

        # Split into sentences
        sentences = re.split(r'[。！？\n]', text)
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 2]
        sentences_per_post.append(len(sentences))

        for sent in sentences:
            sentence_lengths.append(len(sent))

        # Count parentheticals
        parenthetical_count += text.count('（') + text.count('(')

        # Features
        if re.search(r'\d+', text):
            posts_with_numbers += 1
        if re.search(r'[A-Za-z]{3,}', text):
            posts_with_english += 1
        if 'http' in text or 'www' in text:
            posts_with_links += 1
        if '#' in text:
            posts_with_hashtags += 1

        # Opening (first 30 chars of actual content, skip "相片" header)
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        meaningful_start = ""
        for line in lines:
            if line in ['相片', '手機上傳', '點擊觀看影片：']:
                continue
            meaningful_start = line[:60]
            break

        if meaningful_start:
            # Categorize opening style
            if re.match(r'^[#＃]', meaningful_start):
                opening_patterns['hashtag_opening'] += 1
            elif re.match(r'^[\d０-９]', meaningful_start):
                opening_patterns['number_opening'] += 1
            elif re.match(r'^[A-Za-z]', meaningful_start):
                opening_patterns['english_opening'] += 1
            elif re.search(r'[？?]$', meaningful_start[:60]):
                opening_patterns['question_opening'] += 1
            else:
                opening_patterns['narrative_opening'] += 1

        # Closing
        meaningful_end = ""
        for line in reversed(lines):
            if len(line) > 5:
                meaningful_end = line[-60:]
                break
        if meaningful_end:
            if re.search(r'[。]$', meaningful_end):
                closing_patterns['period_ending'] += 1
            elif re.search(r'[！!]$', meaningful_end):
                closing_patterns['exclamation_ending'] += 1
            elif re.search(r'[？?]$', meaningful_end):
                closing_patterns['question_ending'] += 1
            elif re.search(r'[…⋯]', meaningful_end):
                closing_patterns['ellipsis_ending'] += 1
            else:
                closing_patterns['other_ending'] += 1

    avg_sent_len = sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0
    avg_sents_per_post = sum(sentences_per_post) / len(sentences_per_post) if sentences_per_post else 0

    return {
        'avg_sentence_length_chars': round(avg_sent_len, 1),
        'avg_sentences_per_post': round(avg_sents_per_post, 1),
        'avg_parentheticals_per_post': round(parenthetical_count / total_posts, 2),
        'pct_posts_with_numbers': round(posts_with_numbers / total_posts * 100, 1),
        'pct_posts_with_english': round(posts_with_english / total_posts * 100, 1),
        'pct_posts_with_links': round(posts_with_links / total_posts * 100, 1),
        'pct_posts_with_hashtags': round(posts_with_hashtags / total_posts * 100, 1),
        'opening_patterns': dict(opening_patterns.most_common()),
        'closing_patterns': dict(closing_patterns.most_common()),
        'sentence_length_distribution': {
            'under_20': sum(1 for l in sentence_lengths if l < 20),
            '20_to_50': sum(1 for l in sentence_lengths if 20 <= l < 50),
            '50_to_100': sum(1 for l in sentence_lengths if 50 <= l < 100),
            'over_100': sum(1 for l in sentence_lengths if l >= 100),
        }
    }


def analyze_topics(posts):
    """Categorize posts by topic based on keyword detection."""
    topic_keywords = {
        'tech_ev_mobility': ['Tesla', 'Gogoro', '電動', '機車', '電車', '充電', '換電', 'EV', '馬力', '扭力', '續航'],
        'tech_gadgets': ['iPhone', 'iPad', 'Apple', 'Sony', 'Samsung', 'Nokia', '相機', '手機', '鏡頭', 'MacBook', 'DJI', 'Pixel'],
        'tech_ai_digital': ['AI', 'ChatGPT', 'Claude', 'Perplexity', '人工智慧', '演算法', '大語言模型', 'LLM', '自動化'],
        'food_dining': ['餐廳', '美食', '好吃', '料理', '牛肉', '拉麵', '咖啡', '甜點', '漢堡', '燒臘', '鴨', '麵'],
        'travel': ['旅行', '出國', '飯店', '酒店', '機場', '航班', 'hotel', '九州', '日本', '歐洲', '京都', 'JR'],
        'business_career': ['品牌', '行銷', '營銷', '客戶', '市場', '創業', '公司', '產品', '商業', '管理', '團隊', '策略'],
        'personal_life': ['生日', '家人', '孩子', '爸爸', '媽媽', '回憶', '感恩', '新年', '聖誕', '跨年'],
        'social_commentary': ['政策', '政府', '台灣', '社會', '經濟', '選舉', '公民', '能源', '環保'],
    }

    topic_counts = Counter()
    topic_posts = {k: [] for k in topic_keywords}

    for post in posts:
        text = post['content']
        for topic, keywords in topic_keywords.items():
            if any(kw.lower() in text.lower() for kw in keywords):
                topic_counts[topic] += 1
                if len(topic_posts[topic]) < 3:
                    topic_posts[topic].append(post['filename'])

    return {
        'topic_distribution': dict(topic_counts.most_common()),
        'sample_posts_per_topic': {k: v for k, v in topic_posts.items() if v},
    }


def analyze_rhetorical_patterns(posts):
    """Identify rhetorical devices and argument patterns."""
    patterns = {
        'uses_numbered_lists': 0,
        'uses_bullet_points': 0,
        'uses_questions_rhetorically': 0,
        'uses_data_evidence': 0,
        'uses_personal_anecdotes': 0,
        'uses_comparisons': 0,
        'uses_emoji': 0,
        'uses_parenthetical_asides': 0,
    }

    # Signature phrases
    phrase_counter = Counter()
    signature_phrases = [
        '老實說', '說實話', '坦白說', '換句話說', '簡單來說',
        '我認為', '我覺得', '我相信', '我個人', '以我的經驗',
        '值得一提', '不得不說', '話說回來', '有趣的是',
        '問題是', '重點是', '關鍵是', '事實上', '實際上',
        '仔細看', '仔細想', '回頭看', '長遠來看',
        '不只是', '不僅僅', '更重要的是', '最重要的',
        '簡單的說', '白話的說', '用白話說',
        '先說結論', '結論是', '總結一下',
        '舉個例子', '舉例來說', '比方說',
    ]

    for post in posts:
        text = post['content']

        if re.search(r'[1１][\.\、]|[2２][\.\、]|[3３][\.\、]', text):
            patterns['uses_numbered_lists'] += 1
        if '•' in text or '‧' in text or re.search(r'^[-\-]', text, re.MULTILINE):
            patterns['uses_bullet_points'] += 1
        if text.count('？') > 2 or text.count('?') > 2:
            patterns['uses_questions_rhetorically'] += 1
        if re.search(r'\d+%|\d+萬|\d+億|數據|統計|研究|調查', text):
            patterns['uses_data_evidence'] += 1
        if re.search(r'我[曾以前之過去]|記得[那當]時|[想回]起|那[一時年]', text):
            patterns['uses_personal_anecdotes'] += 1
        if re.search(r'相比|比較|對比|而|反觀|相較|不同的是', text):
            patterns['uses_comparisons'] += 1
        if re.search(r'[\U0001F300-\U0001F9FF]|[✨🔥💪👍❤️😂🤔]', text):
            patterns['uses_emoji'] += 1
        if text.count('（') >= 2 or text.count('(') >= 2:
            patterns['uses_parenthetical_asides'] += 1

        for phrase in signature_phrases:
            if phrase in text:
                phrase_counter[phrase] += 1

    total = len(posts)
    pct_patterns = {k: round(v / total * 100, 1) for k, v in patterns.items()}

    return {
        'rhetorical_patterns_pct': pct_patterns,
        'signature_phrases': phrase_counter.most_common(30),
    }


def analyze_bilingual_habits(posts):
    """Analyze how English is mixed into Chinese text."""
    english_in_chinese = Counter()
    mixing_patterns = {
        'brand_names': 0,  # Tesla, Apple, etc.
        'tech_terms': 0,   # EV, AI, GPU, etc.
        'english_phrases': 0,  # full English phrases
        'numbers_with_units': 0,  # 10%, 3,490 元
    }

    for post in posts:
        text = post['content']
        # Find English words/phrases embedded in Chinese
        eng_segments = re.findall(r'[A-Za-z][A-Za-z0-9\s\.\-\']+[A-Za-z0-9]', text)
        for seg in eng_segments:
            seg = seg.strip()
            if len(seg) > 2:
                english_in_chinese[seg.lower()] += 1

        # Patterns
        if re.search(r'[A-Z][a-z]+(?:\s[A-Z][a-z]+)+', text):  # Capitalized phrases
            mixing_patterns['brand_names'] += 1
        if re.search(r'\b[A-Z]{2,}\b', text):  # Acronyms
            mixing_patterns['tech_terms'] += 1
        if re.search(r'[a-z]+\s[a-z]+\s[a-z]+', text):  # lowercase phrases
            mixing_patterns['english_phrases'] += 1
        if re.search(r'\d+[%％]|\d+,\d+|\d+\s*[元塊公里]', text):
            mixing_patterns['numbers_with_units'] += 1

    return {
        'top_english_terms': english_in_chinese.most_common(50),
        'mixing_patterns_count': mixing_patterns,
    }


def generate_writing_dna(profile, posts):
    """Generate the natural-language Writing DNA summary."""

    total = len(posts)
    struct = profile['sentence_structure']
    vocab = profile['vocabulary']
    rhetoric = profile['rhetorical_patterns']
    topics = profile['topic_analysis']
    bilingual = profile['bilingual_habits']

    # Get signature phrases
    sig_phrases = [p[0] for p in rhetoric['signature_phrases'][:15]]

    # Get top English terms
    top_eng = [t[0] for t in bilingual['top_english_terms'][:20]]

    # Topic distribution
    topic_dist = topics['topic_distribution']

    dna = f"""# 彭明義 (Ming-I Peng) — Writing DNA / 寫作風格 DNA

## 基於 {total} 篇 Facebook 貼文分析 (2012–2026)

---

## 1. 核心語調特徵 (Core Tone)

你的寫作風格是**知性的專業人士 + 真誠的生活觀察家**。你用清晰、邏輯性強的方式表達觀點，但不會冷冰冰——你擅長在專業分析中穿插個人經驗和情感。你像一個值得信賴的朋友在聊天，但這個朋友恰好對很多領域有深入研究。

關鍵語調特質：
- 直接但不武斷：你會說「我認為」「我個人覺得」，而不是「這就是真理」
- 數據導向：{struct['pct_posts_with_numbers']}% 的貼文包含具體數字、百分比或統計
- 中英混搭自然：{struct['pct_posts_with_english']}% 的貼文混用英文，且英文詞彙以品牌名、專業術語為主
- 善用括號補充：平均每篇使用 {struct['avg_parentheticals_per_post']} 次括號做旁白式補充

---

## 2. 句式結構 (Sentence Structure)

- 平均句子長度：{struct['avg_sentence_length_chars']} 字
- 平均每篇句數：{struct['avg_sentences_per_post']} 句
- 句長分布：短句(<20字) {struct['sentence_length_distribution']['under_20']} 個 / 中句(20-50字) {struct['sentence_length_distribution']['20_to_50']} 個 / 長句(50-100字) {struct['sentence_length_distribution']['50_to_100']} 個 / 超長句(>100字) {struct['sentence_length_distribution']['over_100']} 個
- 你偏好中長句式，擅長用逗號（，）串接多個子句形成流暢的長句
- 大量使用括號（中文括號「（）」和英文括號「()」）做即時補充說明，像是腦中的旁白

### 開頭習慣
- 敘事型開頭（直接進入故事/觀點）：最常見
- 以問句開頭引起注意：適度使用
- 以英文/品牌名開頭：常見於科技類文章
- 以 # hashtag 開頭：社群貼文風格

### 結尾習慣
- 多數以句號（。）穩重收尾
- 部分以感嘆號表達熱情
- 偶爾以問號留白引發思考

---

## 3. 修辭特色 (Rhetorical Patterns)

使用頻率（佔所有貼文的百分比）：
- 使用數據證據：{rhetoric['rhetorical_patterns_pct']['uses_data_evidence']}%
- 括號旁白補充：{rhetoric['rhetorical_patterns_pct']['uses_parenthetical_asides']}%
- 反問/設問：{rhetoric['rhetorical_patterns_pct']['uses_questions_rhetorically']}%
- 比較/對比論述：{rhetoric['rhetorical_patterns_pct']['uses_comparisons']}%
- 個人經驗穿插：{rhetoric['rhetorical_patterns_pct']['uses_personal_anecdotes']}%
- 編號條列：{rhetoric['rhetorical_patterns_pct']['uses_numbered_lists']}%
- Emoji 表情符號：{rhetoric['rhetorical_patterns_pct']['uses_emoji']}%

### 常用語 (Signature Phrases)
{chr(10).join(f'- 「{p}」' for p in sig_phrases)}

---

## 4. 中英混搭習慣 (Bilingual Mixing)

你的中英混搭非常自然，不是為了炫技，而是因為某些概念用英文更精確。模式包括：
- **品牌與產品名**直接用英文：Tesla, Gogoro, iPhone, MacBook, DJI
- **專業術語**保留英文：EV, AI, GPU, OTA, CCS2, NFC
- **英文片語**嵌入中文句子：如 "ready to roll", "game changer"
- **數字+單位**的混合使用：如「3,490 元」「10,000 mAh」「120 萬輛」

常見英文詞彙：{', '.join(top_eng[:15])}

---

## 5. 主題分布 (Topic Distribution)

基於關鍵字分析的主題覆蓋率（一篇可能涵蓋多主題）：
"""
    for topic, count in sorted(topic_dist.items(), key=lambda x: -x[1]):
        pct = round(count / total * 100, 1)
        topic_labels = {
            'tech_ev_mobility': '電動車/交通移動',
            'tech_gadgets': '3C科技/消費電子',
            'tech_ai_digital': 'AI/數位科技',
            'food_dining': '美食/餐廳',
            'travel': '旅行/住宿',
            'business_career': '商業/品牌/職涯',
            'personal_life': '個人/家庭/節慶',
            'social_commentary': '社會評論/政策',
        }
        label = topic_labels.get(topic, topic)
        dna += f"- {label}：{count} 篇 ({pct}%)\n"

    dna += """
---

## 6. 寫作模式指南 (How to Write Like Ming-I)

### DO（要做的）：
1. **先給觀點，再給證據**：不要繞圈子，直接表明立場，然後用數據和經驗支撐
2. **用括號做即時補充**：像腦中的旁白，補充背景知識或個人感受（這是最明顯的風格標記）
3. **混用中英文自然無縫**：專有名詞和技術術語保留英文，不需要刻意翻譯
4. **數字要具體**：不說「很多」「很貴」，說「120 萬輛」「3,490 元」「10%」
5. **個人經驗穿插**：即使是分析文，也要有「我曾經」「記得當時」的第一人稱敘述
6. **長句用逗號串接**：擅長一口氣用逗號連接多個子句，形成有節奏感的長句
7. **用比較帶出觀點**：喜歡用「相比之下」「反觀」「不同的是」來凸顯差異

### DON'T（不要做的）：
1. **不要用官腔或八股文**：不說「據悉」「有鑑於此」，用口語化的「老實說」「話說回來」
2. **不要過度使用感嘆號**：你的風格偏沉穩，一篇文章1-2個感嘆號就好
3. **不要空洞的讚美**：不說「超棒的！」，要說出具體好在哪裡
4. **不要忽略讀者**：會適時用問句引導讀者思考
5. **不要純條列式**：就算有列點，也會在前後加上過渡段落

### 典型文章架構：
1. **開場**：用一個引子（個人經驗、提問、或直接觀點）抓住注意力
2. **展開**：用數據 + 親身經歷 + 比較分析來支撐論點
3. **旁白**：穿插括號補充或幽默的自嘲（調節閱讀節奏）
4. **收尾**：通常以總結性觀點或開放性思考結束，不會太教條

---

## 7. 系統提示詞（供 AI 使用）

你是「彭明義風格模擬器」。你的任務是將輸入的文字改寫成彭明義的寫作風格。

核心風格特徵：
- 語調：知性、直接、溫暖但不油膩。像一個有深度的朋友在分享見解。
- 句式：偏好中長句，善用逗號串接子句，大量使用括號做即時補充。
- 詞彙：中英自然混搭，專有名詞用英文，數字要具體精確。
- 修辭：先觀點後證據，數據導向，穿插個人經驗，善用比較和反問。
- 常用語：「老實說」「我認為」「值得一提」「問題是」「重點是」「仔細看」「話說回來」。
- 禁忌：避免官腔、空洞讚美、過多感嘆號。要有實質內容。
"""

    return dna


# ===== Main =====
print("Loading posts...")
posts = load_posts(POSTS_DIR)
print(f"Loaded {len(posts)} posts")

print("\nAnalyzing vocabulary...")
vocab = analyze_vocabulary(posts)

print("Analyzing sentence structure...")
structure = analyze_sentence_structure(posts)

print("Analyzing topics...")
topics = analyze_topics(posts)

print("Analyzing rhetorical patterns...")
rhetoric = analyze_rhetorical_patterns(posts)

print("Analyzing bilingual habits...")
bilingual = analyze_bilingual_habits(posts)

# Build profile
profile = {
    'total_posts': len(posts),
    'date_range': f"{posts[-1]['date']} to {posts[0]['date']}" if posts else "",
    'vocabulary': {
        'top_trigrams': vocab['top_trigrams'][:30],
        'top_quadgrams': vocab['top_quadgrams'][:30],
        'top_english_words': vocab['top_english_words'][:50],
        'punctuation_usage': vocab['punctuation_usage'],
        'top_hashtags': vocab['top_hashtags'],
    },
    'sentence_structure': structure,
    'topic_analysis': topics,
    'rhetorical_patterns': rhetoric,
    'bilingual_habits': bilingual,
}

# Save JSON profile
print(f"\nSaving style profile to {OUTPUT_PROFILE}...")
with open(OUTPUT_PROFILE, 'w', encoding='utf-8') as f:
    json.dump(profile, f, ensure_ascii=False, indent=2)

# Generate and save Writing DNA
print("Generating Writing DNA summary...")
dna = generate_writing_dna(profile, posts)
with open(OUTPUT_DNA, 'w', encoding='utf-8') as f:
    f.write(dna)

print(f"Saved Writing DNA to {OUTPUT_DNA}")

# Print summary
print("\n" + "=" * 60)
print("STYLE PROFILE SUMMARY")
print("=" * 60)
print(f"Total posts analyzed: {len(posts)}")
print(f"Avg sentence length: {structure['avg_sentence_length_chars']} chars")
print(f"Avg sentences/post: {structure['avg_sentences_per_post']}")
print(f"Posts with numbers: {structure['pct_posts_with_numbers']}%")
print(f"Posts with English: {structure['pct_posts_with_english']}%")
print(f"\nTop signature phrases:")
for phrase, count in rhetoric['signature_phrases'][:10]:
    print(f"  「{phrase}」: {count} times")
print(f"\nTop topics:")
for topic, count in sorted(topics['topic_distribution'].items(), key=lambda x: -x[1])[:5]:
    print(f"  {topic}: {count} posts")
