#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信息检索系统 - 本地命令行版
功能：
  1. TXT文件读取与倒排索引构建
  2. 倒排索引持久化到磁盘（JSON格式），支持增量更新
  3. 单/多词查询，基于 TF-IDF、权威性（PageRank-like）、余弦相似度的综合排序
  4. 【新增】动态结果摘要：根据查询词智能提取上下文窗口，生成摘要并高亮关键词
  5. 【新增】查询扩展：基于索引内共现统计自动扩展相关词，提升召回率
"""

import os
import re
import json
import math
import argparse
import sys
from collections import defaultdict
from datetime import datetime

# ──────────────────────────────────────────
# 常量
# ──────────────────────────────────────────
INDEX_FILE   = "ir_index.json"        # 倒排索引持久化文件
DOCS_FILE    = "ir_documents.json"    # 文档元数据持久化文件
STATS_FILE   = "ir_stats.json"        # 统计信息文件
RESULTS_DIR  = "search_results"       # 查询结果默认输出目录

# ── 动态摘要参数 ──────────────────────────────
SUMMARY_CONTEXT_CHARS = 80   # 关键词前后各取多少字符作为上下文
SUMMARY_MAX_SENTS     = 3    # 摘要最多拼接几个句子片段
SUMMARY_SENT_LIMIT    = 200  # 单个句子片段最大字符数

# ── 查询扩展参数 ──────────────────────────────
EXPANSION_TOP_N    = 3    # 每个查询词最多扩展几个相关词
EXPANSION_MIN_COOC = 2    # 共现频次阈值：低于此值的词对不纳入扩展
EXPANSION_SCORE_W  = 0.6  # 扩展词在综合评分中的权重衰减系数（相对原词）

# ──────────────────────────────────────────
# 停用词表（索引和查询时均过滤）
# ──────────────────────────────────────────
EN_STOPWORDS: set[str] = {
    # 冠词、介词、连词、助动词、代词等
    "a","an","the","and","or","but","if","in","on","at","to","for",
    "of","with","by","from","as","is","was","are","were","be","been",
    "being","have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","need","dare","used","ought",
    "it","its","this","that","these","those","i","me","my","we","our",
    "you","your","he","him","his","she","her","they","them","their",
    "what","which","who","whom","whose","when","where","why","how",
    "all","each","every","both","few","more","most","other","some",
    "such","no","not","only","same","so","than","too","very","just",
    "about","above","after","before","between","into","through","during",
    "up","down","out","off","over","under","then","once","here","there",
    "any","much","also","s","t","re","ve","ll","d","m",
}

ZH_STOPWORDS: set[str] = {
    "的","了","在","是","我","有","和","就","不","人","都","一","一个",
    "上","也","很","到","说","要","去","你","会","着","没有","看","好",
    "自己","这","那","他","她","们","我们","你们","他们","什么","这个",
    "那个","这些","那些","但","但是","而且","或者","因为","所以","如果",
    "虽然","已经","可以","这样","那样","只是","只有","还是","还有",
    "之","与","及","等","被","把","让","使","对","从","向","当","其",
    "为","以","而","地","得","过","中","里","来","去","给","后","前",
}


# ──────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────

def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """
    分词：支持中英文混合。
    remove_stopwords=True 时自动过滤停用词和单字母词。
    """
    text = text.lower()
    # 英文：只保留长度≥2 的词
    en_tokens  = [t for t in re.findall(r'[a-z]{2,}', text)
                  if not remove_stopwords or t not in EN_STOPWORDS]
    # 中文单字
    zh_chars   = [t for t in re.findall(r'[\u4e00-\u9fff]', text)
                  if not remove_stopwords or t not in ZH_STOPWORDS]
    # 中文词组（2-4字）
    zh_phrases = [t for t in re.findall(r'[\u4e00-\u9fff]{2,4}', text)
                  if not remove_stopwords or t not in ZH_STOPWORDS]
    return en_tokens + zh_chars + zh_phrases


def filter_query_terms(terms: list[str]) -> tuple[list[str], list[str]]:
    """
    过滤查询词中的停用词。
    返回 (有效词列表, 被过滤掉的词列表)，方便提示用户。
    """
    valid, dropped = [], []
    for t in terms:
        tl = t.lower().strip()
        if len(tl) < 2:
            dropped.append(t)
        elif tl in EN_STOPWORDS or tl in ZH_STOPWORDS:
            dropped.append(t)
        else:
            valid.append(tl)
    return valid, dropped


def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """计算两个稀疏向量（dict）之间的余弦相似度"""
    dot = sum(vec_a.get(t, 0) * vec_b.get(t, 0) for t in vec_b)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ──────────────────────────────────────────
# 功能4：动态结果摘要
# ──────────────────────────────────────────

def generate_dynamic_summary(content: str,
                             terms: list[str],
                             context_chars: int = SUMMARY_CONTEXT_CHARS,
                             max_fragments: int = SUMMARY_MAX_SENTS,
                             sent_limit: int    = SUMMARY_SENT_LIMIT) -> str:
    """
    动态结果摘要生成器。

    算法：
      1. 将文档按句子（。！？.!?\\n）切分。
      2. 优先选取同时覆盖最多查询词的句子（贪心覆盖）。
      3. 对每段摘要做上下文窗口截断（context_chars），确保关键词居中显示。
      4. 用 <<<term>>> 标记高亮命中的查询词。
      5. 最多拼接 max_fragments 个片段，用 " … " 分隔。

    返回：格式化后的摘要字符串（含高亮标记）。
    """
    if not content or not terms:
        return ""

    # ── 步骤1：句子切分 ──
    # 按中英文句末标点或换行符切割；保留短句（≥10字符）
    raw_sents = re.split(r'(?<=[。！？.!?\n])', content)
    sents = [s.strip() for s in raw_sents if len(s.strip()) >= 10]
    if not sents:
        sents = [content[:500]]  # 兜底：直接截取前500字符

    # ── 步骤2：预编译查询词正则 ──
    pats: dict[str, re.Pattern] = {}
    for t in terms:
        try:
            pats[t] = re.compile(r'\b' + re.escape(t) + r'\b', re.IGNORECASE)
        except re.error:
            pats[t] = re.compile(re.escape(t), re.IGNORECASE)

    def count_hits(sent: str) -> int:
        """计算一个句子命中几个不同查询词"""
        return sum(1 for t, p in pats.items() if p.search(sent))

    # ── 步骤3：贪心选句（优先高覆盖，保留顺序） ──
    scored = [(i, s, count_hits(s)) for i, s in enumerate(sents) if count_hits(s) > 0]
    scored.sort(key=lambda x: x[2], reverse=True)   # 按命中词数倒序

    selected_indices: list[int] = []
    covered_terms: set[str]     = set()
    for idx, sent, _ in scored:
        if len(selected_indices) >= max_fragments:
            break
        newly_covered = {t for t, p in pats.items()
                         if p.search(sent) and t not in covered_terms}
        if newly_covered or len(selected_indices) == 0:
            selected_indices.append(idx)
            covered_terms |= newly_covered

    # 按文档原始顺序排列摘要片段
    selected_indices.sort()

    # ── 步骤4：截断 + 高亮 ──
    fragments: list[str] = []
    for idx in selected_indices:
        sent = sents[idx].strip()

        # 找第一个命中词的位置，以其为中心截取
        first_pos = len(sent)
        for p in pats.values():
            m = p.search(sent)
            if m and m.start() < first_pos:
                first_pos = m.start()

        if len(sent) > sent_limit:
            start = max(0, first_pos - context_chars)
            end   = min(len(sent), first_pos + context_chars + 20)
            prefix = "…" if start > 0  else ""
            suffix = "…" if end < len(sent) else ""
            sent = prefix + sent[start:end] + suffix

        # 高亮：用 <<<term>>> 包裹命中词（不区分大小写，保留原始大小写）
        for t, p in pats.items():
            sent = p.sub(lambda m: f"<<<{m.group()}>>>", sent)

        fragments.append(sent)

    if not fragments:
        # 无命中时退化为截取前 sent_limit 字符
        return content[:sent_limit].strip() + ("…" if len(content) > sent_limit else "")

    return " … ".join(fragments)


# ──────────────────────────────────────────
# 功能5：查询扩展（基于索引内共现统计）
# ──────────────────────────────────────────

class QueryExpander:
    """
    基于倒排索引的轻量级查询扩展器。

    原理（Corpus-based Co-occurrence Expansion）：
      - 对于每个查询词 t，找出所有包含 t 的文档集合 D(t)。
      - 在 D(t) 中统计其他词的出现频次（共现频次）。
      - 按 PMI-like 分数排序，取 Top-N 作为扩展词。
      - 扩展词在搜索时以衰减权重参与评分，不影响原始候选集过滤。

    PMI-like 得分公式：
      score(t, w) = co_occur(t, w) / (df(t) * df(w))^0.5
      （分子=共现文档数，分母归一化文档频率，避免高频词垄断）
    """

    def __init__(self, index: "InvertedIndex"):
        self._idx = index

    def expand(self,
               terms:   list[str],
               top_n:   int = EXPANSION_TOP_N,
               min_coc: int = EXPANSION_MIN_COOC) -> dict[str, list[str]]:
        """
        对 terms 中的每个词生成扩展词列表。

        返回：{原词: [扩展词1, 扩展词2, ...]}
        未找到扩展词的原词不出现在结果字典中。
        """
        idx       = self._idx.index
        df        = self._idx.doc_freq
        expansion: dict[str, list[str]] = {}

        for term in terms:
            if term not in idx:
                continue
            doc_ids_t: set[str] = set(idx[term].keys())
            df_t = df.get(term, 1)

            # 统计共现频次
            cooc: dict[str, int] = defaultdict(int)
            for doc_id in doc_ids_t:
                doc_info = self._idx.documents.get(doc_id, {})
                # 用 tf_vector 的键作为该文档的词集合（已过停用词）
                doc_terms = set(doc_info.get("tf_vector", {}).keys())
                for w in doc_terms:
                    if w != term:
                        cooc[w] += 1

            # 过滤低共现 & 计算 PMI-like 得分
            candidates: list[tuple[str, float]] = []
            for w, coc_cnt in cooc.items():
                if coc_cnt < min_coc:
                    continue
                if w in terms:         # 原查询词不重复扩展
                    continue
                df_w = df.get(w, 1)
                score = coc_cnt / (df_t * df_w) ** 0.5
                candidates.append((w, score))

            candidates.sort(key=lambda x: x[1], reverse=True)
            expanded = [w for w, _ in candidates[:top_n]]
            if expanded:
                expansion[term] = expanded

        return expansion

    def expand_flat(self,
                    terms:   list[str],
                    top_n:   int = EXPANSION_TOP_N,
                    min_coc: int = EXPANSION_MIN_COOC) -> list[str]:
        """
        返回去重后的扩展词平铺列表（排除原始查询词）。
        """
        mapping = self.expand(terms, top_n=top_n, min_coc=min_coc)
        seen: set[str] = set(terms)
        result: list[str] = []
        for expanded_list in mapping.values():
            for w in expanded_list:
                if w not in seen:
                    seen.add(w)
                    result.append(w)
        return result


# ──────────────────────────────────────────
# 倒排索引核心
# ──────────────────────────────────────────

class InvertedIndex:
    """
    数据结构说明
    ------------
    index      : {term: {doc_id: [positions]}}
    documents  : {doc_id: {filename, content, line_count, word_count,
                            added_at, tfidf_vector, authority}}
    doc_freq   : {term: int}          — 含该词的文档数
    total_docs : int
    authority  : {doc_id: float}      — 基于词汇丰富度的权威性得分
    """

    def __init__(self):
        self.index      : dict[str, dict[str, list[int]]] = defaultdict(dict)
        self.documents  : dict[str, dict]                 = {}
        self.doc_freq   : dict[str, int]                  = defaultdict(int)
        self.total_docs : int                             = 0
        self.authority  : dict[str, float]                = {}

    # ── 持久化 ────────────────────────────

    def save(self,
             index_path: str = INDEX_FILE,
             docs_path:  str = DOCS_FILE,
             stats_path: str = STATS_FILE) -> None:
        """将索引、文档元数据、统计信息分别写入磁盘。"""

        # 倒排索引（不含原始正文，节省空间）
        index_data = {term: postings for term, postings in self.index.items()}
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(index_data, f, ensure_ascii=False, indent=2)

        # 文档元数据（不含完整正文，用摘要代替）
        docs_data = {}
        for doc_id, info in self.documents.items():
            docs_data[doc_id] = {k: v for k, v in info.items() if k != "content"}
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(docs_data, f, ensure_ascii=False, indent=2)

        # 统计信息快照
        stats = {
            "saved_at":      datetime.now().isoformat(timespec="seconds"),
            "index_version": 2,          # v2 = 含停用词过滤
            "total_docs":    self.total_docs,
            "total_terms":   len(self.index),
            "total_postings":sum(len(v) for v in self.index.values()),
            "doc_freq":      dict(self.doc_freq),
            "authority":     self.authority,
        }
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print(f"[持久化] 索引已保存 → {index_path} | {docs_path} | {stats_path}")

    def load(self,
             index_path: str = INDEX_FILE,
             docs_path:  str = DOCS_FILE,
             stats_path: str = STATS_FILE) -> bool:
        """从磁盘加载索引。返回 True 表示加载成功。"""
        if not all(os.path.exists(p) for p in (index_path, docs_path, stats_path)):
            return False
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                raw_index = json.load(f)
            self.index = defaultdict(dict, raw_index)

            with open(docs_path, "r", encoding="utf-8") as f:
                self.documents = json.load(f)

            with open(stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
            self.doc_freq   = defaultdict(int, stats.get("doc_freq", {}))
            self.total_docs = stats.get("total_docs", len(self.documents))
            self.authority  = stats.get("authority", {})

            version = stats.get("index_version", 1)
            if version < 2:
                print("⚠️  检测到旧版索引（未过滤停用词），建议重建：")
                print("    python ir_system.py reset")
                print("    python ir_system.py index-dir docs/")
            else:
                print(f"[持久化] 索引加载成功 — {self.total_docs} 篇文档，"
                      f"{len(self.index)} 个词项（保存于 {stats.get('saved_at','?')}）")
            return True
        except Exception as e:
            print(f"[警告] 加载索引失败：{e}")
            return False

    # ── 文档处理 ──────────────────────────

    def _compute_tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        """为文档 tokens 计算（原始）TF 向量（IDF 在查询时动态计算）"""
        tf_raw: dict[str, int] = defaultdict(int)
        for t in tokens:
            tf_raw[t] += 1
        total = len(tokens) or 1
        return {t: cnt / total for t, cnt in tf_raw.items()}

    def _recompute_authority(self) -> None:
        """
        权威性（authority）= 文档词汇丰富度得分（类 HITS 简化版）。
        公式：authority = log(1 + unique_terms) * log(1 + word_count)
        归一化到 [0, 1]。
        """
        raw: dict[str, float] = {}
        for doc_id, info in self.documents.items():
            uc = info.get("unique_term_count", 1)
            wc = info.get("word_count", 1)
            raw[doc_id] = math.log1p(uc) * math.log1p(wc)
        max_val = max(raw.values(), default=1)
        self.authority = {d: v / max_val for d, v in raw.items()}

    def add_document(self, doc_id: str, filename: str, content: str) -> None:
        """索引一篇新文档（自动触发权威性重算和磁盘保存）"""
        lines  = content.split("\n")
        tokens = tokenize(content)

        tf_vector    = self._compute_tfidf_vector(tokens)
        unique_terms = set(tokens)

        self.documents[doc_id] = {
            "filename":         filename,
            "content":          content,   # 仅在内存中保留，磁盘不存
            "lines":            lines,
            "line_count":       len(lines),
            "word_count":       len(content.split()),
            "unique_term_count":len(unique_terms),
            "added_at":         datetime.now().isoformat(timespec="seconds"),
            "tf_vector":        tf_vector,
        }
        self.total_docs += 1

        # 构建倒排索引
        term_positions: dict[str, list[int]] = defaultdict(list)
        for pos, token in enumerate(tokens):
            term_positions[token].append(pos)

        for term, positions in term_positions.items():
            self.index[term][doc_id] = positions
            self.doc_freq[term] += 1

        self._recompute_authority()
        self.save()   # 每次新增后自动持久化

    # ── IDF / TF-IDF ─────────────────────

    def idf(self, term: str) -> float:
        """
        改用 Robertson IDF（BM25 风格），对高频词惩罚更重：
          IDF = log( (N - df + 0.5) / (df + 0.5) + 1 )
        df 越大（即越多文档含该词），IDF 越趋近于 0。
        """
        df = self.doc_freq.get(term, 0)
        N  = self.total_docs or 1
        return math.log((N - df + 0.5) / (df + 0.5) + 1)

    def tfidf(self, term: str, doc_id: str) -> float:
        tf = self.documents[doc_id].get("tf_vector", {}).get(term, 0)
        return tf * self.idf(term)

    def _doc_tfidf_vector(self, doc_id: str, terms: list[str]) -> dict[str, float]:
        """仅保留查询词的 TF-IDF 分量"""
        return {t: self.tfidf(t, doc_id) for t in terms}

    def _query_tfidf_vector(self, terms: list[str]) -> dict[str, float]:
        """查询向量：每个词的 IDF（TF 全视为 1/n）"""
        n = len(terms) or 1
        return {t: (1 / n) * self.idf(t) for t in terms}

    # ── 片段提取 ──────────────────────────

    def _get_snippets(self, doc_id: str, terms: list[str], max_snippets: int = 5) -> list[dict]:
        """
        提取包含关键词的行。
        修复点：
          1. 用完整单词边界匹配（\\bterm\\b），避免 "lotus" 匹配到 "lotuses" 以外
             同时防止 "out" 误匹配 "outside"
          2. 显示更多字符（300），避免关键词被截断后看不到
          3. 在摘要里标注是哪个词命中的
          4. max_snippets 默认提高到 5，不再遗漏后面的匹配行
        """
        info = self.documents.get(doc_id, {})
        content = info.get("content") or ""
        lines   = info.get("lines") or content.split("\n")

        # 预编译每个词的完整单词匹配正则
        patterns = {}
        for t in terms:
            try:
                patterns[t] = re.compile(r'\b' + re.escape(t) + r'\b', re.IGNORECASE)
            except re.error:
                patterns[t] = re.compile(re.escape(t), re.IGNORECASE)

        snippets = []
        seen_lines: set[int] = set()
        for i, line in enumerate(lines):
            matched_terms = [t for t, p in patterns.items() if p.search(line)]
            if matched_terms and i not in seen_lines:
                seen_lines.add(i)
                # 截取时尽量把关键词位置居中显示
                display = line.strip()
                if len(display) > 300:
                    # 找第一个命中词的位置，截取其前后各 150 字符
                    first_match = patterns[matched_terms[0]].search(display)
                    if first_match:
                        center = first_match.start()
                        start  = max(0, center - 100)
                        end    = min(len(display), center + 200)
                        prefix = "…" if start > 0 else ""
                        suffix = "…" if end < len(display) else ""
                        display = prefix + display[start:end] + suffix
                snippets.append({
                    "line_no":       i + 1,
                    "text":          display,
                    "matched_terms": matched_terms,
                })
            if len(snippets) >= max_snippets:
                break
        return snippets

    # ── 综合评分 ──────────────────────────

    def _score(self,
               doc_id:      str,
               terms:       list[str],
               query_vec:   dict[str, float],
               *,
               w_tfidf:    float = 0.5,
               w_cos:      float = 0.3,
               w_authority:float = 0.2) -> dict:
        """
        综合得分 = w_tfidf * Σ TF-IDF(term, doc)
                  + w_cos   * cosine(doc_vec, query_vec)
                  + w_auth  * authority(doc)
        """
        doc_vec    = self._doc_tfidf_vector(doc_id, terms)
        tfidf_sum  = sum(doc_vec.values())
        cos_sim    = cosine_similarity(doc_vec, query_vec)
        auth       = self.authority.get(doc_id, 0.0)
        final      = w_tfidf * tfidf_sum + w_cos * cos_sim + w_authority * auth

        term_details = []
        for t in terms:
            tf_raw = len(self.index.get(t, {}).get(doc_id, []))
            term_details.append({
                "term":   t,
                "tf":     tf_raw,
                "idf":    round(self.idf(t), 4),
                "tfidf":  round(doc_vec.get(t, 0), 6),
            })

        return {
            "tfidf_sum":  round(tfidf_sum, 6),
            "cosine_sim": round(cos_sim, 6),
            "authority":  round(auth, 6),
            "final":      round(final, 6),
            "term_details": term_details,
        }

    # ── 对外查询接口 ──────────────────────

    def search(self,
               query_terms:      list[str],
               mode:             str  = "AND",
               top_k:            int  = 10,
               use_expansion:    bool = False,
               expansion_top_n:  int  = EXPANSION_TOP_N,
               expansion_min_coc:int  = EXPANSION_MIN_COOC,
               use_summary:      bool = True) -> list[dict]:
        """
        统一查询入口。
        mode              : "AND"（交集）或 "OR"（并集）
        top_k             : 最多返回结果数
        use_expansion     : 是否启用查询扩展（默认关闭，--expand 开启）
        expansion_top_n   : 每词最多扩展词数
        expansion_min_coc : 共现阈值
        use_summary       : 是否生成动态摘要（默认开启）
        """
        raw_terms = [t.lower().strip() for t in query_terms if t.strip()]
        terms, dropped = filter_query_terms(raw_terms)

        if dropped:
            print(f"[提示] 以下词为停用词或过短，已自动忽略：{dropped}")
        if not terms:
            print("[提示] 所有查询词均为停用词，请换用更有意义的词。")
            return []
        if self.total_docs == 0:
            return []

        # ── 查询扩展 ──────────────────────────────────────────────────
        expansion_map:  dict[str, list[str]] = {}
        expanded_terms: list[str]            = []
        if use_expansion:
            expander = QueryExpander(self)
            expansion_map  = expander.expand(terms,
                                             top_n=expansion_top_n,
                                             min_coc=expansion_min_coc)
            expanded_terms = expander.expand_flat(terms,
                                                  top_n=expansion_top_n,
                                                  min_coc=expansion_min_coc)
            if expansion_map:
                detail = "; ".join(
                    f"{t} → {', '.join(ws)}" for t, ws in expansion_map.items()
                )
                print(f"[查询扩展] {detail}")
            else:
                print("[查询扩展] 未找到相关扩展词（语料可能较少）")

        # 所有参与候选检索的词（原词 + 扩展词）
        all_terms = terms + expanded_terms

        # ── 候选文档集合 ────────────────────────────────────────────
        # AND 模式：仅用原始查询词取交集（扩展词仅用于评分提升）
        # OR  模式：原词+扩展词均纳入并集
        if mode == "AND":
            candidate_docs: set[str] = set()
            for i, term in enumerate(terms):
                doc_set = set(self.index.get(term, {}).keys())
                candidate_docs = doc_set if i == 0 else candidate_docs & doc_set
            # 扩展词以 OR 方式补充候选
            if use_expansion and expanded_terms:
                extra: set[str] = set()
                for et in expanded_terms:
                    extra |= set(self.index.get(et, {}).keys())
                candidate_docs = candidate_docs | extra
        else:
            candidate_docs = set()
            for term in all_terms:
                candidate_docs |= set(self.index.get(term, {}).keys())

        if not candidate_docs:
            return []

        # ── 查询向量（原词 + 扩展词衰减） ───────────────────────────
        query_vec = self._query_tfidf_vector(terms)
        if use_expansion and expanded_terms:
            exp_vec = self._query_tfidf_vector(expanded_terms)
            for t, v in exp_vec.items():
                query_vec[t] = query_vec.get(t, 0) + v * EXPANSION_SCORE_W

        # ── 评分 ─────────────────────────────────────────────────────
        results = []
        for doc_id in candidate_docs:
            doc  = self.documents[doc_id]
            info = self._score(doc_id, all_terms, query_vec)

            # ── 动态摘要 ─────────────────────────────────────────────
            summary = ""
            if use_summary:
                content = doc.get("content") or ""
                if not content:
                    # 从 lines 字段重建（磁盘加载后 content 不持久化）
                    lines_list = doc.get("lines") or []
                    content = "\n".join(lines_list)
                summary = generate_dynamic_summary(content, terms)

            results.append({
                "doc_id":       doc_id,
                "filename":     doc["filename"],
                "score":        info["final"],
                "tfidf_sum":    info["tfidf_sum"],
                "cosine_sim":   info["cosine_sim"],
                "authority":    info["authority"],
                "term_details": info["term_details"],
                "snippets":     self._get_snippets(doc_id, terms),
                "summary":      summary,
                "line_count":   doc["line_count"],
                "word_count":   doc["word_count"],
                # 记录本次扩展情况，供展示层使用
                "expansion_map": expansion_map if use_expansion else {},
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    # ── 统计 / 预览 ───────────────────────

    def stats(self) -> dict:
        return {
            "total_docs":    self.total_docs,
            "total_terms":   len(self.index),
            "total_postings":sum(len(v) for v in self.index.values()),
            "documents": [
                {
                    "doc_id":    doc_id,
                    "filename":  info["filename"],
                    "line_count":info["line_count"],
                    "word_count":info["word_count"],
                    "authority": round(self.authority.get(doc_id, 0), 4),
                    "added_at":  info.get("added_at", "?"),
                }
                for doc_id, info in self.documents.items()
            ],
        }

    def index_preview(self, limit: int = 30) -> list[dict]:
        result = []
        for i, (term, postings) in enumerate(sorted(self.index.items())):
            if i >= limit:
                break
            result.append({
                "term":     term,
                "doc_freq": self.doc_freq[term],
                "idf":      round(self.idf(term), 4),
                "doc_ids":  list(postings.keys()),
            })
        return result


# ──────────────────────────────────────────
# 打印工具
# ──────────────────────────────────────────

def _sep(char: str = "─", width: int = 70) -> str:
    return char * width

def print_results(results: list[dict], queries: list[str], mode: str) -> None:
    print()
    print(_sep("═"))
    print(f"  查询词：{' | '.join(queries)}    模式：{mode}    命中：{len(results)} 篇")
    print(_sep("═"))

    if not results:
        print("  未找到匹配文档。")
        return

    for rank, r in enumerate(results, 1):
        print(f"\n  #{rank}  {r['filename']}  (doc_id={r['doc_id']})")
        print(f"       综合得分={r['score']:.6f}  "
              f"TF-IDF总分={r['tfidf_sum']:.6f}  "
              f"余弦相似度={r['cosine_sim']:.6f}  "
              f"权威性={r['authority']:.6f}")
        print(f"       文档行数={r['line_count']}  词数={r['word_count']}")

        # ── 动态摘要 ──────────────────────────────────────────────
        summary = r.get("summary", "")
        if summary:
            # 将 <<<高亮>>> 转为终端可读的 【高亮】
            display_summary = re.sub(r'<<<(.+?)>>>', r'【\1】', summary)
            print(f"       摘  要：{display_summary}")

        # ── 词项明细 ──────────────────────────────────────────────
        details = r.get("term_details", [])
        if details:
            detail_strs = [
                f"{d['term']}(TF={d['tf']}, IDF={d['idf']}, TF-IDF={d['tfidf']:.6f})"
                for d in details
            ]
            print(f"       词项明细：{' | '.join(detail_strs)}")

        # ── 文本片段 ──────────────────────────────────────────────
        snippets = r.get("snippets", [])
        if snippets:
            print("       匹配片段：")
            for s in snippets:
                hit = s.get("matched_terms", [])
                hit_str = f"  ← 命中：{', '.join(hit)}" if hit else ""
                print(f"         [行 {s['line_no']:>4}]{hit_str}")
                print(f"                {s['text']}")

        print("  " + _sep())


def print_stats(s: dict) -> None:
    print()
    print(_sep("═"))
    print(f"  索引统计 — {s['total_docs']} 篇 | {s['total_terms']} 词项 | "
          f"{s['total_postings']} 条记录")
    print(_sep())
    for d in s["documents"]:
        print(f"  {d['doc_id']:8s}  {d['filename']:<30s}  "
              f"行={d['line_count']:5d}  词={d['word_count']:6d}  "
              f"权威={d['authority']:.4f}  加入={d['added_at']}")
    print(_sep("═"))


def print_preview(preview: list[dict]) -> None:
    print()
    print(_sep("═"))
    print(f"  倒排索引预览（前 {len(preview)} 条）")
    print(_sep())
    fmt = "  {:<20s}  DF={:>4d}  IDF={:.4f}  docs=[{}]"
    for p in preview:
        print(fmt.format(p["term"], p["doc_freq"], p["idf"],
                         ", ".join(p["doc_ids"][:5])))
    print(_sep("═"))


# ──────────────────────────────────────────
# CLI 主逻辑
# ──────────────────────────────────────────

def build_engine(load: bool = True) -> InvertedIndex:
    engine = InvertedIndex()
    if load:
        engine.load()
    return engine


def cmd_index(args, engine: InvertedIndex) -> None:
    """索引一个或多个 .txt 文件"""
    files = args.files
    if not files:
        print("[错误] 请指定至少一个 .txt 文件路径。")
        return
    for path in files:
        if not os.path.isfile(path):
            print(f"[跳过] 文件不存在：{path}")
            continue
        if not path.lower().endswith(".txt"):
            print(f"[跳过] 仅支持 .txt 格式：{path}")
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        doc_id = f"doc_{engine.total_docs + 1}"
        engine.add_document(doc_id, os.path.basename(path), content)
        print(f"[索引] {path}  →  {doc_id}  ({len(content.split())} 词)")


def cmd_index_dir(args, engine: InvertedIndex) -> None:
    """递归索引一个目录下的所有 .txt 文件"""
    directory = args.directory
    if not os.path.isdir(directory):
        print(f"[错误] 目录不存在：{directory}")
        return
    txt_files = []
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if fname.lower().endswith(".txt"):
                txt_files.append(os.path.join(root, fname))
    if not txt_files:
        print(f"[警告] 目录 {directory} 中没有找到 .txt 文件。")
        return
    print(f"[扫描] 找到 {len(txt_files)} 个 .txt 文件，开始索引…")
    for path in txt_files:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        doc_id = f"doc_{engine.total_docs + 1}"
        engine.add_document(doc_id, os.path.basename(path), content)
        print(f"  [✓] {path}  →  {doc_id}  ({len(content.split())} 词)")
    print(f"[完成] 共索引 {len(txt_files)} 篇文档，当前总量 {engine.total_docs} 篇。")


def save_results(results: list[dict],
                 queries: list[str],
                 mode:    str,
                 outdir:  str = RESULTS_DIR) -> tuple[str, str]:
    """
    将查询结果同时保存为：
      ① JSON 文件  —— 完整结构化数据，便于程序读取
      ② TXT  文件  —— 人类可读的格式化报告

    文件名规则：results_<词1>_<词2>_<时间戳>.json / .txt
    返回两个文件的实际路径。
    """
    os.makedirs(outdir, exist_ok=True)

    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_q    = "_".join(re.sub(r'[^\w\u4e00-\u9fff]', '', q) for q in queries)[:40]
    base_name = f"results_{safe_q}_{ts}"
    json_path = os.path.join(outdir, base_name + ".json")
    txt_path  = os.path.join(outdir, base_name + ".txt")

    # ── JSON ──
    payload = {
        "saved_at":     datetime.now().isoformat(timespec="seconds"),
        "queries":      queries,
        "mode":         mode,
        "total_results":len(results),
        "results":      results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # ── TXT ──
    sep_wide  = "═" * 70
    sep_thin  = "─" * 70
    lines_out = [
        sep_wide,
        f"  查询报告  —  保存时间：{payload['saved_at']}",
        f"  查询词：{' | '.join(queries)}    模式：{mode}    命中：{len(results)} 篇",
        sep_wide,
    ]
    if not results:
        lines_out.append("  未找到匹配文档。")
    for rank, r in enumerate(results, 1):
        lines_out += [
            "",
            f"  #{rank}  {r['filename']}  (doc_id={r['doc_id']})",
            f"       综合得分={r['score']:.6f}  "
            f"TF-IDF总分={r['tfidf_sum']:.6f}  "
            f"余弦相似度={r['cosine_sim']:.6f}  "
            f"权威性={r['authority']:.6f}",
            f"       文档行数={r['line_count']}  词数={r['word_count']}",
        ]
        summary = r.get("summary", "")
        if summary:
            display_summary = re.sub(r'<<<(.+?)>>>', r'【\1】', summary)
            lines_out.append(f"       摘  要：{display_summary}")
        details = r.get("term_details", [])
        if details:
            detail_str = " | ".join(
                f"{d['term']}(TF={d['tf']}, IDF={d['idf']}, TF-IDF={d['tfidf']:.6f})"
                for d in details
            )
            lines_out.append(f"       词项明细：{detail_str}")
        snippets = r.get("snippets", [])
        if snippets:
            lines_out.append("       匹配片段：")
            for s in snippets:
                lines_out.append(f"         [行 {s['line_no']:>4}] {s['text']}")
        lines_out.append("  " + sep_thin)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines_out) + "\n")

    return json_path, txt_path


def cmd_search(args, engine: InvertedIndex) -> None:
    """执行查询，可选保存结果到本地文件"""
    if engine.total_docs == 0:
        print("[错误] 索引为空，请先用 'index' 命令添加文档。")
        return
    queries        = args.queries
    mode           = args.mode.upper()
    top_k          = args.top
    use_expansion  = getattr(args, "expand",     False)
    no_summary     = getattr(args, "no_summary", False)

    results = engine.search(
        queries,
        mode=mode,
        top_k=top_k,
        use_expansion=use_expansion,
        use_summary=not no_summary,
    )
    print_results(results, queries, mode)

    if getattr(args, "save", False):
        outdir = getattr(args, "outdir", RESULTS_DIR)
        json_path, txt_path = save_results(results, queries, mode, outdir)
        print(f"\n[保存] 结果已写入：")
        print(f"       JSON → {os.path.abspath(json_path)}")
        print(f"       TXT  → {os.path.abspath(txt_path)}")


def cmd_stats(args, engine: InvertedIndex) -> None:
    print_stats(engine.stats())


def cmd_preview(args, engine: InvertedIndex) -> None:
    limit   = args.limit
    preview = engine.index_preview(limit)
    print_preview(preview)


def cmd_reset(args, engine: InvertedIndex) -> None:
    confirm = input("确认重置索引？这将删除所有持久化文件。[y/N] ").strip().lower()
    if confirm == "y":
        for p in (INDEX_FILE, DOCS_FILE, STATS_FILE):
            if os.path.exists(p):
                os.remove(p)
        print("[重置] 索引已清空。")
    else:
        print("[取消]")


def interactive_mode(engine: InvertedIndex) -> None:
    """简单的交互式 REPL"""
    print()
    print(_sep("═"))
    print("  信息检索系统  —  交互模式")
    print("  命令：search <词1> [词2 ...]  |  stats  |  preview  |  quit")
    print("  查询选项：--or（OR模式）  --expand（查询扩展）  --no-summary（关闭摘要）  --save（保存结果）")
    print(_sep("═"))

    while True:
        try:
            line = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[退出]")
            break

        if not line:
            continue
        parts = line.split()
        cmd   = parts[0].lower()

        if cmd in ("quit", "exit", "q"):
            print("[退出]")
            break
        elif cmd == "stats":
            print_stats(engine.stats())
        elif cmd == "preview":
            limit = int(parts[1]) if len(parts) > 1 else 30
            print_preview(engine.index_preview(limit))
        elif cmd == "search":
            if len(parts) < 2:
                print("用法：search <词1> [词2 ...] [--or] [--expand] [--no-summary] [--save]")
                continue
            mode       = "OR" if "--or" in parts else "AND"
            do_save    = "--save"      in parts
            do_expand  = "--expand"    in parts
            no_summary = "--no-summary" in parts
            flags      = {"--or", "--save", "--expand", "--no-summary"}
            queries    = [p for p in parts[1:] if p not in flags]
            results    = engine.search(
                queries,
                mode=mode,
                use_expansion=do_expand,
                use_summary=not no_summary,
            )
            print_results(results, queries, mode)
            if do_save:
                json_path, txt_path = save_results(results, queries, mode)
                print(f"\n[保存] JSON → {os.path.abspath(json_path)}")
                print(f"       TXT  → {os.path.abspath(txt_path)}")
        elif cmd == "index":
            if len(parts) < 2:
                print("用法：index <文件路径>")
                continue
            path = parts[1]
            if not os.path.isfile(path):
                print(f"[错误] 文件不存在：{path}")
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            doc_id = f"doc_{engine.total_docs + 1}"
            engine.add_document(doc_id, os.path.basename(path), content)
            print(f"[索引] {path}  →  {doc_id}")
        else:
            print(f"未知命令：{cmd}。可用命令：search / stats / preview / index / quit")


# ──────────────────────────────────────────
# 入口
# ──────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ir_system",
        description="本地信息检索系统 — 倒排索引 + TF-IDF / 余弦相似度 / 权威性排序",
    )
    sub = parser.add_subparsers(dest="command")

    # index（单文件/多文件）
    p_index = sub.add_parser("index", help="索引 TXT 文件（可多个）")
    p_index.add_argument("files", nargs="+", help=".txt 文件路径")

    # index-dir（整目录）
    p_idir = sub.add_parser("index-dir", help="递归索引整个目录下的所有 .txt 文件")
    p_idir.add_argument("directory", help="目录路径")

    # search
    p_search = sub.add_parser("search", help="搜索文档")
    p_search.add_argument("queries", nargs="+", help="查询词（多个词默认 AND）")
    p_search.add_argument("--mode", choices=["AND", "OR"], default="AND",
                          help="多词逻辑（默认 AND）")
    p_search.add_argument("--top", type=int, default=10, help="最多返回结果数（默认 10）")
    p_search.add_argument("--expand", action="store_true",
                          help="启用查询扩展（基于语料共现统计自动添加相关词）")
    p_search.add_argument("--no-summary", action="store_true",
                          help="关闭动态结果摘要（默认开启）")
    p_search.add_argument("--save", action="store_true",
                          help="将结果保存到本地文件（JSON + TXT）")
    p_search.add_argument("--outdir", default=RESULTS_DIR,
                          help=f"结果保存目录（默认 {RESULTS_DIR}）")

    # stats
    sub.add_parser("stats", help="显示索引统计")

    # preview
    p_prev = sub.add_parser("preview", help="预览倒排索引")
    p_prev.add_argument("--limit", type=int, default=30, help="显示词条数（默认 30）")

    # reset
    sub.add_parser("reset", help="清空索引并删除持久化文件")

    # interactive（无子命令时进入）
    args = parser.parse_args()

    engine = build_engine(load=True)

    dispatch = {
        "index":     cmd_index,
        "index-dir": cmd_index_dir,
        "search":    cmd_search,
        "stats":     cmd_stats,
        "preview":   cmd_preview,
        "reset":     cmd_reset,
    }

    if args.command in dispatch:
        dispatch[args.command](args, engine)
    else:
        # 无子命令 → 交互模式
        interactive_mode(engine)


if __name__ == "__main__":
    main()