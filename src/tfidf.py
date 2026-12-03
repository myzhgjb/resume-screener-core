"""纯标准库 TF-IDF 向量化与余弦相似度。

公式：
  tf(t,d)  = 1 + log(原始词频)          # 平滑词频，抑制高频词过度主导
  idf(t)   = 1 + log((1+N) / (1+df(t))) # 平滑 IDF，避免除以 0
  w(t,d)   = tf(t,d) * idf(t)
  cos(q,d) = Σ w_q*t * w_d*t / (||q|| * ||d||)

向量用稀疏 dict 表示：{词项: 权重}，未出现的词权重为 0，不占内存。
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Iterable

from .textutil import tokenize

DEFAULT_TOKENIZER: Callable[[str], list[str]] = tokenize


class TFIDFVectorizer:
    """可复用词表的 TF-IDF 向量化器。

    用法：vectorizer.fit(corpus) 后，对任意文档 transform 得到稀疏向量。
    必须与计算相似度的文档使用同一个向量化器，保证 IDF 口径一致。
    """

    def __init__(self, tokenizer: Callable[[str], list[str]] | None = None):
        self.tokenizer = tokenizer or DEFAULT_TOKENIZER
        self.n_docs = 0
        self.df: Counter[str] = Counter()
        self.idf: dict[str, float] = {}
        self.vocabulary: dict[str, int] = {}

    def fit(self, corpus: Iterable[str]) -> "TFIDFVectorizer":
        """在语料上统计文档频率，构建词表与 IDF。"""
        docs = list(corpus)
        self.n_docs = len(docs)
        self.df = Counter()
        for doc in docs:
            self.df.update(set(self.tokenizer(doc)))
        self.idf = {
            term: 1.0 + math.log((1 + self.n_docs) / (1 + freq))
            for term, freq in self.df.items()
        }
        self.vocabulary = {term: i for i, term in enumerate(sorted(self.idf))}
        return self

    def transform(self, doc: str) -> dict[str, float]:
        """把单篇文档转成稀疏 TF-IDF 向量。"""
        if not self.idf:
            raise RuntimeError("请先调用 fit() 构建词表")
        tf = Counter(self.tokenizer(doc))
        return {
            term: (1.0 + math.log(count)) * self.idf[term]
            for term, count in tf.items()
            if term in self.idf
        }

    def fit_transform(self, corpus: Iterable[str]) -> list[dict[str, float]]:
        """拟合并返回语料中每篇文档的向量。"""
        docs = list(corpus)
        self.fit(docs)
        return [self.transform(doc) for doc in docs]


class CosineSimilarity:
    """稀疏向量余弦相似度计算器（纯静态方法）。"""

    @staticmethod
    def score(left: dict[str, float], right: dict[str, float]) -> float:
        """返回 [0, 1] 区间的相似度；任一向量为空时为 0。"""
        if not left or not right:
            return 0.0
        shared = left.keys() & right.keys()
        dot = sum(left[term] * right[term] for term in shared)
        left_norm = math.sqrt(sum(v * v for v in left.values()))
        right_norm = math.sqrt(sum(v * v for v in right.values()))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return max(0.0, min(1.0, dot / (left_norm * right_norm)))
