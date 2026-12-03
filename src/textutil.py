"""文本工具：中文 bigram 分词 + 技能词典匹配。

借鉴 ai-resume-screener 的思路：把「中文按字符 bigram、英文按词」的切分方式
作为 TF-IDF 的输入，这样无需 jieba 等第三方分词器也能捕捉中文短语信息。
"""

from __future__ import annotations

import re

# 只有中文字符（不含扩展区）才走 bigram 分支
_HAN = re.compile(r"[\u4e00-\u9fff]")
_SEGMENT = re.compile(r"[\u4e00-\u9fff]+|[a-z][a-z0-9+#.\-]*|\d+(?:\.\d+)?")

# 规范技能名 -> 别名列表（小写）。别名命中用边界匹配，避免 git 命中 digital。
SKILL_ALIASES: dict[str, list[str]] = {
    "Python": ["python", "python3", "py3"],
    "Java": ["java"],
    "Go": ["golang", "go语言"],
    "C++": ["c++"],
    "SQL": ["sql", "mysql", "postgresql", "sqlite"],
    "Redis": ["redis"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Git": ["git"],
    "Linux": ["linux"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow"],
    "机器学习": ["机器学习", "machine learning"],
    "深度学习": ["深度学习", "deep learning"],
    "NLP": ["nlp", "自然语言处理"],
    "推荐系统": ["推荐系统"],
    "数据分析": ["数据分析"],
    "Spark": ["spark"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Vue": ["vue"],
    "React": ["react"],
    "英语": ["英语", "cet-6", "雅思"],
    "沟通协作": ["沟通", "协作"],
    "项目管理": ["项目管理"],
}


def tokenize(text: str) -> list[str]:
    """中文按字符 bigram 切分，英文/数字按词切分，全部转小写。

    例如 "机器学习" -> ["机器", "器学", "学习"]；
    "Python3" -> ["python3"]。
    """
    tokens: list[str] = []
    for seg in _SEGMENT.findall(text.lower()):
        if _HAN.match(seg):
            if len(seg) == 1:
                tokens.append(seg)
            else:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
        else:
            tokens.append(seg)
    return tokens


def _contains_alias(text_low: str, alias: str) -> bool:
    """判断别名是否出现。中文用子串匹配，英文用单词边界匹配。"""
    if _HAN.search(alias):
        return alias in text_low
    pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
    return re.search(pattern, text_low) is not None


def extract_skills(text: str, aliases: dict[str, list[str]] | None = None) -> list[str]:
    """按技能词典从文本中抽取规范技能名，按出现顺序去重。"""
    aliases = aliases or SKILL_ALIASES
    lowered = text.lower()
    found: list[str] = []
    for canonical, alias_list in aliases.items():
        if any(_contains_alias(lowered, alias) for alias in alias_list):
            found.append(canonical)
    return found
