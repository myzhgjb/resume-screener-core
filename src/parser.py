"""结构化解析器：把非结构化简历 / JD 文本变成可计算的结构。

刻意只依赖正则与词典，不做任何模型调用：
- ResumeParser 抽取姓名、技能、工作年限、学历、项目经历
- JDParser 按「基本要求 / 加分项」分段抽取必备技能与加分技能
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .textutil import SKILL_ALIASES, extract_skills

# 学历等级：数值越大越高，用于「是否满足学历要求」的比较
EDU_RANK: dict[str, int] = {
    "高中": 0,
    "大专": 1,
    "本科": 2,
    "硕士": 3,
    "研究生": 3,
    "博士": 4,
}

_YEARS_PATTERNS = (
    # "5年以上 Python 开发经验" / "2年 Java 开发经验"：允许年限与「经验」之间
    # 夹少量其他词，但限制在 12 个字符内，避免跨句误匹配
    r"(\d+(?:\.\d+)?)\s*年[^。；;\n]{0,12}?经验",
    r"经验\s*[:：]?\s*(\d+(?:\.\d+)?)\s*年",
    r"(?:工作|开发|从业|相关)\s*(\d+(?:\.\d+)?)\s*年",
)


def _extract_years(text: str) -> float:
    """从文本中抽取工作年限；找不到返回 0.0。"""
    for pattern in _YEARS_PATTERNS:
        m = re.search(pattern, text)
        if m:
            return float(m.group(1))
    return 0.0


def _extract_education(text: str) -> str:
    """抽取最高学历关键词，找不到返回空字符串。"""
    found = [degree for degree in EDU_RANK if degree in text]
    return max(found, key=lambda d: EDU_RANK[d]) if found else ""


def _edu_rank(degree: str) -> int:
    return EDU_RANK.get(degree, 0)


@dataclass
class ResumeProfile:
    """简历结构化结果。"""

    name: str
    skills: list[str]
    years: float
    education: str
    edu_rank: int
    projects: list[str] = field(default_factory=list)


@dataclass
class JDProfile:
    """岗位描述结构化结果。"""

    title: str
    required_skills: list[str]
    bonus_skills: list[str]
    years_required: float
    education_required: str
    edu_rank_required: int


class ResumeParser:
    """简历解析器：姓名 / 技能 / 年限 / 学历 / 项目。"""

    def __init__(self, aliases: dict[str, list[str]] | None = None):
        self.aliases = aliases or SKILL_ALIASES

    def parse(self, text: str) -> ResumeProfile:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        name = self._extract_name(lines[0]) if lines else "未知候选人"
        education = _extract_education(text)
        return ResumeProfile(
            name=name,
            skills=extract_skills(text, self.aliases),
            years=_extract_years(text),
            education=education,
            edu_rank=_edu_rank(education),
            projects=self._extract_projects(lines),
        )

    @staticmethod
    def _extract_name(first_line: str) -> str:
        """首行形如「姓名：张三」或「张三」都支持。"""
        m = re.match(r"(?:姓名|候选人)\s*[:：]\s*(.+)", first_line)
        name = m.group(1).strip() if m else first_line
        return re.split(r"[\s|｜·,，]", name)[0][:20] or "未知候选人"

    @staticmethod
    def _extract_projects(lines: list[str]) -> list[str]:
        """抽取包含「项目」字样的短行，作为项目经历摘要。"""
        projects: list[str] = []
        for line in lines:
            if "项目" not in line or len(line) > 60:
                continue
            m = re.search(r"项目\s*[:：]\s*([^，。；,;]+)", line)
            if m:
                clean = m.group(1).strip()[:36]
            else:
                clean = re.sub(r"^[\-\u2022*·\d.、\s]+", "", line)[:36]
            if clean and clean not in projects:
                projects.append(clean)
        return projects[:5]


class JDParser:
    """JD 解析器：区分必备技能与加分技能。

    规则：出现「加分项 / 优先条件 / bonus」之后的内容算加分集合，
    之前的算必备集合。这样「有 X 经验优先」不会被误当成必备技能。
    """

    _BONUS_MARKERS = ("加分项", "加分", "优先条件", "优先项", "bonus")
    _SPLIT_MARKERS = ("任职要求", "岗位要求", "职位要求", "你需要", "我们希望")

    def __init__(self, aliases: dict[str, list[str]] | None = None):
        self.aliases = aliases or SKILL_ALIASES

    def parse(self, text: str) -> JDProfile:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        title = self._extract_title(lines[0]) if lines else "未知岗位"
        bonus_at = next(
            (i for i, line in enumerate(lines) if any(m in line for m in self._BONUS_MARKERS)),
            len(lines),
        )
        required_text = "\n".join(lines[:bonus_at])
        bonus_text = "\n".join(lines[bonus_at:])
        education = _extract_education(required_text)
        return JDProfile(
            title=title,
            required_skills=extract_skills(required_text, self.aliases),
            bonus_skills=[
                s for s in extract_skills(bonus_text, self.aliases)
                if s not in extract_skills(required_text, self.aliases)
            ],
            years_required=_extract_years(required_text),
            education_required=education,
            edu_rank_required=_edu_rank(education),
        )

    @staticmethod
    def _extract_title(first_line: str) -> str:
        m = re.match(r"(?:岗位|职位|标题)\s*[:：]\s*(.+)", first_line)
        return (m.group(1).strip() if m else first_line)[:30]
