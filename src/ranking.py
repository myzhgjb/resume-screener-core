"""批量排序引擎：把 JD 与多份简历串成一条完整流水线。

流程：JD/简历结构化 -> 同一语料拟合 TF-IDF -> 余弦相似度 ->
技能缺口分析 -> 加权评分 -> 生成解释 -> 按分数降序排名。
"""

from __future__ import annotations

from dataclasses import dataclass

from .analyzer import ExplainGenerator, ScoreBreakdown, SkillGap, SkillGapAnalyzer
from .parser import JDParser, ResumeParser
from .tfidf import CosineSimilarity, TFIDFVectorizer

DEFAULT_WEIGHTS: dict[str, float] = {
    "skill": 0.55,
    "semantic": 0.30,
    "years": 0.10,
    "education": 0.05,
}


@dataclass
class MatchResult:
    """单个候选人的匹配结果。"""

    name: str
    score: float
    gap: SkillGap
    breakdown: ScoreBreakdown
    explanation: str
    semantic_similarity: float


class RankingEngine:
    """对候选人批量打分排序。"""

    def __init__(
        self,
        jd_text: str,
        weights: dict[str, float] | None = None,
    ):
        self.jd = JDParser().parse(jd_text)
        self.jd_text = jd_text
        self.weights = weights or DEFAULT_WEIGHTS
        self.resume_parser = ResumeParser()
        self.gap_analyzer = SkillGapAnalyzer()
        self.explainer = ExplainGenerator()

    def rank(self, resumes: list[tuple[str, str]]) -> list[MatchResult]:
        """resumes 为 [(姓名, 简历正文), ...]，返回按分数降序的结果。"""
        if not resumes:
            return []

        texts = [self.jd_text] + [text for _, text in resumes]
        vectorizer = TFIDFVectorizer().fit(texts)
        jd_vector = vectorizer.transform(self.jd_text)

        results: list[MatchResult] = []
        for name, text in resumes:
            profile = self.resume_parser.parse(text)
            # 以简历中解析出的姓名为准，传入的名字仅作为兜底
            display_name = profile.name if profile.name != "未知候选人" else name
            profile.name = display_name
            resume_vector = vectorizer.transform(text)
            semantic = CosineSimilarity.score(jd_vector, resume_vector)
            gap = self.gap_analyzer.analyze(profile, self.jd)
            breakdown = self.explainer.compute_breakdown(
                coverage=gap.coverage,
                semantic=semantic,
                years_fit=self.explainer.years_fit(profile, self.jd),
                education_fit=self.explainer.education_fit(profile, self.jd),
                weights=self.weights,
            )
            explanation = self.explainer.explain(profile, self.jd, gap, breakdown)
            results.append(
                MatchResult(
                    name=display_name,
                    score=breakdown.final_score,
                    gap=gap,
                    breakdown=breakdown,
                    explanation=explanation,
                    semantic_similarity=semantic,
                )
            )

        return sorted(results, key=lambda r: (-r.score, r.name))

    @staticmethod
    def fairness_note() -> str:
        return ExplainGenerator.FAIRNESS_NOTE
