"""技能缺口分析与可解释性生成。

所有解释都基于可追溯的中间量（命中技能、覆盖率、语义相似度、年限/学历匹配），
不使用年龄、性别、婚育、院校等敏感特征；输出末尾固定附人工复核提示。
"""

from __future__ import annotations

from dataclasses import dataclass

from .parser import JDProfile, ResumeProfile
from .textutil import SKILL_ALIASES


@dataclass
class SkillGap:
    """必备技能与加分技能的命中情况。"""

    matched: list[str]
    missing: list[str]
    bonus_matched: list[str]
    coverage: float


class SkillGapAnalyzer:
    """对比简历技能集合与 JD 技能集合。"""

    def analyze(self, resume: ResumeProfile, jd: JDProfile) -> SkillGap:
        resume_skills = set(resume.skills)
        required = set(jd.required_skills)
        matched = sorted(required & resume_skills)
        missing = sorted(required - resume_skills)
        bonus_matched = sorted(set(jd.bonus_skills) & resume_skills)
        coverage = len(matched) / len(required) if required else 1.0
        return SkillGap(matched, missing, bonus_matched, round(coverage, 4))


@dataclass
class ScoreBreakdown:
    """综合得分的四个可解释分项。"""

    skill_coverage: float
    semantic_similarity: float
    years_fit: float
    education_fit: float
    final_score: float


class ExplainGenerator:
    """把分项得分翻译成人类可读的匹配理由。"""

    FAIRNESS_NOTE = (
        "公平性说明：本评分仅使用技能、年限、学历与文本语义，"
        "不包含性别/年龄/婚育/籍贯/院校等敏感特征；结果仅供人工复核参考。"
    )

    @staticmethod
    def years_fit(resume: ResumeProfile, jd: JDProfile) -> float:
        """年限匹配：达标为 1；不足时按比例折算，无要求为 1。"""
        need = jd.years_required
        if need <= 0:
            return 1.0
        return min(1.0, round(resume.years / need, 4))

    @staticmethod
    def education_fit(resume: ResumeProfile, jd: JDProfile) -> float:
        """学历匹配：达标为 1，略低为 0.6，无要求为 1。"""
        if jd.edu_rank_required <= 0:
            return 1.0
        if resume.edu_rank >= jd.edu_rank_required:
            return 1.0
        return 0.6 if resume.edu_rank == jd.edu_rank_required - 1 else 0.3

    @staticmethod
    def compute_breakdown(
        coverage: float,
        semantic: float,
        years_fit: float,
        education_fit: float,
        weights: dict[str, float],
    ) -> ScoreBreakdown:
        """按权重合成 0-100 分。权重自动归一化，避免调用方配错。"""
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("权重之和必须为正数")
        parts = {
            "skill": coverage,
            "semantic": semantic,
            "years": years_fit,
            "education": education_fit,
        }
        raw = sum(parts[key] * weights[key] for key in parts) / total
        return ScoreBreakdown(
            skill_coverage=round(coverage, 4),
            semantic_similarity=round(semantic, 4),
            years_fit=round(years_fit, 4),
            education_fit=round(education_fit, 4),
            final_score=round(raw * 100, 1),
        )

    def explain(
        self,
        resume: ResumeProfile,
        jd: JDProfile,
        gap: SkillGap,
        breakdown: ScoreBreakdown,
    ) -> str:
        """生成逐条可核对的解释文本。"""
        w = "55%技能覆盖 / 30%语义相似 / 10%年限 / 5%学历"
        lines = [
            f"命中必备技能 {len(gap.matched)}/{len(jd.required_skills)}："
            f"{', '.join(gap.matched) if gap.matched else '无'}",
            f"缺失技能：{', '.join(gap.missing) if gap.missing else '无'}",
            f"加分项命中：{', '.join(gap.bonus_matched) if gap.bonus_matched else '无'}",
            f"工作年限：{resume.years:g} 年 / 要求 {jd.years_required:g} 年（匹配度 {breakdown.years_fit:.0%}）",
            f"学历：{resume.education or '未注明'} / 要求 {jd.education_required or '不限'}",
            f"语义相似度（TF-IDF 余弦）：{breakdown.semantic_similarity:.4f}",
            f"综合得分：{breakdown.final_score:.1f} = {w}",
            self.FAIRNESS_NOTE,
        ]
        return "\n".join(lines)


# 暴露默认技能词典，方便外部扩展而不必改动解析器
DEFAULT_ALIASES = SKILL_ALIASES
