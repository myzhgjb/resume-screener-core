"""resume-screener-core 单元测试：覆盖分词、解析、TF-IDF、相似度、缺口、解释与排序。

运行：python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analyzer import ExplainGenerator, SkillGapAnalyzer  # noqa: E402
from src.cli import JD_TEXT, RESUMES  # noqa: E402
from src.parser import JDParser, ResumeParser  # noqa: E402
from src.ranking import RankingEngine  # noqa: E402
from src.textutil import extract_skills, tokenize  # noqa: E402
from src.tfidf import CosineSimilarity, TFIDFVectorizer  # noqa: E402


class TestTextUtils(unittest.TestCase):
    def test_chinese_bigram(self):
        self.assertEqual(tokenize("机器学习"), ["机器", "器学", "学习"])
        self.assertEqual(tokenize("Python3"), ["python3"])

    def test_skill_alias_word_boundary(self):
        skills = extract_skills("我们做 digital 产品，熟悉 Python3 和 Redis")
        self.assertIn("Python", skills)
        self.assertIn("Redis", skills)
        self.assertNotIn("Git", skills)  # digital 中的 git 不应误命中


class TestParsers(unittest.TestCase):
    def test_resume_parser(self):
        profile = ResumeParser().parse(RESUMES[0][1])
        self.assertEqual(profile.name, "陈明")
        self.assertEqual(profile.years, 5.0)
        self.assertEqual(profile.education, "本科")
        self.assertIn("Django", profile.skills)
        self.assertEqual(len(profile.projects), 2)

    def test_resume_parser_without_optional_fields(self):
        profile = ResumeParser().parse("姓名：测试者\n熟悉 Python 编程。")
        self.assertEqual(profile.name, "测试者")
        self.assertEqual(profile.years, 0.0)
        self.assertEqual(profile.education, "")
        self.assertEqual(profile.projects, [])

    def test_jd_parser(self):
        jd = JDParser().parse(JD_TEXT)
        self.assertEqual(jd.title, "Python 后端工程师")
        for skill in ("Python", "SQL", "Redis", "Django"):
            self.assertIn(skill, jd.required_skills)
        for skill in ("Docker", "Kubernetes", "PyTorch"):
            self.assertIn(skill, jd.bonus_skills)
        self.assertEqual(jd.years_required, 3.0)
        self.assertEqual(jd.education_required, "本科")


class TestTFIDF(unittest.TestCase):
    def test_rare_term_has_higher_idf(self):
        corpus = ["机器学习 机器学习", "机器学习 后端", "机器学习 后端"]
        vec = TFIDFVectorizer().fit(corpus)
        self.assertGreater(vec.idf["学习"], 0)  # 常见 bigram
        self.assertGreater(vec.idf["后端"], 0)
        # 只出现在 1 篇文档里的 bigram 应比出现在 3 篇里的更稀有
        rare = TFIDFVectorizer().fit(["机器学习 后端"] + ["机器学习 算法", "机器学习 算法"])
        self.assertGreater(rare.idf["算法"], rare.idf["学习"])

    def test_tf_scales_weight(self):
        vec = TFIDFVectorizer().fit(["机器学习", "后端开发"])
        once = vec.transform("机器学习")
        twice = vec.transform("机器学习 机器学习")
        self.assertGreater(twice["学习"], once["学习"])

    def test_transform_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            TFIDFVectorizer().transform("任意文本")

    def test_cosine_identical_orthogonal_empty(self):
        self.assertAlmostEqual(CosineSimilarity.score({"a": 1.0, "b": 2.0}, {"a": 1.0, "b": 2.0}), 1.0)
        self.assertEqual(CosineSimilarity.score({"a": 1.0}, {"b": 1.0}), 0.0)
        self.assertEqual(CosineSimilarity.score({}, {"a": 1.0}), 0.0)


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.jd = JDParser().parse(JD_TEXT)
        self.resume = ResumeParser().parse(RESUMES[1][1])

    def test_skill_gap(self):
        gap = SkillGapAnalyzer().analyze(self.resume, self.jd)
        self.assertIn("Flask", gap.matched)
        self.assertIn("Django", gap.missing)
        self.assertAlmostEqual(gap.coverage, 5 / 6, places=4)

    def test_years_and_education_fit(self):
        self.assertAlmostEqual(ExplainGenerator.years_fit(self.resume, self.jd), 2 / 3, places=4)
        self.assertEqual(ExplainGenerator.education_fit(self.resume, self.jd), 1.0)

    def test_explanation_contains_components(self):
        gap = SkillGapAnalyzer().analyze(self.resume, self.jd)
        breakdown = ExplainGenerator.compute_breakdown(
            gap.coverage, 0.2, 0.67, 1.0, {"skill": 0.55, "semantic": 0.3, "years": 0.1, "education": 0.05}
        )
        text = ExplainGenerator().explain(self.resume, self.jd, gap, breakdown)
        self.assertIn("命中必备技能", text)
        self.assertIn("缺失技能", text)
        self.assertIn("语义相似度", text)
        self.assertIn("公平性说明", text)
        self.assertIn("人工复核", text)


class TestRanking(unittest.TestCase):
    def test_ranking_order_and_range(self):
        ranked = RankingEngine(JD_TEXT).rank(RESUMES)
        self.assertEqual(len(ranked), 3)
        self.assertEqual(ranked[0].name, "陈明")
        self.assertGreaterEqual(ranked[0].score, ranked[1].score)
        self.assertGreaterEqual(ranked[1].score, ranked[2].score)
        self.assertTrue(all(0 <= r.score <= 100 for r in ranked))

    def test_weights_normalized(self):
        engine = RankingEngine(JD_TEXT)
        normal = engine.rank(RESUMES)
        doubled = RankingEngine(JD_TEXT, {k: v * 2 for k, v in {
            "skill": 0.55, "semantic": 0.3, "years": 0.1, "education": 0.05
        }.items()}).rank(RESUMES)
        self.assertEqual([r.score for r in normal], [r.score for r in doubled])

    def test_empty_resumes(self):
        self.assertEqual(RankingEngine(JD_TEXT).rank([]), [])


if __name__ == "__main__":
    unittest.main()
