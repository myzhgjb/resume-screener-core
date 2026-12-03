"""CLI 演示入口：3 份模拟简历 + 1 份 JD，跑通完整筛选流水线。

用法：python -m src.cli demo
"""

from __future__ import annotations

import sys

from .analyzer import ExplainGenerator
from .parser import JDParser, ResumeParser
from .ranking import RankingEngine
from .textutil import tokenize
from .tfidf import CosineSimilarity, TFIDFVectorizer

JD_TEXT = """岗位：Python 后端工程师
任职要求：
- 3年以上 Python 开发经验
- 熟练掌握 Django 或 Flask，熟悉 SQL 与 Redis
- 本科及以上学历
- 具备良好的沟通协作能力
加分项：
- 有 Docker / Kubernetes 部署经验优先
- 熟悉 PyTorch 机器学习加分
"""

RESUMES: list[tuple[str, str]] = [
    (
        "陈明",
        """姓名：陈明
5年以上 Python 开发经验，本科毕业于计算机专业。
技能：Python、Django、Flask、SQL、Redis、Docker、Kubernetes、Git、Linux。
项目：电商订单系统，使用 Django 与 Redis 支撑高并发查询。
项目：数据同步平台，基于 Python 与 Docker 容器化部署。
熟悉 PyTorch 机器学习模型训练，具备良好的沟通协作能力。""",
    ),
    (
        "李瑶",
        """姓名：李瑶
2年 Java 开发经验，本科。
技能：Java、SQL、Python、Flask、Git、Linux。
项目：内部报表工具，使用 Flask 提供查询接口。
自学 Python 与 Redis，参与过团队协作开发。""",
    ),
    (
        "王楠",
        """姓名：王楠
1年相关工作经验，硕士。
技能：Python、Pandas、NumPy、数据分析、机器学习。
项目：用户行为分析项目，用 Python 完成数据清洗与可视化。
希望转向后端开发方向。""",
    ),
]


def demo() -> None:
    print("=" * 64)
    print("resume-screener-core 简历筛选与 JD 匹配演示")
    print("=" * 64)

    print("\n[1] 解析 JD：区分必备技能与加分技能")
    jd = JDParser().parse(JD_TEXT)
    print(f"  岗位：{jd.title}")
    print(f"  必备技能：{', '.join(jd.required_skills)}")
    print(f"  加分技能：{', '.join(jd.bonus_skills)}")
    print(f"  年限要求：{jd.years_required:g} 年 / 学历要求：{jd.education_required or '不限'}")

    print("\n[2] 解析 3 份简历")
    parser = ResumeParser()
    for name, text in RESUMES:
        p = parser.parse(text)
        print(f"  {p.name:<6} 技能{len(p.skills)}项 年限{p.years:g} 学历{p.education or '未注明'} 项目{len(p.projects)}个")

    print("\n[3] TF-IDF 向量化 + 中文 bigram 分词")
    sample_tokens = tokenize("机器学习与后端开发")[:8]
    print(f"  '机器学习与后端开发' bigram 切片示例：{sample_tokens}")
    vec = TFIDFVectorizer().fit([JD_TEXT] + [t for _, t in RESUMES])
    jd_v = vec.transform(JD_TEXT)
    print(f"  词表大小：{len(vec.vocabulary)}  JD 向量非零维度：{len(jd_v)}")
    print(f"  稀有词 'redis' 的 IDF：{vec.idf.get('redis', 0):.4f}（高于常见 bigram）")
    print("   cosine(JD, 陈明) =", f"{CosineSimilarity.score(jd_v, vec.transform(RESUMES[0][1])):.4f}")

    print("\n[4] 批量排序与可解释理由")
    engine = RankingEngine(JD_TEXT)
    ranked = engine.rank(RESUMES)
    for i, result in enumerate(ranked, 1):
        print(f"\n  #{i} {result.name}  综合得分 {result.score:.1f}")
        for line in result.explanation.splitlines():
            print(f"      {line}")

    print("\n[5] 偏见提示与人工复核声明")
    print(f"  {ExplainGenerator.FAIRNESS_NOTE}")
    print("  本工具仅供工程演示，不做自动化筛选决策；是否进入面试须由人工判断。")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "demo":
        demo()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
