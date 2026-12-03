# resume-screener-core — 简历筛选与 JD 匹配（纯标准库实现）

> 借鉴开源项目 **ai-resume-screener** 的「TF-IDF + 余弦相似度」核心思想，用 Python 标准库复刻一条可解释、可审计的简历匹配流水线。零第三方依赖，Windows + Python 3.13 开箱即跑。

**重要声明：本项目仅供工程演示，不做自动化筛选决策。** 所有分数都必须经过人工复核；系统刻意不采集性别、年龄、婚育、籍贯、院校等敏感特征，并在每份解释末尾输出偏见提示。

## 一、它解决什么问题

| 痛点 | 本项目的解法 |
| --- | --- |
| 简历和 JD 都是非结构化文本，无法直接比较 | `ResumeParser` / `JDParser` 抽取技能、年限、学历、项目、必备项与加分项 |
| 关键词匹配太死板，换个说法就漏掉 | 中文字符 bigram + 平滑 TF-IDF 计算语义相似度 |
| 打了分却说不清为什么 | `ExplainGenerator` 逐项列出命中技能、缺失技能、分数构成 |
| 担心算法暗含歧视 | 规则层排除敏感特征，输出固定偏见提示，强制人工复核 |

## 二、核心架构

```
   JD 文本 ──► JDParser ──► 必备技能 / 加分技能 / 年限 / 学历
                  │                              │
                  │                              ▼
   N 份简历 ──► ResumeParser ──► 技能 / 年限 / 学历 / 项目 ──► SkillGapAnalyzer
                  │                              │              (命中 / 缺失 / 覆盖率)
                  ▼                              ▼
         TFIDFVectorizer.fit(JD + 所有简历) ──► CosineSimilarity
                  │                              │
                  └──────────┬───────────────────┘
                             ▼
                   加权评分（55% 技能覆盖 + 30% 语义相似 + 10% 年限 + 5% 学历）
                             ▼
                  ExplainGenerator ──► RankingEngine ──► 排名 + 解释 + 偏见提示
```

关键设计：

- **中文 bigram 分词**：不依赖 jieba，`机器学习` 切成 `机器/器学/学习`，能捕捉短语信息；英文按单词切并做技能别名边界匹配（`digital` 不会误命中 `git`）。
- **平滑公式**：`tf = 1 + log(词频)`，`idf = 1 + log((1+N)/(1+df))`，稀有词权重更高，避免常见词淹没区分度。
- **分段解析 JD**：出现「加分项 / 优先条件 / bonus」之后的内容单独归为加分集合，避免「有 X 经验优先」被误判为必备。
- **可解释 + 偏见提示 + 人工复核**：分数由四个可核对的分项合成；每条解释都带公平性说明；README、CLI、解释文本三处声明不做自动化决策。

## 三、目录结构

```
resume-screener/
├── src/
│   ├── __init__.py
│   ├── textutil.py    # 中文 bigram 分词 + 技能词典/别名边界匹配
│   ├── parser.py      # ResumeParser / JDParser 结构化解析
│   ├── tfidf.py       # TFIDFVectorizer / CosineSimilarity
│   ├── analyzer.py    # SkillGapAnalyzer / ExplainGenerator / 分项评分
│   ├── ranking.py     # RankingEngine 批量打分排序
│   └── cli.py         # 命令行演示入口
├── tests/
│   ├── test_screener.py    # 15 项单元测试
│   └── make_screenshots.py # 截图生成脚本
├── screenshots/
│   ├── 01-cli-demo.png
│   └── 02-unit-tests.png
├── README.md
└── .gitignore
```

## 四、运行过程（本人实测，Windows + Python 3.13）

### 环境要求

仅需 Python 3.8+，无需 `pip install`。生成截图时才需要 Pillow（可选）。

### 步骤 1：运行完整筛选演示

```bash
cd resume-screener
python -m src.cli demo
```

真实输出见截图 `screenshots/01-cli-demo.png`：

![CLI 筛选演示](screenshots/01-cli-demo.png)

演示依次完成五件事：

1. **解析 JD**：必备技能 `Python, SQL, Redis, Django, Flask, 沟通协作`；加分技能 `Docker, Kubernetes, PyTorch, 机器学习`；要求 3 年 / 本科。
2. **解析 3 份简历**：陈明（5 年 / 技能 12 项 / 项目 2 个）、李瑶（2 年 / 技能 8 项）、王楠（1 年 / 技能 5 项 / 硕士）。
3. **向量化**：词表 147 维，JD 向量 54 个非零维度，`redis` 的 IDF 为 `1.2231`，`cosine(JD, 陈明) = 0.3698`。
4. **排序与解释**：陈明 81.1 分（命中 6/6 必备 + 4 项加分）、李瑶 61.4 分（缺 Django）、王楠 19.8 分（仅命中 Python）。
5. **偏见提示**：明确声明不使用敏感特征，结果仅供人工复核，不做自动化决策。

### 步骤 2：运行单元测试

```bash
python -m unittest discover -s tests -v
```

真实输出见截图 `screenshots/02-unit-tests.png`：

![单元测试](screenshots/02-unit-tests.png)

15 项测试覆盖中文 bigram、技能别名边界、简历/JD 解析、IDF 稀有度、TF 缩放、未拟合保护、余弦相似度、技能缺口、年限/学历匹配、解释内容、排序稳定性、权重归一化与空输入，全部通过。

### 步骤 3：在代码中复用引擎

```python
from src.ranking import RankingEngine

engine = RankingEngine(jd_text)
for result in engine.rank([("张三", resume_text), ("李四", other_text)]):
    print(result.name, result.score, result.gap.missing)
    print(result.explanation)
```

### 步骤 4：重新生成截图（可选）

```bash
pip install pillow
"C:/Users/mayuzhou/.workbuddy/binaries/python/envs/default/Scripts/python.exe" tests/make_screenshots.py
```

脚本以 `stderr=subprocess.STDOUT` 捕获 unittest 输出，并使用 `C:/Windows/Fonts/msyh.ttc` 渲染中文。

## 五、与原版 ai-resume-screener 的差距

这是教学向精简实现，刻意省略：真实 PDF/DOCX 解析、大规模语料、BERT 等语义模型、Web 界面、数据库与 A/B 评估。保留的是最值得借鉴的内核——**结构化抽取 + TF-IDF 语义相似度 + 可解释评分**。原版侧重效果指标，本版侧重「每个分数都能讲清楚来源」以及负责任 AI 的偏见提示与人工复核。

## 六、许可

MIT — 可自由使用、修改、商用。
