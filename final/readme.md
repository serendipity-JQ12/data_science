# 某品牌手机用户评论数据分析与情感建模实验报告

## 背景介绍 (Background)
- 文本情感分析用于从主观文本中识别情绪倾向，广泛应用于产品与服务评论分析。
- 本实验基于“某品牌手机”海量用户评论数据，目标是理解用户反馈主题与情绪分布，识别满意度与痛点，并构建一个可落地的情感分类模型与评估流程，为产品改进与运营决策提供依据。

## 数据分析 (Data Analysis)
- 数据字段：`机型（model）`、`IMEI（imei）`、`日期（date）`、`类别（category）`、`描述（content）`。
- 数据预处理：
  - 清理嵌入的空字节、去重、规范日期。
  - 中文分词与停用词处理，保留信息性词语。
- 样本结构与主题：
  - 类别维度包含“内置程序”“性能赛道”“续航赛道”“发热赛道”等，反映不同问题域与功能使用场景。
- 关键可视化（运行 `analysis_sentiment.py` 后于 `outputs/` 生成）：
  - 类别分布：`outputs/category_distribution.png`
  - 情感分布：`outputs/sentiment_distribution.png`
  - 各类别情感占比（堆叠条形）：`outputs/sentiment_by_category.png`
  - 每日平均情感趋势（若日期完整）：`outputs/daily_sentiment.png`
- 高频关键词（Top-N）：
  - 正向：见 `outputs/top_keywords_正向.csv`
  - 中性：见 `outputs/top_keywords_中性.csv`
  - 负向：见 `outputs/top_keywords_负向.csv`
- 词云（直观展示主导词汇）：
  - 正向词云：`outputs/wordcloud_positive.png`
  - 负向词云：`outputs/wordcloud_negative.png`

## 建模和评估 (Modeling and Assessment)
- 标签策略：使用 `SnowNLP` 情感分数（0—1）并结合表情标注与关键词进行规则微调，划分为三类标签（正向/中性/负向）。这是弱监督标签，利于快速构建原型。
- 特征工程：`TF-IDF`（1-2元组）+ `jieba` 分词，过滤停用词。
- 分类器：`Logistic Regression`，训练-测试划分（80/20），并输出分类报告与混淆矩阵。
- 评估结果：
  - 分类报告：`outputs/model_classification_report.txt`
  - 混淆矩阵：`outputs/model_confusion_matrix.png`
- 说明：由于使用弱监督标签，评估指标主要用于比较不同特征或模型选择的相对效果，并不等同于人工标注的绝对准确率。

## 结果和结论 (The Results or Conclusions)
- 用户反馈主题广泛，既包含功能使用与咨询，也包含具体问题（如发热、续航、APP兼容与外屏适配）与正向体验（外观、自拍、便捷交互等）。
- 情感总体分布呈现多样化，部分类别（例如“发热赛道”“续航赛道”）的负向比例相对更高，值得重点关注；功能/外观类话题往往更偏正向。
- 关键词与词云揭示了用户高频关注点，可作为产品迭代的优先线索。
- 弱监督情感模型能较好区分明显正/负样本，可用于舆情监控与趋势分析的自动化基础模块。

## 决策建议 (Decision-making Suggestions)
- 产品优化：
  - 发热与耗电问题：结合设备监测与场景优化（如刷新率管理、性能功耗平衡）优先迭代。
  - 外屏与第三方应用适配：扩充适配列表与场景覆盖（扫码支付、输入法、社交App留言/评论区展示等）。
- 运营与服务：
  - 针对负向高发话题建立知识库与FAQ，缩短用户问题响应时间。
  - 利用外屏的独特交互进行精品内容运营与新功能宣导，提高正向反馈占比。
- 后续数据工作：
  - 增加人工标注小样本，提升监督模型的指标与稳定性。
  - 引入更丰富的停用词与领域词典，优化特征与情感打分。

## 程序源码（Source Code Download Link）
- 源码路径：`c:\Users\cly\Desktop\final\analysis_sentiment.py`
- 输出目录：`c:\Users\cly\Desktop\final\outputs\`
- 如需提交“下载链接”，可将上述脚本与 `outputs/` 打包上传至课程平台或网盘，链接附于此处。

## 附图示例
- ![类别分布](outputs/category_distribution.png)
- ![情感分布](outputs/sentiment_distribution.png)
- ![各类别情感占比](outputs/sentiment_by_category.png)
- ![每日平均情感趋势](outputs/daily_sentiment.png)
- ![正向词云](outputs/wordcloud_positive.png)
- ![负向词云](outputs/wordcloud_negative.png)
- ![混淆矩阵](outputs/model_confusion_matrix.png)