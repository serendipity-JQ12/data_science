# -*- coding: utf-8 -*-
import os
import io
import re
import json
import math
import string
import datetime as dt
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import jieba
import jieba.analyse
from snownlp import SnowNLP

from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from wordcloud import WordCloud


def ensure_dirs():
    out_dir = os.path.join(os.getcwd(), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def configure_chinese_font():
    # 全局中文字体配置，避免 Matplotlib 中文乱码
    font_candidates = [
        ("Microsoft YaHei", r"C:\Windows\Fonts\msyh.ttc"),
        ("SimHei", r"C:\Windows\Fonts\simhei.ttf"),
        ("FangSong", r"C:\Windows\Fonts\simfang.ttf"),
    ]
    chosen_name = None
    for name, path in font_candidates:
        if os.path.exists(path):
            try:
                from matplotlib import font_manager as fm
                fm.fontManager.addfont(path)
            except Exception:
                pass
            chosen_name = name
            break
    if chosen_name:
        plt.rcParams["font.sans-serif"] = [chosen_name]
        plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False


def read_and_clean_csv(csv_path):
    # 替换嵌入的空字节并安全解码，随后用 pandas 解析 CSV
    with open(csv_path, "rb") as f:
        raw = f.read().replace(b"\x00", b"")
    text = raw.decode("utf-8", errors="ignore")
    df = pd.read_csv(io.StringIO(text))
    # 字段标准化
    df = df.rename(columns={"机型": "model", "IMEI": "imei", "日期": "date", "类别": "category", "描述": "content"})
    # 清理空文本
    df["content"] = df["content"].astype(str).str.strip()
    df = df[df["content"].str.len() > 0]
    # 类别去空白
    df["category"] = df["category"].astype(str).str.strip()
    # 解析日期
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # 去重
    df = df.drop_duplicates(subset=["imei", "date", "content"])
    return df


def build_stopwords():
    # 基础中文停用词集合（可根据需要扩充）
    cn_stop = {
        "的","了","和","是","我","也","就","都","很","在","有","又","还","没","不","呢","吧","啊","哦","嘛","吗",
        "你","他","她","它","我们","你们","他们",
        "这","那","这个","那个","下","上","里","外",
        "手机","vivo","X","Flip","x","flip","VIVO","手机里",
        "可以","一个","这个","那个","还是","已经","怎么","什么","一下","没有","其它","其他",
    }
    punct = set(string.punctuation)
    ascii_stop = set([c for c in string.ascii_lowercase]) | set([c for c in string.ascii_uppercase])
    digits = set(list("0123456789"))
    return cn_stop | punct | ascii_stop | digits


def extract_emojis_and_keywords(text):
    # 提取类似 [微笑] 的表情标记，并返回关键词命中集合
    emojis = re.findall(r"\[[^\]]+\]", text)
    pos_keys = {"喜欢","满意","好看","很棒","不错","强","可爱","漂亮","优秀","惊喜","牛","赞","流畅","安心","方便"}
    neg_keys = {"不好","不行","问题","投诉","失败","发热","卡","耗电","慢","难受","不满意","不支持","BUG","差","麻烦"}
    hit_pos = {k for k in pos_keys if k in text}
    hit_neg = {k for k in neg_keys if k in text}
    return emojis, hit_pos, hit_neg


def sentiment_score(text):
    # SnowNLP 情感分数（0-1，越大越正向），并结合表情与关键词微调
    try:
        base = SnowNLP(text).sentiments
    except Exception:
        base = 0.5
    emojis, hit_pos, hit_neg = extract_emojis_and_keywords(text)
    pos_emoji = {"[微笑]","[强]","[呲牙]","[OK]"}
    neg_emoji = {"[流泪]","[疑问]","[捂脸]"}
    delta = 0.0
    if any(e in pos_emoji for e in emojis):
        delta += 0.12
    if any(e in neg_emoji for e in emojis):
        delta -= 0.12
    if len(hit_pos) > 0:
        delta += 0.15
    if len(hit_neg) > 0:
        delta -= 0.15
    score = max(0.0, min(1.0, base + delta))
    return score


def label_from_score(score, pos_thr=0.6, neg_thr=0.4):
    if score >= pos_thr:
        return "正向"
    elif score <= neg_thr:
        return "负向"
    else:
        return "中性"


def tokenize(text, stopwords):
    text = re.sub(r"\s+", " ", text)
    tokens = jieba.lcut(text)
    clean = [t for t in tokens if t.strip() and t not in stopwords and not re.match(r"^\[[^\]]+\]$", t)]
    return clean


def top_keywords_by_group(texts, stopwords, topk=30):
    all_tokens = []
    for t in tqdm(texts, desc="分词累计", unit="条"):
        all_tokens.extend(tokenize(t, stopwords))
    cnt = Counter(all_tokens)
    return cnt.most_common(topk)


def make_wordcloud(words_freq, title, out_path):
    # 词云中文字体
    font_candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simfang.ttf",
    ]
    font_path = None
    for fp in font_candidates:
        if os.path.exists(fp):
            font_path = fp
            break
    wc = WordCloud(font_path=font_path, background_color="white", width=1200, height=800)
    wc.generate_from_frequencies(dict(words_freq))
    wc.to_file(out_path)


def plot_category_distribution(df, out_dir):
    plt.figure(figsize=(10,6))
    sns.countplot(data=df, x="category", order=df["category"].value_counts().index)
    plt.xticks(rotation=35, ha="right")
    plt.title("类别分布")
    plt.tight_layout()
    p = os.path.join(out_dir, "category_distribution.png")
    plt.savefig(p, dpi=150)
    plt.close()
    return p


def plot_sentiment_distribution(df, out_dir):
    plt.figure(figsize=(8,6))
    sns.countplot(data=df, x="sentiment_label", order=["负向","中性","正向"], palette="Set2")
    plt.title("情感分布（弱监督标签）")
    plt.tight_layout()
    p = os.path.join(out_dir, "sentiment_distribution.png")
    plt.savefig(p, dpi=150)
    plt.close()
    return p


def plot_sentiment_by_category(df, out_dir):
    plt.figure(figsize=(12,7))
    ct = pd.crosstab(df["category"], df["sentiment_label"], normalize="index")
    ct.plot(kind="bar", stacked=True, color=["#d95f02","#7570b3","#1b9e77"])
    plt.legend(title="情感", loc="upper right")
    plt.ylabel("比例")
    plt.title("各类别情感占比")
    plt.tight_layout()
    p = os.path.join(out_dir, "sentiment_by_category.png")
    plt.savefig(p, dpi=150)
    plt.close()
    return p


def plot_daily_sentiment(df, out_dir):
    d = df.copy()
    d = d.dropna(subset=["date"])
    if d.empty:
        return None
    g = d.groupby(pd.Grouper(key="date", freq="D"))["sentiment_score"].mean().reset_index()
    plt.figure(figsize=(12,5))
    plt.plot(g["date"], g["sentiment_score"], color="#1b9e77")
    plt.title("每日平均情感分数")
    plt.ylabel("情感分数(0-1)")
    plt.xlabel("日期")
    plt.tight_layout()
    p = os.path.join(out_dir, "daily_sentiment.png")
    plt.savefig(p, dpi=150)
    plt.close()
    return p


def train_sentiment_model(df, stopwords, out_dir):
    d = df[["content","sentiment_label"]].dropna()
    pbar = tqdm(total=5, desc="训练与评估", unit="步")

    X_train, X_test, y_train, y_test = train_test_split(
        d["content"], d["sentiment_label"], test_size=0.2, random_state=42, stratify=d["sentiment_label"]
    )
    pbar.update(1)  # 数据划分

    vectorizer = TfidfVectorizer(
        tokenizer=lambda s: tokenize(s, stopwords),
        min_df=5, max_df=0.8, ngram_range=(1,2)
    )
    Xtr = vectorizer.fit_transform(X_train)
    pbar.update(1)  # 特征拟合

    Xte = vectorizer.transform(X_test)
    pbar.update(1)  # 测试特征转换

    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(Xtr, y_train)
    pbar.update(1)  # 模型训练完成

    y_pred = clf.predict(Xte)
    report = classification_report(y_test, y_pred, digits=4)

    rep_path = os.path.join(out_dir, "model_classification_report.txt")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write(report)

    labels = ["负向","中性","正向"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("情感分类混淆矩阵")
    plt.xlabel("预测")
    plt.ylabel("真实")
    plt.tight_layout()
    cm_path = os.path.join(out_dir, "model_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    pbar.update(1)  # 评估与输出完成
    pbar.close()

    return {
        "vectorizer": vectorizer,
        "clf": clf,
        "report_path": rep_path,
        "cm_path": cm_path
    }


def export_top_keywords(df, stopwords, out_dir):
    res = {}
    for lab in tqdm(["负向","中性","正向"], desc="导出Top关键词", unit="类"):
        texts = df.loc[df["sentiment_label"]==lab, "content"].tolist()
        topk = top_keywords_by_group(texts, stopwords, topk=50)
        res[lab] = topk
        p = os.path.join(out_dir, f"top_keywords_{lab}.csv")
        pd.DataFrame(topk, columns=["词语","频次"]).to_csv(p, index=False, encoding="utf-8-sig")
    return res


def main():
    import argparse
    parser = argparse.ArgumentParser(description="用户评论数据分析与情感建模")
    parser.add_argument("--skip-train", action="store_true", help="跳过模型训练与评估")
    args = parser.parse_args()
    skip_train = args.skip_train or (os.environ.get("SKIP_TRAIN") == "1")

    csv_path = os.path.join(os.getcwd(), "用户评论数据（某手机品牌）.csv")
    out_dir = ensure_dirs()

    # 全局中文字体配置（避免中文乱码）
    configure_chinese_font()

    pipeline_pbar = tqdm(total=6, desc="总体流程", unit="步骤")

    print("读取并清洗数据...")
    df = read_and_clean_csv(csv_path)
    print(f"数据量：{len(df)}，字段：{list(df.columns)}")
    pipeline_pbar.update(1)

    stopwords = build_stopwords()

    print("计算情感分数与标签...")
    scores = []
    for text in tqdm(df["content"].tolist(), desc="计算情感分数", unit="条"):
        scores.append(sentiment_score(text))
    df["sentiment_score"] = scores
    df["sentiment_label"] = [
        label_from_score(s) for s in tqdm(df["sentiment_score"].tolist(), desc="映射情感标签", unit="条")
    ]
    pipeline_pbar.update(1)

    print("绘制可视化...")
    vis_pbar = tqdm(total=4, desc="生成可视化", unit="图")
    p_cat = plot_category_distribution(df, out_dir); vis_pbar.update(1)
    p_sent = plot_sentiment_distribution(df, out_dir); vis_pbar.update(1)
    p_cat_sent = plot_sentiment_by_category(df, out_dir); vis_pbar.update(1)
    p_daily = plot_daily_sentiment(df, out_dir); vis_pbar.update(1)
    vis_pbar.close()
    print("可视化输出：", [p_cat, p_sent, p_cat_sent, p_daily])
    pipeline_pbar.update(1)

    print("词云与Top关键词...")
    cloud_pbar = tqdm(total=3, desc="词云与Top关键词", unit="项")
    pos_words = top_keywords_by_group(df.loc[df["sentiment_label"]=="正向","content"].tolist(), stopwords, topk=200)
    neg_words = top_keywords_by_group(df.loc[df["sentiment_label"]=="负向","content"].tolist(), stopwords, topk=200)
    make_wordcloud(pos_words, "正向评论词云", os.path.join(out_dir, "wordcloud_positive.png"))
    make_wordcloud(neg_words, "负向评论词云", os.path.join(out_dir, "wordcloud_negative.png"))
    cloud_pbar.update(2)
    export_top_keywords(df, stopwords, out_dir)
    cloud_pbar.update(1)
    cloud_pbar.close()
    pipeline_pbar.update(1)

    print("训练弱监督情感分类模型...")
    if not skip_train:
        model_artifacts = train_sentiment_model(df, stopwords, out_dir)
        print("模型评估报告：", model_artifacts["report_path"])
        print("混淆矩阵图：", model_artifacts["cm_path"])
    else:
        print("已跳过训练与评估（使用 --skip-train 或环境变量 SKIP_TRAIN=1）。")
    pipeline_pbar.update(1)

    summary = {
        "counts_by_category": df["category"].value_counts().to_dict(),
        "counts_by_sentiment": df["sentiment_label"].value_counts().to_dict(),
        "outputs": {
            "category_distribution": os.path.join("outputs","category_distribution.png"),
            "sentiment_distribution": os.path.join("outputs","sentiment_distribution.png"),
            "sentiment_by_category": os.path.join("outputs","sentiment_by_category.png"),
            "daily_sentiment": os.path.join("outputs","daily_sentiment.png") if p_daily else None,
            "wordcloud_positive": os.path.join("outputs","wordcloud_positive.png"),
            "wordcloud_negative": os.path.join("outputs","wordcloud_negative.png"),
            "model_confusion_matrix": os.path.join("outputs","model_confusion_matrix.png"),
            "model_classification_report": os.path.join("outputs","model_classification_report.txt"),
            "top_keywords_neg": os.path.join("outputs","top_keywords_负向.csv"),
            "top_keywords_neu": os.path.join("outputs","top_keywords_中性.csv"),
            "top_keywords_pos": os.path.join("outputs","top_keywords_正向.csv"),
        }
    }
    with open(os.path.join(out_dir, "analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("完成。请查看 outputs/ 目录中的图表与表格。")

    pipeline_pbar.close()


if __name__ == "__main__":
    main()