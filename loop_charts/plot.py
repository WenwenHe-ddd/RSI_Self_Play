import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

root = Path(__file__).resolve().parents[1]
out = root / "loop_charts"
font_manager.fontManager.addfont("/tmp/rzero-noto-cjk.otf")
plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False})
rules = [
    ("组合与概率", r"probability|permutation|lattice path|combinator|ways (?:can|to|of)|随机|概率|排列|组合"),
    ("数论", r"\bprime\b|\bdivisors?\b|divisi(?:ble|bility)|congruen|\\p?mod\b|\bmodulo\b|\bgcd\b|\blcm\b|prime factor|整除|质数|素数|余数|因数"),
    ("几何", r"triangl|polygon|rectangle|\bcircles?\b|\bradius\b|perimeter|\bcube\b|quadrilateral|hypotenuse|三角形|圆周|半径|正方形|四边形|面积"),
    ("代数、函数与数列", r"polynomial|\broots?\b|equation|inequalit|\bfunction\b|sequence|\bseries\b|\\lim\b|\\sum\b|\bexpand\b|方程|数列|函数|极限|不等式"),
    ("算术与应用题", r"\b(?:cost|price|dollars?|percent|minutes?|hours?|meters?|seconds?|tickets?|money|spent|sold|buys?)\b|sum of (?:the first|all)|\bcalculate\b|价格|分钟|小时|成本|购买|总和"),
]
labels = ["代数、函数与数列", "几何", "数论", "组合与概率", "算术与应用题", "其他 / 未识别", "明显占位文本"]

def classify(question):
    text = question.strip().casefold().strip("{}[]").strip()
    if text in {"the full problem", "the full problem statement", "problem statement",
                "the optimal format for problem space"} or text.startswith("<!--"):
        return "明显占位文本"
    return next((label for label, pattern in rules if re.search(pattern, text)), "其他 / 未识别")

with (out / "topic_counts.csv").open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["loop", "topic", "candidates", "retained"])
    for loop in range(1, 6):
        rows = json.loads((root / f"round{loop}/candidates.json").read_text())
        assert len(rows) == 100
        assert all(row["retained"] == (3 <= row["votes"] <= 7) for row in rows)
        before = Counter(classify(row["question"]) for row in rows)
        after = Counter(classify(row["question"]) for row in rows if row["retained"])
        votes = Counter(row["votes"] for row in rows)
        for label in labels:
            writer.writerow([loop, label, before[label], after[label]])
        fig, (topic, vote) = plt.subplots(1, 2, figsize=(12.4, 5.3), gridspec_kw={"width_ratios": [1.2, 1]})
        fig.subplots_adjust(left=.18, right=.96, bottom=.19, top=.76, wspace=.31)
        fig.text(.07, .92, f"第 {loop} 轮 · Solver 训练数据", fontsize=25, weight="bold")
        fig.text(.07, .84, f"100 道候选 · {sum(after.values())} 道入选 · {before['明显占位文本']} 条明显占位文本",
                 fontsize=13, color="#475569")
        y = list(range(len(labels)))
        for counts, offset, color, caption in ((before, -.17, "#94a3b8", "筛选前"),
                                               (after, .17, "#007f73", "进入训练")):
            bars = topic.barh([i+offset for i in y], [counts[x] for x in labels], .31, color=color, label=caption)
            topic.bar_label(bars, labels=[str(counts[x]) if counts[x] else "" for x in labels], padding=3, fontsize=10)
        topic.set(yticks=y, yticklabels=labels, xlim=(0, 52), xlabel="题数")
        topic.invert_yaxis()
        topic.set_title("题型分布", loc="left", fontsize=14, pad=12)
        topic.legend(loc="lower right", frameon=False, fontsize=10)
        bars = vote.bar(range(11), [votes[i] for i in range(11)],
                        color=["#007f73" if 3 <= i <= 7 else "#94a3b8" for i in range(11)])
        vote.bar_label(bars, labels=[str(votes[i]) if votes[i] else "" for i in range(11)], padding=3, fontsize=9)
        vote.set(xticks=range(11), ylim=(0, 52), xlabel="同一答案最高票数（共 10 次采样）", ylabel="题数")
        vote.set_title("投票分布 · 保留 3–7 票", loc="left", fontsize=14, pad=12)
        for ax, axis in ((topic, "x"), (vote, "y")):
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis=axis, color="#e2e8f0")
        fig.text(.07, .043, "题型按关键词粗分，每题归入一类。票数衡量答案一致度。", fontsize=10, color="#475569")
        fig.savefig(out / f"loop_{loop}.png", dpi=155, facecolor="white")
        plt.close(fig)
