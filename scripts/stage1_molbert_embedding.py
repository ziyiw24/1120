"""
使用 Mol-BERT (ChemBERTa) 生成分子 embedding
- 只使用 HuggingFace 模型: seyonec/ChemBERTa-zinc-base-v1
- 不再回退到 Morgan 指纹
"""

import os
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm
import torch

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.base import clone

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

# ============================================================================
# 配置参数区域 - 可以在这里修改实验设置
# ============================================================================
# 静音 tokenizers 并行警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 实验配置
USE_PCA = True  # 改动1: 关掉 PCA，看原始 768 维的表现
POOLING_STRATEGY = "mean"  # 改动2: "cls" 或 "mean" 池化策略
PCA_VARIANCE = 0.95  # 如果 USE_PCA=True，保留的方差比例

# ============================================================================

# 画图中文支持
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

print("=" * 80)
print("使用 Mol-BERT (ChemBERTa) 生成分子 Embedding")
print("=" * 80)
print(f"\n实验配置:")
print(f"  - PCA: {'开启' if USE_PCA else '关闭'}")
print(f"  - 池化策略: {POOLING_STRATEGY.upper()}")
if USE_PCA:
    print(f"  - PCA 保留方差: {PCA_VARIANCE * 100:.1f}%")
print("=" * 80)

# ============================================================================
# 1. 加载数据
# ============================================================================
print("\n【步骤1】加载数据...")

# 获取脚本所在目录，然后构建数据文件的绝对路径
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
excel_file = os.path.join(project_root, "data", "植物源酚醛类LNP.xlsx")

if not os.path.exists(excel_file):
    raise FileNotFoundError(f"数据文件不存在: {excel_file}")

df = pd.read_excel(excel_file)
df = df.dropna(subset=["SMILES", "Label_1"])

print(f"数据量: {len(df)} 条")
print(f"Label_1 分布: {df['Label_1'].value_counts().to_dict()}")

smiles_list = df["SMILES"].tolist()
y = df["Label_1"].values

# ============================================================================
# 2. 只用 ChemBERTa 提取 embedding
# ============================================================================

CHEMBERTA_MODEL = "seyonec/ChemBERTa-zinc-base-v1"


def compute_chemberta_embeddings(
    smiles_list,
    model_name: str = CHEMBERTA_MODEL,
    batch_size: int = 16,
    max_length: int = 128,
    pooling: str = "cls",
):
    """
    使用 HuggingFace 的 ChemBERTa 提取分子 embedding

    参数:
        smiles_list: SMILES 字符串列表
        model_name: HuggingFace 模型名
        batch_size: batch 大小
        max_length: 最大序列长度
        pooling: 池化方式，目前建议 'cls'

    返回:
        X: (N, D) 的 numpy 数组
    """
    import transformers
    from transformers import AutoTokenizer, AutoModel

    # 静音 transformers 的各种 warning（包括 pooler 那条）
    transformers.logging.set_verbosity_error()

    print(f"\n【步骤2】加载 HuggingFace 模型并提取 Embedding...")
    print(f"  使用模型: {model_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  使用设备: {device}")

    # 1) 加载 tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    # 2) 自检：用最简单的 SMILES 跑一遍
    print("  模型自检...")
    with torch.inference_mode():
        test_enc = tokenizer(
            "C", return_tensors="pt", padding=True, truncation=True, max_length=max_length
        )
        test_enc = {k: v.to(device) for k, v in test_enc.items()}
        _ = model(**test_enc)
    print("  ✓ 自检通过，开始批量提取 embedding")

    # 3) 批量提取 embedding
    embeddings = []
    emb_dim = None

    with torch.inference_mode():
        for i in tqdm(
            range(0, len(smiles_list), batch_size),
            desc="  提取 embedding",
        ):
            batch_smiles = smiles_list[i : i + batch_size]

            # 简单清洗：空/非字符串全部用 "C" 代替
            clean_smiles = [
                s.strip() if isinstance(s, str) and s.strip() else "C"
                for s in batch_smiles
            ]

            try:
                encoded = tokenizer(
                    clean_smiles,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                outputs = model(**encoded)

                if pooling == "cls":
                    batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                elif pooling == "mean":
                    attention_mask = encoded["attention_mask"]
                    hidden_states = outputs.last_hidden_state
                    mask_expanded = (
                        attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                    )
                    sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
                    sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                    batch_emb = (sum_embeddings / sum_mask).cpu().numpy()
                else:
                    # 默认退回 CLS
                    batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()

                if emb_dim is None:
                    emb_dim = batch_emb.shape[1]

            except Exception as e:
                print(f"  ⚠ batch {i // batch_size + 1} 失败，错误: {e}")
                # 兜底：这一批逐个试；再失败则用 0 向量占位
                batch_emb_list = []
                for s in clean_smiles:
                    try:
                        enc_single = tokenizer(
                            s,
                            padding=True,
                            truncation=True,
                            max_length=max_length,
                            return_tensors="pt",
                        )
                        enc_single = {k: v.to(device) for k, v in enc_single.items()}
                        out_single = model(**enc_single)
                        if pooling == "cls":
                            emb = out_single.last_hidden_state[:, 0, :].cpu().numpy()[0]
                        elif pooling == "mean":
                            attention_mask = enc_single["attention_mask"]
                            hidden_states = out_single.last_hidden_state
                            mask_expanded = (
                                attention_mask.unsqueeze(-1)
                                .expand(hidden_states.size())
                                .float()
                            )
                            sum_embeddings = torch.sum(
                                hidden_states * mask_expanded, dim=1
                            )
                            sum_mask = torch.clamp(
                                mask_expanded.sum(1), min=1e-9
                            )
                            emb = (sum_embeddings / sum_mask).cpu().numpy()[0]
                        else:
                            emb = out_single.last_hidden_state[:, 0, :].cpu().numpy()[0]

                        batch_emb_list.append(emb)
                        if emb_dim is None:
                            emb_dim = emb.shape[0]
                    except Exception as e2:
                        print(f"    单个 SMILES 失败: {s[:50]}... 错误: {e2}")
                        if emb_dim is None:
                            emb_dim = 768  # 一个合理的默认维度
                        batch_emb_list.append(np.zeros(emb_dim, dtype=np.float32))
                batch_emb = np.vstack(batch_emb_list)

            embeddings.append(batch_emb)

    X = np.vstack(embeddings)
    print(f"  ✓ Embedding 提取完成，形状: {X.shape}")
    return X


# 真正调用：只用 ChemBERTa 提 embedding
X_molbert = compute_chemberta_embeddings(
    smiles_list,
    model_name=CHEMBERTA_MODEL,
    batch_size=4,     # 为了稳一点，可以小一点
    max_length=128,   # SMILES 一般不需要太长
    pooling=POOLING_STRATEGY,  # 使用配置的池化策略
)

print(f"\n✓ Embedding 生成完成")
print(f"  - 模型: {CHEMBERTA_MODEL}")
print(f"  - 池化策略: {POOLING_STRATEGY.upper()}")
print(f"  - 形状: {X_molbert.shape}")
print(f"  - 特征统计:")
print(f"    最小值: {X_molbert.min():.4f}")
print(f"    最大值: {X_molbert.max():.4f}")
print(f"    均值: {X_molbert.mean():.4f}")
print(f"    标准差: {X_molbert.std():.4f}")

results_dir = os.path.join(project_root, "results", "molbert")
os.makedirs(results_dir, exist_ok=True)
# 保存 embedding，文件名包含配置信息
embedding_suffix = f"{POOLING_STRATEGY}_nopca" if not USE_PCA else f"{POOLING_STRATEGY}_pca{PCA_VARIANCE}"
embedding_file = os.path.join(results_dir, f"X_molbert_embeddings_{embedding_suffix}.npy")
np.save(embedding_file, X_molbert)
print(f"✓ Embedding 已保存: {embedding_file}")

# ============================================================================
# 3. 使用 Mol-BERT Embedding 训练模型
# ============================================================================

print("\n【步骤3】使用 Mol-BERT Embedding 训练模型...")

rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
results = {}

# 分类模型（LightGBM + RF + LogReg）改动3: 添加逻辑回归
base_models = {
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=50,
        min_child_samples=3,
        random_state=42,
        verbose=-1,
        n_jobs=1,  # 小数据单线程就够了，也更稳定
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=3,
        random_state=42,
        n_jobs=1,
    ),
    "LogReg": LogisticRegression(
        C=1.0,
        max_iter=500,
        solver="liblinear",  # 小样本 + 二分类比较稳
        random_state=42,
    ),
}

# 是否用 PCA 降维（使用配置参数）
if USE_PCA:
    print(f"\n  应用 PCA 降维（保留 {PCA_VARIANCE * 100:.1f}% 方差）...")
    pca = PCA(n_components=PCA_VARIANCE, random_state=42)
    X_train_data = pca.fit_transform(X_molbert)
    print(f"  ✓ PCA 完成: {X_molbert.shape} -> {X_train_data.shape}")
    print(f"    实际保留方差: {pca.explained_variance_ratio_.sum():.4f}")
else:
    X_train_data = X_molbert
    print(f"\n  不使用 PCA，直接使用原始 {X_molbert.shape[1]} 维 embedding")

for clf_name, base_model in base_models.items():
    print(f"\n--- 测试 {clf_name} ---")

    fold_aucs = []
    fold_accs = []
    all_preds = []
    all_labels = []

    for fold, (train_idx, val_idx) in enumerate(rskf.split(X_train_data, y), 1):
        X_train, X_val = X_train_data[train_idx], X_train_data[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # LightGBM 和 LogReg 用标准化，RF 不用
        if clf_name == "RandomForest":
            X_train_scaled, X_val_scaled = X_train, X_val
        else:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)

        clf = clone(base_model)
        clf.fit(X_train_scaled, y_train)

        y_pred_proba = clf.predict_proba(X_val_scaled)[:, 1]
        y_pred = clf.predict(X_val_scaled)

        auc = roc_auc_score(y_val, y_pred_proba)
        acc = accuracy_score(y_val, y_pred)

        fold_aucs.append(auc)
        fold_accs.append(acc)
        all_preds.extend(y_pred_proba)
        all_labels.extend(y_val)

        if fold % 5 == 0:
            print(f"  Fold {fold}/25: AUC={auc:.4f}, Acc={acc:.4f}")

    mean_auc = float(np.mean(fold_aucs))
    std_auc = float(np.std(fold_aucs))
    mean_acc = float(np.mean(fold_accs))
    std_acc = float(np.std(fold_accs))

    results[clf_name] = {
        "mean_auc": mean_auc,
        "std_auc": std_auc,
        "mean_acc": mean_acc,
        "std_acc": std_acc,
        "all_preds": np.array(all_preds),
        "all_labels": np.array(all_labels),
        "fold_aucs": fold_aucs,
    }

    print(f"  平均 (25 折): AUC={mean_auc:.4f}±{std_auc:.4f}, Acc={mean_acc:.4f}±{std_acc:.4f}")

# 找到最佳模型
best_clf_name = max(results.keys(), key=lambda k: results[k]["mean_auc"])
best_result = results[best_clf_name]

print("\n" + "=" * 80)
print("Mol-BERT Embedding 模型结果")
print("=" * 80)
print(f"最佳模型: {best_clf_name}")
print(f"  AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")
print(f"  评估方法: RepeatedStratifiedKFold (5×5 = 25 折)")

# ============================================================================
# 4. 可视化结果
# ============================================================================

print("\n【步骤4】生成可视化结果...")

plt.figure(figsize=(18, 12))

# 1. ROC 曲线对比
plt.subplot(2, 3, 1)
for clf_name, result in results.items():
    fpr, tpr, _ = roc_curve(result["all_labels"], result["all_preds"])
    auc_val = result["mean_auc"]
    plt.plot(fpr, tpr, lw=2, label=f"{clf_name} (AUC={auc_val:.4f})")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC 曲线（Mol-BERT Embedding）", fontsize=14, fontweight="bold")
plt.legend()
plt.grid(alpha=0.3)

# 2. 混淆矩阵（最佳模型）
plt.subplot(2, 3, 2)
y_pred_binary = (best_result["all_preds"] >= 0.5).astype(int)
cm = confusion_matrix(best_result["all_labels"], y_pred_binary)
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Label 0", "Label 1"],
    yticklabels=["Label 0", "Label 1"],
)
plt.title(f"混淆矩阵（{best_clf_name}）", fontsize=14, fontweight="bold")
plt.ylabel("真实标签", fontsize=12)
plt.xlabel("预测标签", fontsize=12)

# 3. 模型 AUC 对比
plt.subplot(2, 3, 3)
clf_names = list(results.keys())
aucs = [results[m]["mean_auc"] for m in clf_names]
auc_stds = [results[m]["std_auc"] for m in clf_names]
colors = ["steelblue", "green", "orange"][: len(clf_names)]
plt.bar(range(len(clf_names)), aucs, yerr=auc_stds, alpha=0.7, color=colors)
plt.xticks(range(len(clf_names)), clf_names)
plt.ylabel("ROC-AUC", fontsize=12)
plt.title("模型性能对比", fontsize=14, fontweight="bold")
plt.axhline(y=0.7, color="g", linestyle="--", alpha=0.5, label="可学阈值")
plt.axhline(y=0.5, color="r", linestyle="--", alpha=0.5, label="随机")
plt.legend()
plt.grid(axis="y", alpha=0.3)

# 4. Embedding PCA 可视化（2D）
plt.subplot(2, 3, 4)
pca_2d = PCA(n_components=2, random_state=42)
X_pca_2d = pca_2d.fit_transform(X_train_data)
colors_map = ["red" if label == 1 else "blue" for label in y]
plt.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=colors_map, alpha=0.6, s=50)
plt.xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]:.2%})", fontsize=12)
plt.ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]:.2%})", fontsize=12)
plt.title("Embedding PCA 可视化", fontsize=14, fontweight="bold")
plt.legend(["Label 1", "Label 0"], loc="best")
plt.grid(alpha=0.3)

# 5. 特征重要性（用全量数据重新训练一次最佳模型）
plt.subplot(2, 3, 5)
if best_clf_name in ["LightGBM", "RandomForest"]:
    if best_clf_name == "LightGBM":
        final_clf = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=7,
            num_leaves=50,
            min_child_samples=3,
            random_state=42,
            verbose=-1,
            n_jobs=1,
        )
        scaler_final = StandardScaler()
        X_scaled_full = scaler_final.fit_transform(X_train_data)
        final_clf.fit(X_scaled_full, y)
        importances = final_clf.feature_importances_
    else:
        final_clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=3,
            random_state=42,
            n_jobs=1,
        )
        final_clf.fit(X_train_data, y)
        importances = final_clf.feature_importances_

    top_20_idx = np.argsort(importances)[-20:][::-1]
    plt.barh(range(len(top_20_idx)), importances[top_20_idx])
    plt.yticks(
        range(len(top_20_idx)),
        [f"Dim {i}" for i in top_20_idx],
        fontsize=8,
    )
    plt.xlabel("Feature Importance", fontsize=12)
    plt.title(f"Top 20 特征重要性（{best_clf_name}）", fontsize=14, fontweight="bold")
    plt.gca().invert_yaxis()
    plt.grid(axis="x", alpha=0.3)
elif best_clf_name == "LogReg":
    # LogReg 用系数绝对值作为重要性
    final_clf = LogisticRegression(
        C=1.0,
        max_iter=500,
        solver="liblinear",
        random_state=42,
    )
    scaler_final = StandardScaler()
    X_scaled_full = scaler_final.fit_transform(X_train_data)
    final_clf.fit(X_scaled_full, y)
    importances = np.abs(final_clf.coef_[0])
    top_20_idx = np.argsort(importances)[-20:][::-1]
    plt.barh(range(len(top_20_idx)), importances[top_20_idx])
    plt.yticks(
        range(len(top_20_idx)),
        [f"Dim {i}" for i in top_20_idx],
        fontsize=8,
    )
    plt.xlabel("Coefficient |abs|", fontsize=12)
    plt.title(f"Top 20 特征重要性（{best_clf_name}）", fontsize=14, fontweight="bold")
    plt.gca().invert_yaxis()
    plt.grid(axis="x", alpha=0.3)

# 6. 与之前方法对比（你之前实验的三条 baseline + 当前 Mol-BERT）
plt.subplot(2, 3, 6)
comparison_methods = [
    "原始Morgan\nFP",
    "RandomForest\n(原始特征)",
    "D-MPNN\nEmbedding",
    "Mol-BERT\nEmbedding",
]
comparison_aucs = [0.5000, 0.6245, 0.6813, best_result["mean_auc"]]
colors_comp = ["red", "orange", "green", "purple"]
bars = plt.bar(
    range(len(comparison_methods)),
    comparison_aucs,
    color=colors_comp,
    alpha=0.7,
)
plt.xticks(
    range(len(comparison_methods)),
    comparison_methods,
    rotation=45,
    ha="right",
)
plt.ylabel("ROC-AUC", fontsize=12)
plt.title("方法对比", fontsize=14, fontweight="bold")
plt.axhline(y=0.7, color="g", linestyle="--", alpha=0.5, label="可学阈值")
plt.axhline(y=0.5, color="r", linestyle="--", alpha=0.5, label="随机")
plt.legend()
plt.grid(axis="y", alpha=0.3)

for bar, auc_val in zip(bars, comparison_aucs):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.01,
        f"{auc_val:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

plt.tight_layout()
results_fig = os.path.join(results_dir, f"molbert_embedding_results_{embedding_suffix}.png")
plt.savefig(
    results_fig,
    dpi=300,
    bbox_inches="tight",
)
print(f"✓ 结果图已保存: {results_fig}")
plt.close()

# 保存结果摘要
summary = {
    "model_name": CHEMBERTA_MODEL,
    "pooling_strategy": POOLING_STRATEGY,
    "use_pca": USE_PCA,
    "pca_variance": PCA_VARIANCE if USE_PCA else None,
    "embedding_shape": [int(v) for v in X_molbert.shape],
    "feature_shape_after_pca": [int(v) for v in X_train_data.shape] if USE_PCA else [int(v) for v in X_molbert.shape],
    "best_model": best_clf_name,
    "auc_mean": best_result["mean_auc"],
    "auc_std": best_result["std_auc"],
    "acc_mean": best_result["mean_acc"],
    "acc_std": best_result["std_acc"],
    "cv_method": "RepeatedStratifiedKFold (5×5)",
    "n_folds": 25,
    "all_models": {name: {
        "auc_mean": float(results[name]["mean_auc"]),
        "auc_std": float(results[name]["std_auc"]),
        "acc_mean": float(results[name]["mean_acc"]),
        "acc_std": float(results[name]["std_acc"]),
    } for name in results.keys()},
}

summary_file = os.path.join(results_dir, f"molbert_results_summary_{embedding_suffix}.json")
with open(
    summary_file,
    "w",
    encoding="utf-8",
) as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"✓ 结果摘要已保存: {summary_file}")

# ============================== 总结打印 ==============================
print("\n" + "=" * 80)
print("总结")
print("=" * 80)
print(f"\nMol-BERT Embedding 方法:")
print(f"  - 使用的模型: {CHEMBERTA_MODEL}")
print(f"  - 池化策略: {POOLING_STRATEGY.upper()}")
print(f"  - PCA: {'开启' if USE_PCA else '关闭'}")
print(f"  - Embedding 维度: {X_molbert.shape[1]}")
print(f"  - 训练特征维度: {X_train_data.shape[1]}")
print(f"  - 最佳模型: {best_clf_name}")
print(f"  - AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  - Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")
print(f"  - 评估方法: RepeatedStratifiedKFold (5×5 = 25 折)")

print(f"\n所有模型结果:")
for name in sorted(results.keys()):
    r = results[name]
    print(f"  - {name}: AUC={r['mean_auc']:.4f}±{r['std_auc']:.4f}, Acc={r['mean_acc']:.4f}±{r['std_acc']:.4f}")

print(f"\n与之前方法对比:")
print(f"  - 原始 Morgan FP: AUC = 0.5000")
print(f"  - RandomForest (原始特征): AUC = 0.6245")
print(f"  - D-MPNN Embedding: AUC = 0.6813")
print(f"  - Mol-BERT Embedding: AUC = {best_result['mean_auc']:.4f}")

improvement_vs_morgan = best_result["mean_auc"] - 0.5000
improvement_vs_rf = best_result["mean_auc"] - 0.6245
improvement_vs_dmpnn = best_result["mean_auc"] - 0.6813

print(f"\n提升:")
print(
    f"  - 相对 Morgan FP: {improvement_vs_morgan:+.4f} "
    f"({improvement_vs_morgan / 0.5 * 100:+.2f}%)"
)
print(
    f"  - 相对 RandomForest: {improvement_vs_rf:+.4f} "
    f"({improvement_vs_rf / 0.6245 * 100:+.2f}%)"
)
print(
    f"  - 相对 D-MPNN: {improvement_vs_dmpnn:+.4f} "
    f"({improvement_vs_dmpnn / 0.6813 * 100:+.2f}%)"
)

if best_result["mean_auc"] > 0.7:
    print("\n✓ 达到可学阈值！可以进入下一阶段。")
elif best_result["mean_auc"] > 0.6813:
    print("\n✓ 相比 D-MPNN 有提升！")
elif best_result["mean_auc"] > 0.6245:
    print("\n✓ 相比 RandomForest 有提升！")
elif best_result["mean_auc"] > 0.5:
    print("\n✓ 相比原始 Morgan FP 有提升！")
else:
    print("\n⚠ 性能未提升，可能需要更多数据或调整特征工程。")

print("\n" + "=" * 80)