"""
植物源酚醛类LNP - 阶段1 Baseline模型
目标：验证"分子结构 → TE高/低（二分类）"任务的可学性
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import AllChem
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
import lightgbm as lgb
import shap
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("阶段1：Baseline模型 - 验证任务可学性")
print("=" * 60)

# ============================================================================
# Task 1: 数据读取与检查
# ============================================================================
print("\n【Task 1】数据读取与检查...")

# 读取Excel文件
excel_file = "../data/植物源酚醛类LNP.xlsx"
df = pd.read_excel(excel_file)

print(f"\n数据形状: {df.shape}")
print(f"\n列名: {df.columns.tolist()}")
print(f"\n前5行数据:")
print(df.head())

# 检查必要字段
required_fields = ['SMILES', 'body', 'Label_1']
missing_fields = [field for field in required_fields if field not in df.columns]
if missing_fields:
    raise ValueError(f"缺少必要字段: {missing_fields}")

# 数据清洗
df = df.dropna(subset=['SMILES', 'Label_1'])
print(f"\n清洗后数据量: {len(df)} 条")

# 统计Label_1分布
label_counts = df['Label_1'].value_counts()
print(f"\nLabel_1分布:")
print(label_counts)
print(f"\nLabel_1分布比例:")
print(df['Label_1'].value_counts(normalize=True))

# 可视化Label_1分布
plt.figure(figsize=(10, 6))
plt.subplot(1, 2, 1)
label_counts.plot(kind='bar', color=['#3498db', '#e74c3c'])
plt.title('Label_1 分布（数量）', fontsize=14, fontweight='bold')
plt.xlabel('Label_1', fontsize=12)
plt.ylabel('数量', fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)

plt.subplot(1, 2, 2)
df['Label_1'].value_counts(normalize=True).plot(kind='bar', color=['#3498db', '#e74c3c'])
plt.title('Label_1 分布（比例）', fontsize=14, fontweight='bold')
plt.xlabel('Label_1', fontsize=12)
plt.ylabel('比例', fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('../results/baseline/task1_label_distribution.png', dpi=300, bbox_inches='tight')
print("\n✓ 数据分布图已保存: ../results/baseline/task1_label_distribution.png")
plt.close()

# ============================================================================
# Task 2: 分子指纹生成
# ============================================================================
print("\n【Task 2】分子指纹生成...")

def generate_morgan_fingerprint(smiles, radius=2, n_bits=2048):
    """生成Morgan指纹"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(n_bits)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        return np.array(fp)
    except:
        return np.zeros(n_bits)

def generate_rdkit_descriptors(smiles):
    """生成RDKit描述符"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(200)  # 占位符
        
        descriptors = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.NumAromaticRings(mol),
            Descriptors.FractionCsp3(mol),
            Descriptors.NumSaturatedRings(mol),
            Descriptors.NumAliphaticRings(mol),
        ]
        
        # 添加更多描述符
        more_desc = [
            Descriptors.BertzCT(mol),
            Descriptors.Chi0(mol),
            Descriptors.Chi1(mol),
            Descriptors.Chi0n(mol),
            Descriptors.Chi1n(mol),
            Descriptors.Chi2n(mol),
            Descriptors.Chi3n(mol),
            Descriptors.Chi4n(mol),
            Descriptors.HallKierAlpha(mol),
            Descriptors.Kappa1(mol),
            Descriptors.Kappa2(mol),
            Descriptors.Kappa3(mol),
            Descriptors.SMR_VSA1(mol),
            Descriptors.SMR_VSA2(mol),
            Descriptors.SMR_VSA3(mol),
            Descriptors.SlogP_VSA1(mol),
            Descriptors.SlogP_VSA2(mol),
            Descriptors.SlogP_VSA3(mol),
        ]
        
        descriptors.extend(more_desc)
        
        # 如果不足200个，用0填充
        while len(descriptors) < 200:
            descriptors.append(0.0)
        
        return np.array(descriptors[:200])
    except:
        return np.zeros(200)

# 生成指纹
print("正在生成Morgan指纹...")
morgan_fps = []
rdkit_desc = []

for idx, smiles in enumerate(df['SMILES']):
    if (idx + 1) % 10 == 0:
        print(f"  处理进度: {idx + 1}/{len(df)}")
    
    morgan_fp = generate_morgan_fingerprint(smiles, radius=2, n_bits=2048)
    morgan_fps.append(morgan_fp)
    
    rdkit_d = generate_rdkit_descriptors(smiles)
    rdkit_desc.append(rdkit_d)

morgan_fps = np.array(morgan_fps)
rdkit_desc = np.array(rdkit_desc)

# 合并特征
X = np.hstack([morgan_fps, rdkit_desc])
y = df['Label_1'].values

print(f"\n特征矩阵形状: {X.shape}")
print(f"标签形状: {y.shape}")
print(f"特征矩阵统计:")
print(f"  - 最小值: {X.min()}")
print(f"  - 最大值: {X.max()}")
print(f"  - 均值: {X.mean():.4f}")
print(f"  - 标准差: {X.std():.4f}")

# 保存特征矩阵
np.save('../results/baseline/X_features.npy', X)
np.save('../results/baseline/y_labels.npy', y)
print("\n✓ 特征矩阵已保存: ../results/baseline/X_features.npy, ../results/baseline/y_labels.npy")

# ============================================================================
# Task 3: 训练二分类模型（LightGBM + 5-Fold CV）
# ============================================================================
print("\n【Task 3】训练二分类模型（LightGBM + 5-Fold CV）...")

# 准备数据
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 存储每折的结果
fold_accuracies = []
fold_aucs = []
fold_predictions = []
fold_true_labels = []
fold_models = []

print("\n开始5折交叉验证...")
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    print(f"\n--- Fold {fold}/5 ---")
    
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    
    # 训练LightGBM
    model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )
    
    model.fit(X_train, y_train)
    
    # 预测
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    # 评估
    acc = accuracy_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_pred_proba)
    
    fold_accuracies.append(acc)
    fold_aucs.append(auc)
    fold_predictions.extend(y_pred_proba)
    fold_true_labels.extend(y_val)
    fold_models.append(model)
    
    print(f"  Accuracy: {acc:.4f}")
    print(f"  ROC-AUC: {auc:.4f}")

# 整体结果
mean_acc = np.mean(fold_accuracies)
std_acc = np.std(fold_accuracies)
mean_auc = np.mean(fold_aucs)
std_auc = np.std(fold_aucs)

print("\n" + "=" * 60)
print("5折交叉验证结果汇总:")
print("=" * 60)
print(f"平均 Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
print(f"平均 ROC-AUC: {mean_auc:.4f} ± {std_auc:.4f}")
print("\n各折详细结果:")
for i, (acc, auc) in enumerate(zip(fold_accuracies, fold_aucs), 1):
    print(f"  Fold {i}: Accuracy={acc:.4f}, AUC={auc:.4f}")

# 判断可学性
if mean_auc > 0.85:
    conclusion = "模型可学性：优秀（AUC > 0.85），可进入下一阶段"
elif mean_auc > 0.8:
    conclusion = "模型可学性：良好（AUC > 0.8），可进入下一阶段"
elif mean_auc > 0.7:
    conclusion = "模型可学性：可学（AUC > 0.7），可进入下一阶段"
else:
    conclusion = "模型可学性：较差（AUC < 0.7），需要进一步分析数据"

print(f"\n{conclusion}")

# 绘制ROC曲线
plt.figure(figsize=(10, 8))

# 整体ROC曲线
fpr, tpr, _ = roc_curve(fold_true_labels, fold_predictions)
overall_auc = roc_auc_score(fold_true_labels, fold_predictions)

plt.subplot(2, 2, 1)
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {overall_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC曲线（整体）', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)

# 混淆矩阵（使用0.5作为阈值）
y_pred_binary = (np.array(fold_predictions) >= 0.5).astype(int)
cm = confusion_matrix(fold_true_labels, y_pred_binary)

plt.subplot(2, 2, 2)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Label 0', 'Label 1'],
            yticklabels=['Label 0', 'Label 1'])
plt.title('混淆矩阵', fontsize=14, fontweight='bold')
plt.ylabel('真实标签', fontsize=12)
plt.xlabel('预测标签', fontsize=12)

# AUC分布
plt.subplot(2, 2, 3)
plt.bar(range(1, 6), fold_aucs, color='steelblue', alpha=0.7)
plt.axhline(y=mean_auc, color='r', linestyle='--', 
            label=f'平均AUC: {mean_auc:.4f}')
plt.xlabel('Fold', fontsize=12)
plt.ylabel('ROC-AUC', fontsize=12)
plt.title('各折AUC分布', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.ylim([0, 1])

# Accuracy分布
plt.subplot(2, 2, 4)
plt.bar(range(1, 6), fold_accuracies, color='green', alpha=0.7)
plt.axhline(y=mean_acc, color='r', linestyle='--', 
            label=f'平均Accuracy: {mean_acc:.4f}')
plt.xlabel('Fold', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('各折Accuracy分布', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.ylim([0, 1])

plt.tight_layout()
plt.savefig('../results/baseline/task3_model_results.png', dpi=300, bbox_inches='tight')
print("\n✓ 模型结果图已保存: ../results/baseline/task3_model_results.png")
plt.close()

# 保存最佳模型（使用所有数据训练）
print("\n训练最终模型（使用全部数据）...")
final_model = lgb.LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    num_leaves=31,
    random_state=42,
    verbose=-1
)
final_model.fit(X, y)
print("✓ 最终模型已训练完成")

# ============================================================================
# Task 4: 模型可解释性（SHAP）
# ============================================================================
print("\n【Task 4】模型可解释性分析（SHAP）...")

# 使用最终模型进行SHAP分析
# 为了加快速度，使用TreeExplainer（LightGBM是树模型）
print("计算SHAP值（这可能需要一些时间）...")

# 使用部分样本进行SHAP分析（加快速度）
sample_size = min(48, len(X))
sample_idx = np.random.choice(len(X), sample_size, replace=False)
X_sample = X[sample_idx]

explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_sample)

# 如果是二分类，取正类的SHAP值
if isinstance(shap_values, list):
    shap_values = shap_values[1]

# SHAP特征重要性（条形图）
plt.figure(figsize=(14, 10))

# 计算平均绝对SHAP值
mean_abs_shap = np.abs(shap_values).mean(0)
top_indices = np.argsort(mean_abs_shap)[-20:][::-1]

plt.subplot(2, 1, 1)
top_shap_values = mean_abs_shap[top_indices]
feature_names = [f'Feature_{i}' for i in top_indices]
colors = plt.cm.viridis(np.linspace(0, 1, len(top_indices)))
plt.barh(range(len(top_indices)), top_shap_values, color=colors)
plt.yticks(range(len(top_indices)), feature_names)
plt.xlabel('平均|SHAP值|', fontsize=12)
plt.title('Top 20 重要特征（SHAP值）', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.3)

# SHAP值分布图（前20个特征）
plt.subplot(2, 1, 2)
# 绘制每个特征的SHAP值分布
top_shap_subset = shap_values[:, top_indices]
for i, idx in enumerate(top_indices):
    y_pos = len(top_indices) - 1 - i
    shap_vals = top_shap_subset[:, i]
    plt.scatter(shap_vals, [y_pos] * len(shap_vals), 
                alpha=0.5, s=20, c=shap_vals, cmap='RdBu_r', vmin=-abs(shap_vals).max(), vmax=abs(shap_vals).max())
plt.yticks(range(len(top_indices)), feature_names)
plt.xlabel('SHAP值', fontsize=12)
plt.title('Top 20 特征的SHAP值分布', fontsize=14, fontweight='bold')
plt.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('../results/baseline/task4_shap_analysis.png', dpi=300, bbox_inches='tight')
print("✓ SHAP分析图已保存: ../results/baseline/task4_shap_analysis.png")
plt.close()

# 额外生成一个SHAP summary plot（如果SHAP版本支持）
try:
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, show=False, max_display=20, plot_size=(12, 8))
    plt.savefig('../results/baseline/task4_shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ SHAP summary plot已保存: ../results/baseline/task4_shap_summary.png")
except Exception as e:
    print(f"  注意: SHAP summary plot生成失败（不影响主要结果）: {e}")

# 保存SHAP值
np.save('../results/baseline/shap_values.npy', shap_values)
print("✓ SHAP值已保存: ../results/baseline/shap_values.npy")

# ============================================================================
# 总结报告
# ============================================================================
print("\n" + "=" * 60)
print("阶段1任务完成总结")
print("=" * 60)
print(f"\n1. 数据概况:")
print(f"   - 样本数量: {len(df)}")
print(f"   - 特征维度: {X.shape[1]} (Morgan FP: 2048 + RDKit Descriptors: 200)")
print(f"   - Label_1分布: {dict(label_counts)}")

print(f"\n2. 模型性能:")
print(f"   - 平均 Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
print(f"   - 平均 ROC-AUC: {mean_auc:.4f} ± {std_auc:.4f}")

print(f"\n3. 结论:")
print(f"   {conclusion}")

print(f"\n4. 输出文件:")
print(f"   - ../results/baseline/task1_label_distribution.png: 数据分布图")
print(f"   - ../results/baseline/X_features.npy: 特征矩阵")
print(f"   - ../results/baseline/y_labels.npy: 标签")
print(f"   - ../results/baseline/task3_model_results.png: 模型结果（ROC曲线、混淆矩阵等）")
print(f"   - ../results/baseline/task4_shap_analysis.png: SHAP特征重要性分析")
print(f"   - ../results/baseline/shap_values.npy: SHAP值")

print("\n" + "=" * 60)
print("阶段1完成！")
print("=" * 60)

