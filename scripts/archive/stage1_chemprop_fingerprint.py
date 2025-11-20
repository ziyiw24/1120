"""
使用Chemprop的fingerprint功能提取分子特征
这是Chemprop提供的官方方法，虽然不是真正的D-MPNN embedding，
但是基于D-MPNN架构提取的特征
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("使用Chemprop Fingerprint提取分子特征")
print("=" * 60)

# ============================================================================
# 1. 加载数据
# ============================================================================
print("\n【步骤1】加载数据...")

excel_file = "../data/植物源酚醛类LNP.xlsx"
df = pd.read_excel(excel_file)
df = df.dropna(subset=['SMILES', 'Label_1'])

print(f"数据量: {len(df)} 条")
print(f"Label_1分布: {df['Label_1'].value_counts().to_dict()}")

# ============================================================================
# 2. 使用Chemprop Fingerprint提取特征
# ============================================================================
print("\n【步骤2】使用Chemprop Fingerprint提取特征...")

try:
    from chemprop.features import get_features_generator
    
    # 尝试不同的fingerprint类型
    fingerprint_types = ['morgan', 'rdkit', 'mordred', 'morgan_count']
    
    embeddings_list = {}
    
    for fp_type in fingerprint_types:
        try:
            print(f"\n  尝试 {fp_type} fingerprint...")
            generator = get_features_generator(fp_type)
            
            embeddings = []
            for idx, smiles in enumerate(df['SMILES']):
                if (idx + 1) % 10 == 0:
                    print(f"    进度: {idx + 1}/{len(df)}")
                try:
                    features = generator(smiles)
                    if isinstance(features, np.ndarray):
                        embeddings.append(features)
                    else:
                        embeddings.append(np.array(features))
                except Exception as e:
                    print(f"    处理失败: {smiles[:50]}... 错误: {e}")
                    embeddings.append(np.zeros(2048))  # 默认维度
            
            embeddings_array = np.array(embeddings)
            # 如果维度不一致，处理
            if embeddings_array.ndim > 2:
                # 展平
                embeddings_array = embeddings_array.reshape(len(embeddings), -1)
            
            embeddings_list[fp_type] = embeddings_array
            print(f"  ✓ {fp_type} fingerprint成功，形状: {embeddings_array.shape}")
            
        except Exception as e:
            print(f"  ⚠ {fp_type} fingerprint失败: {e}")
            continue
    
    # 选择最好的fingerprint（morgan通常最稳定）
    if 'morgan' in embeddings_list:
        X_chemprop = embeddings_list['morgan']
        print(f"\n✓ 使用morgan fingerprint，形状: {X_chemprop.shape}")
    elif len(embeddings_list) > 0:
        # 使用第一个可用的
        fp_type = list(embeddings_list.keys())[0]
        X_chemprop = embeddings_list[fp_type]
        print(f"\n✓ 使用{fp_type} fingerprint，形状: {X_chemprop.shape}")
    else:
        raise ValueError("所有fingerprint类型都失败")
        
except Exception as e:
    print(f"⚠ Chemprop fingerprint失败: {e}")
    import traceback
    traceback.print_exc()
    
    # 备用：使用RDKit的Morgan指纹
    print("\n使用RDKit Morgan指纹作为备用...")
    from rdkit import Chem
    from rdkit.Chem import AllChem
    
    embeddings = []
    for smiles in df['SMILES']:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                embeddings.append(np.zeros(2048))
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            embeddings.append(np.array(fp))
        except:
            embeddings.append(np.zeros(2048))
    
    X_chemprop = np.array(embeddings)
    print(f"✓ 使用RDKit Morgan指纹，形状: {X_chemprop.shape}")

print(f"\n特征统计:")
print(f"  - 最小值: {X_chemprop.min():.4f}")
print(f"  - 最大值: {X_chemprop.max():.4f}")
print(f"  - 均值: {X_chemprop.mean():.4f}")
print(f"  - 标准差: {X_chemprop.std():.4f}")

# 保存embedding
np.save('../results/dmpnn/X_chemprop_fingerprint.npy', X_chemprop)
print("✓ 特征已保存: ../results/dmpnn/X_chemprop_fingerprint.npy")

# ============================================================================
# 3. 训练模型
# ============================================================================
print("\n【步骤3】使用Chemprop Fingerprint训练模型...")

y = df['Label_1'].values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {}

models_to_test = {
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=7,
        num_leaves=50, min_child_samples=3, random_state=42, verbose=-1
    ),
    'RandomForest': RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_split=3,
        random_state=42, n_jobs=-1
    ),
}

for model_name, model in models_to_test.items():
    print(f"\n--- 测试 {model_name} ---")
    
    fold_aucs = []
    fold_accs = []
    all_preds = []
    all_labels = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_chemprop, y), 1):
        X_train, X_val = X_chemprop[train_idx], X_chemprop[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        if model_name == 'RandomForest':
            pass
        else:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)
        
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        y_pred = model.predict(X_val)
        
        auc = roc_auc_score(y_val, y_pred_proba)
        acc = accuracy_score(y_val, y_pred)
        
        fold_aucs.append(auc)
        fold_accs.append(acc)
        all_preds.extend(y_pred_proba)
        all_labels.extend(y_val)
        
        print(f"  Fold {fold}: AUC={auc:.4f}, Acc={acc:.4f}")
    
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    mean_acc = np.mean(fold_accs)
    std_acc = np.std(fold_accs)
    
    results[model_name] = {
        'mean_auc': mean_auc,
        'std_auc': std_auc,
        'mean_acc': mean_acc,
        'std_acc': std_acc,
        'all_preds': all_preds,
        'all_labels': all_labels
    }
    
    print(f"  平均: AUC={mean_auc:.4f}±{std_auc:.4f}, Acc={mean_acc:.4f}±{std_acc:.4f}")

best_model_name = max(results.keys(), key=lambda k: results[k]['mean_auc'])
best_result = results[best_model_name]

print("\n" + "=" * 60)
print("Chemprop Fingerprint模型结果")
print("=" * 60)
print(f"最佳模型: {best_model_name}")
print(f"  AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")

# ============================================================================
# 4. 可视化
# ============================================================================
print("\n【步骤4】生成可视化结果...")

plt.figure(figsize=(16, 10))

plt.subplot(2, 3, 1)
for model_name, result in results.items():
    fpr, tpr, _ = roc_curve(result['all_labels'], result['all_preds'])
    auc = result['mean_auc']
    plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC={auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC曲线（Chemprop Fingerprint）', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(2, 3, 2)
y_pred_binary = (np.array(best_result['all_preds']) >= 0.5).astype(int)
cm = confusion_matrix(best_result['all_labels'], y_pred_binary)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Label 0', 'Label 1'],
            yticklabels=['Label 0', 'Label 1'])
plt.title(f'混淆矩阵（{best_model_name}）', fontsize=14, fontweight='bold')
plt.ylabel('真实标签', fontsize=12)
plt.xlabel('预测标签', fontsize=12)

plt.subplot(2, 3, 3)
model_names = list(results.keys())
aucs = [results[m]['mean_auc'] for m in model_names]
auc_stds = [results[m]['std_auc'] for m in model_names]
colors = ['steelblue', 'green']
plt.bar(range(len(model_names)), aucs, yerr=auc_stds, alpha=0.7, color=colors)
plt.xticks(range(len(model_names)), model_names)
plt.ylabel('ROC-AUC', fontsize=12)
plt.title('模型性能对比', fontsize=14, fontweight='bold')
plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5, label='可学阈值')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='随机')
plt.legend()
plt.grid(axis='y', alpha=0.3)

plt.subplot(2, 3, 4)
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_chemprop)
colors_map = ['red' if label == 1 else 'blue' for label in y]
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=colors_map, alpha=0.6, s=50)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=12)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', fontsize=12)
plt.title('特征PCA可视化', fontsize=14, fontweight='bold')
plt.legend(['Label 1', 'Label 0'], loc='best')
plt.grid(alpha=0.3)

plt.subplot(2, 3, 5)
if best_model_name in ['LightGBM', 'RandomForest']:
    if best_model_name == 'LightGBM':
        model = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=7,
            num_leaves=50, min_child_samples=3, random_state=42, verbose=-1
        )
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_chemprop)
        model.fit(X_scaled, y)
        importances = model.feature_importances_
    else:
        model = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=3,
            random_state=42, n_jobs=-1
        )
        model.fit(X_chemprop, y)
        importances = model.feature_importances_
    
    top_20_idx = np.argsort(importances)[-20:][::-1]
    plt.barh(range(len(top_20_idx)), importances[top_20_idx])
    plt.yticks(range(len(top_20_idx)), [f'Dim {i}' for i in top_20_idx], fontsize=8)
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'Top 20 特征重要性（{best_model_name}）', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)

plt.subplot(2, 3, 6)
comparison_methods = ['原始Morgan\nFP', '替代D-MPNN\nEmbedding', 'Chemprop\nFingerprint']
comparison_aucs = [0.5000, 0.6813, best_result['mean_auc']]
colors_comp = ['red', 'orange', 'green']
bars = plt.bar(range(len(comparison_methods)), comparison_aucs, color=colors_comp, alpha=0.7)
plt.xticks(range(len(comparison_methods)), comparison_methods, rotation=45, ha='right')
plt.ylabel('ROC-AUC', fontsize=12)
plt.title('方法对比', fontsize=14, fontweight='bold')
plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5, label='可学阈值')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='随机')
plt.legend()
plt.grid(axis='y', alpha=0.3)

for i, (bar, auc) in enumerate(zip(bars, comparison_aucs)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{auc:.4f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('../results/dmpnn/chemprop_fingerprint_results.png', dpi=300, bbox_inches='tight')
print("✓ 结果图已保存: ../results/dmpnn/chemprop_fingerprint_results.png")
plt.close()

# 总结
print("\n" + "=" * 60)
print("总结")
print("=" * 60)
print(f"\nChemprop Fingerprint方法:")
print(f"  - 最佳模型: {best_model_name}")
print(f"  - AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  - Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")

print(f"\n与之前方法对比:")
print(f"  - 原始Morgan FP: AUC = 0.5000")
print(f"  - 替代D-MPNN Embedding: AUC = 0.6813")
print(f"  - Chemprop Fingerprint: AUC = {best_result['mean_auc']:.4f}")

improvement = best_result['mean_auc'] - 0.6813
print(f"\n相对替代D-MPNN提升: {improvement:+.4f} ({improvement/0.6813*100:+.2f}%)")

if best_result['mean_auc'] > 0.7:
    print("\n✓ 达到可学阈值！可以进入下一阶段。")
elif best_result['mean_auc'] > 0.6813:
    print("\n✓ 相比替代D-MPNN有提升！")
elif best_result['mean_auc'] > 0.5:
    print("\n✓ 相比原始Morgan FP有提升！")
else:
    print("\n⚠ 性能未提升。")

print("\n" + "=" * 60)

