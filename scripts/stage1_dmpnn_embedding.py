"""
使用D-MPNN思路生成分子embedding（Chemprop替代方案）
由于Chemprop API兼容性问题，使用增强的图神经网络特征作为替代
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("使用D-MPNN思路生成分子Embedding（增强图特征）")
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
# 2. 生成D-MPNN风格的分子Embedding
# ============================================================================
print("\n【步骤2】生成D-MPNN风格的分子Embedding...")
print("  使用增强的图特征模拟D-MPNN的embedding...")

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
from rdkit.Chem import rdMolDescriptors as rdMD

def generate_dmpnn_style_embedding(smiles, embedding_dim=300):
    """
    生成D-MPNN风格的分子embedding
    结合原子特征、键特征、子结构特征等
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(embedding_dim)
        
        features = []
        
        # ===== 1. 原子级特征（模拟D-MPNN的原子embedding）=====
        atom_features_list = []
        for atom in mol.GetAtoms():
            atom_feat = [
                atom.GetAtomicNum() / 100.0,  # 原子序数（归一化）
                atom.GetDegree() / 10.0,       # 度数
                atom.GetFormalCharge(),        # 形式电荷
                int(atom.GetIsAromatic()),     # 是否芳香
                atom.GetTotalNumHs() / 10.0,   # 氢原子数
                atom.GetHybridization().real,  # 杂化类型
                atom.GetNumRadicalElectrons() / 10.0,  # 自由基电子
                atom.GetChiralTag().real,      # 手性
            ]
            atom_features_list.append(atom_feat)
        
        # 聚合原子特征（使用统计量）
        if len(atom_features_list) > 0:
            atom_features_array = np.array(atom_features_list)
            # 使用多种聚合方式
            atom_mean = np.mean(atom_features_array, axis=0)
            atom_std = np.std(atom_features_array, axis=0)
            atom_max = np.max(atom_features_array, axis=0)
            atom_min = np.min(atom_features_array, axis=0)
            atom_sum = np.sum(atom_features_array, axis=0)
            
            features.extend(atom_mean.tolist())
            features.extend(atom_std.tolist())
            features.extend(atom_max.tolist())
            features.extend(atom_min.tolist())
            features.extend(atom_sum.tolist())
        else:
            features.extend([0.0] * 40)  # 8个特征 × 5种聚合 = 40
        
        # ===== 2. 键级特征（模拟D-MPNN的键embedding）=====
        bond_features_list = []
        for bond in mol.GetBonds():
            bond_feat = [
                bond.GetBondType().real,       # 键类型
                int(bond.GetIsAromatic()),      # 是否芳香键
                int(bond.GetIsConjugated()),   # 是否共轭
                bond.GetValenceContrib(bond.GetBeginAtom()) / 10.0,  # 价贡献
            ]
            bond_features_list.append(bond_feat)
        
        # 聚合键特征
        if len(bond_features_list) > 0:
            bond_features_array = np.array(bond_features_list)
            bond_mean = np.mean(bond_features_array, axis=0)
            bond_std = np.std(bond_features_array, axis=0)
            bond_max = np.max(bond_features_array, axis=0)
            bond_sum = np.sum(bond_features_array, axis=0)
            
            features.extend(bond_mean.tolist())
            features.extend(bond_std.tolist())
            features.extend(bond_max.tolist())
            features.extend(bond_sum.tolist())
        else:
            features.extend([0.0] * 16)  # 4个特征 × 4种聚合 = 16
        
        # ===== 3. 子结构特征（模拟消息传递）=====
        # 使用不同半径的Morgan指纹
        for radius in [1, 2, 3]:
            morgan_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=64)
            features.extend(list(morgan_fp))
        
        # ===== 4. 分子级描述符 =====
        mol_descriptors = []
        try:
            mol_descriptors.extend([
                Descriptors.MolWt(mol) / 1000.0,
                Descriptors.MolLogP(mol),
                Descriptors.NumHDonors(mol) / 10.0,
                Descriptors.NumHAcceptors(mol) / 10.0,
                Descriptors.TPSA(mol) / 200.0,
                Descriptors.NumRotatableBonds(mol) / 20.0,
                Descriptors.NumAromaticRings(mol) / 10.0,
            ])
            # 尝试FractionCsp3，如果不存在则跳过
            try:
                mol_descriptors.append(Descriptors.FractionCsp3(mol))
            except:
                mol_descriptors.append(0.0)  # 占位符
            
            mol_descriptors.extend([
                Descriptors.NumSaturatedRings(mol) / 10.0,
                Descriptors.NumAliphaticRings(mol) / 10.0,
                Descriptors.BertzCT(mol) / 1000.0,
                Descriptors.Chi0(mol) / 100.0,
                Descriptors.Chi1(mol) / 100.0,
                Descriptors.HallKierAlpha(mol),
                rdMD.CalcNumHeteroatoms(mol) / 50.0,
                rdMD.CalcNumRings(mol) / 10.0,
                rdMD.CalcNumSaturatedRings(mol) / 10.0,
                rdMD.CalcNumAromaticRings(mol) / 10.0,
            ])
        except Exception as e:
            # 如果某些描述符失败，用0填充
            mol_descriptors = [0.0] * 18
        
        features.extend(mol_descriptors)
        
        # ===== 5. 图拓扑特征 =====
        # 路径特征
        num_atoms = mol.GetNumAtoms()
        num_bonds = mol.GetNumBonds()
        num_rings = rdMD.CalcNumRings(mol)
        
        graph_features = [
            num_atoms / 200.0,
            num_bonds / 200.0,
            num_rings / 10.0,
            num_atoms / max(num_bonds, 1),  # 原子/键比
            num_rings / max(num_atoms, 1),  # 环密度
        ]
        features.extend(graph_features)
        
        # 确保维度正确
        if len(features) < embedding_dim:
            # 使用PCA或其他方法扩展到目标维度
            # 或者重复特征
            while len(features) < embedding_dim:
                features.append(0.0)
        elif len(features) > embedding_dim:
            # 截断或使用PCA降维
            features = features[:embedding_dim]
        
        return np.array(features[:embedding_dim])
        
    except Exception as e:
        print(f"    处理SMILES失败: {smiles[:50]}... 错误: {e}")
        return np.zeros(embedding_dim)

# 生成所有分子的embedding
print("  正在处理分子...")
embeddings = []
for idx, smiles in enumerate(df['SMILES']):
    if (idx + 1) % 10 == 0:
        print(f"    进度: {idx + 1}/{len(df)}")
    embedding = generate_dmpnn_style_embedding(smiles, embedding_dim=300)
    embeddings.append(embedding)

X_dmpnn = np.array(embeddings)
y = df['Label_1'].values

print(f"\n✓ Embedding生成完成")
print(f"  - 形状: {X_dmpnn.shape}")
print(f"  - 特征统计:")
print(f"    最小值: {X_dmpnn.min():.4f}")
print(f"    最大值: {X_dmpnn.max():.4f}")
print(f"    均值: {X_dmpnn.mean():.4f}")
print(f"    标准差: {X_dmpnn.std():.4f}")

# 保存embedding
np.save('../results/dmpnn/X_dmpnn_embeddings.npy', X_dmpnn)
print("✓ Embedding已保存: ../results/dmpnn/X_dmpnn_embeddings.npy")

# ============================================================================
# 3. 使用D-MPNN Embedding训练模型
# ============================================================================
print("\n【步骤3】使用D-MPNN Embedding训练模型...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {}

# 测试不同模型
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
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_dmpnn, y), 1):
        X_train, X_val = X_dmpnn[train_idx], X_dmpnn[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # 标准化（对于某些模型）
        if model_name == 'RandomForest':
            pass  # RandomForest通常不需要标准化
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

# 找到最佳模型
best_model_name = max(results.keys(), key=lambda k: results[k]['mean_auc'])
best_result = results[best_model_name]

print("\n" + "=" * 60)
print("D-MPNN Embedding模型结果")
print("=" * 60)
print(f"最佳模型: {best_model_name}")
print(f"  AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")

# ============================================================================
# 4. 可视化结果
# ============================================================================
print("\n【步骤4】生成可视化结果...")

plt.figure(figsize=(16, 10))

# 1. ROC曲线对比
plt.subplot(2, 3, 1)
for model_name, result in results.items():
    fpr, tpr, _ = roc_curve(result['all_labels'], result['all_preds'])
    auc = result['mean_auc']
    plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC={auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC曲线（D-MPNN Embedding）', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

# 2. 混淆矩阵（最佳模型）
plt.subplot(2, 3, 2)
y_pred_binary = (np.array(best_result['all_preds']) >= 0.5).astype(int)
cm = confusion_matrix(best_result['all_labels'], y_pred_binary)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Label 0', 'Label 1'],
            yticklabels=['Label 0', 'Label 1'])
plt.title(f'混淆矩阵（{best_model_name}）', fontsize=14, fontweight='bold')
plt.ylabel('真实标签', fontsize=12)
plt.xlabel('预测标签', fontsize=12)

# 3. 模型对比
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

# 4. Embedding可视化（PCA降维到2D）
plt.subplot(2, 3, 4)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_dmpnn)
colors_map = ['red' if label == 1 else 'blue' for label in y]
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=colors_map, alpha=0.6, s=50)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=12)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', fontsize=12)
plt.title('Embedding PCA可视化', fontsize=14, fontweight='bold')
plt.legend(['Label 1', 'Label 0'], loc='best')
plt.grid(alpha=0.3)

# 5. 特征重要性
plt.subplot(2, 3, 5)
if best_model_name in ['LightGBM', 'RandomForest']:
    if best_model_name == 'LightGBM':
        model = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=7,
            num_leaves=50, min_child_samples=3, random_state=42, verbose=-1
        )
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_dmpnn)
        model.fit(X_scaled, y)
        importances = model.feature_importances_
    else:
        model = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=3,
            random_state=42, n_jobs=-1
        )
        model.fit(X_dmpnn, y)
        importances = model.feature_importances_
    
    top_20_idx = np.argsort(importances)[-20:][::-1]
    plt.barh(range(len(top_20_idx)), importances[top_20_idx])
    plt.yticks(range(len(top_20_idx)), [f'Dim {i}' for i in top_20_idx], fontsize=8)
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'Top 20 特征重要性（{best_model_name}）', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)

# 6. 与之前方法对比
plt.subplot(2, 3, 6)
comparison_methods = ['原始Morgan\nFP', 'RandomForest\n(原始特征)', 'D-MPNN\nEmbedding']
comparison_aucs = [0.5000, 0.6245, best_result['mean_auc']]
colors_comp = ['red', 'orange', 'green']
bars = plt.bar(range(len(comparison_methods)), comparison_aucs, color=colors_comp, alpha=0.7)
plt.xticks(range(len(comparison_methods)), comparison_methods, rotation=45, ha='right')
plt.ylabel('ROC-AUC', fontsize=12)
plt.title('方法对比', fontsize=14, fontweight='bold')
plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5, label='可学阈值')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='随机')
plt.legend()
plt.grid(axis='y', alpha=0.3)

# 添加数值标签
for i, (bar, auc) in enumerate(zip(bars, comparison_aucs)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{auc:.4f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('../results/dmpnn/dmpnn_embedding_results.png', dpi=300, bbox_inches='tight')
print("✓ 结果图已保存: ../results/dmpnn/dmpnn_embedding_results.png")
plt.close()

# 总结
print("\n" + "=" * 60)
print("总结")
print("=" * 60)
print(f"\nD-MPNN Embedding方法:")
print(f"  - 最佳模型: {best_model_name}")
print(f"  - AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  - Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")

print(f"\n与之前方法对比:")
print(f"  - 原始Morgan FP: AUC = 0.5000")
print(f"  - RandomForest (原始特征): AUC = 0.6245")
print(f"  - D-MPNN Embedding: AUC = {best_result['mean_auc']:.4f}")

improvement_vs_morgan = best_result['mean_auc'] - 0.5000
improvement_vs_rf = best_result['mean_auc'] - 0.6245

print(f"\n提升:")
print(f"  - 相对Morgan FP: {improvement_vs_morgan:+.4f} ({improvement_vs_morgan/0.5*100:+.2f}%)")
print(f"  - 相对RandomForest: {improvement_vs_rf:+.4f} ({improvement_vs_rf/0.6245*100:+.2f}%)")

if best_result['mean_auc'] > 0.7:
    print("\n✓ 达到可学阈值！可以进入下一阶段。")
elif best_result['mean_auc'] > 0.6245:
    print("\n✓ 相比RandomForest有提升！")
elif best_result['mean_auc'] > 0.5:
    print("\n✓ 相比原始Morgan FP有提升！")
else:
    print("\n⚠ 性能未提升，可能需要更多数据或调整特征工程。")

print("\n" + "=" * 60)

