"""
生成实验汇总可视化
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("生成实验汇总可视化...")

# 所有实验结果
experiments = [
    {"方法": "原始Morgan FP", "模型": "LightGBM", "AUC": 0.5000, "Accuracy": 0.5422, "std_auc": 0.0000, "特征数": 2248, "类别": "Baseline"},
    {"方法": "RandomForest\n(原始特征)", "模型": "RandomForest", "AUC": 0.6245, "Accuracy": 0.5844, "std_auc": 0.1757, "特征数": 2248, "类别": "优化"},
    {"方法": "PCA(20)\n+ LightGBM", "模型": "LightGBM", "AUC": 0.6228, "Accuracy": 0.6511, "std_auc": 0.2320, "特征数": 20, "类别": "降维"},
    {"方法": "替代D-MPNN\nEmbedding", "模型": "RandomForest", "AUC": 0.6813, "Accuracy": 0.5800, "std_auc": 0.0824, "特征数": 300, "类别": "D-MPNN"},
    {"方法": "Chemprop\nFingerprint", "模型": "RandomForest", "AUC": 0.6005, "Accuracy": 0.5844, "std_auc": 0.1511, "特征数": 2048, "类别": "Chemprop"},
]

df = pd.DataFrame(experiments)
df = df.sort_values('AUC', ascending=False)

# 创建汇总图
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. 所有方法AUC对比
ax1 = axes[0, 0]
colors = ['red' if x == 'Baseline' else 'orange' if x == '优化' else 'green' if x == 'D-MPNN' else 'blue' for x in df['类别']]
bars = ax1.barh(range(len(df)), df['AUC'], color=colors, alpha=0.7)
ax1.set_yticks(range(len(df)))
ax1.set_yticklabels(df['方法'], fontsize=10)
ax1.set_xlabel('ROC-AUC', fontsize=12)
ax1.set_title('所有方法AUC对比', fontsize=14, fontweight='bold')
ax1.axvline(x=0.7, color='g', linestyle='--', alpha=0.5, label='可学阈值')
ax1.axvline(x=0.5, color='r', linestyle='--', alpha=0.5, label='随机')
ax1.legend()
ax1.grid(axis='x', alpha=0.3)
ax1.invert_yaxis()
# 添加数值标签
for i, (bar, auc) in enumerate(zip(bars, df['AUC'])):
    ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
             f'{auc:.4f}', va='center', fontsize=10)

# 2. 性能提升路径
ax2 = axes[0, 1]
methods_order = ['原始Morgan FP', 'RandomForest\n(原始特征)', '替代D-MPNN\nEmbedding']
aucs_order = [0.5000, 0.6245, 0.6813]
ax2.plot(range(len(methods_order)), aucs_order, 'o-', linewidth=2, markersize=10, color='steelblue')
ax2.set_xticks(range(len(methods_order)))
ax2.set_xticklabels(methods_order, rotation=45, ha='right')
ax2.set_ylabel('ROC-AUC', fontsize=12)
ax2.set_title('性能提升路径', fontsize=14, fontweight='bold')
ax2.axhline(y=0.7, color='g', linestyle='--', alpha=0.5, label='可学阈值')
ax2.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='随机')
ax2.legend()
ax2.grid(alpha=0.3)
# 添加提升百分比
for i in range(len(methods_order)-1):
    improvement = (aucs_order[i+1] - aucs_order[i]) / aucs_order[i] * 100
    ax2.annotate(f'+{improvement:.1f}%', 
                xy=((i+i+1)/2, (aucs_order[i]+aucs_order[i+1])/2),
                xytext=(0, 10), textcoords='offset points',
                ha='center', fontsize=10, color='green', fontweight='bold')

# 3. 特征维度 vs AUC
ax3 = axes[0, 2]
scatter = ax3.scatter(df['特征数'], df['AUC'], s=200, alpha=0.6, 
                     c=df['AUC'], cmap='viridis', edgecolors='black', linewidth=1.5)
ax3.set_xlabel('特征数量', fontsize=12)
ax3.set_ylabel('ROC-AUC', fontsize=12)
ax3.set_title('特征维度 vs AUC', fontsize=14, fontweight='bold')
ax3.set_xscale('log')
ax3.axhline(y=0.7, color='g', linestyle='--', alpha=0.5)
ax3.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
ax3.grid(alpha=0.3)
plt.colorbar(scatter, ax=ax3, label='AUC')
# 添加方法标签
for idx, row in df.iterrows():
    ax3.annotate(row['方法'].replace('\n', ' '), 
                (row['特征数'], row['AUC']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=8, alpha=0.7)

# 4. 模型对比（RandomForest vs LightGBM）
ax4 = axes[1, 0]
rf_methods = df[df['模型'] == 'RandomForest']
lgb_methods = df[df['模型'] == 'LightGBM']
x_pos = np.arange(max(len(rf_methods), len(lgb_methods)))
width = 0.35
if len(rf_methods) > 0:
    ax4.bar(x_pos[:len(rf_methods)] - width/2, rf_methods['AUC'], width, 
            label='RandomForest', alpha=0.7, color='steelblue')
if len(lgb_methods) > 0:
    ax4.bar(x_pos[:len(lgb_methods)] + width/2, lgb_methods['AUC'], width,
            label='LightGBM', alpha=0.7, color='green')
ax4.set_ylabel('ROC-AUC', fontsize=12)
ax4.set_title('模型类型对比', fontsize=14, fontweight='bold')
ax4.axhline(y=0.7, color='g', linestyle='--', alpha=0.5)
ax4.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
ax4.legend()
ax4.grid(axis='y', alpha=0.3)

# 5. 稳定性分析（标准差）
ax5 = axes[1, 1]
std_data = df[df['std_auc'] > 0].sort_values('AUC', ascending=False)
if len(std_data) > 0:
    bars = ax5.barh(range(len(std_data)), std_data['AUC'], 
                   xerr=std_data['std_auc'], alpha=0.7, color='orange')
    ax5.set_yticks(range(len(std_data)))
    ax5.set_yticklabels(std_data['方法'], fontsize=9)
    ax5.set_xlabel('ROC-AUC ± 标准差', fontsize=12)
    ax5.set_title('方法稳定性分析', fontsize=14, fontweight='bold')
    ax5.axvline(x=0.7, color='g', linestyle='--', alpha=0.5)
    ax5.axvline(x=0.5, color='r', linestyle='--', alpha=0.5)
    ax5.grid(axis='x', alpha=0.3)
    ax5.invert_yaxis()

# 6. 综合评分（AUC + 稳定性）
ax6 = axes[1, 2]
# 计算综合评分：AUC - 标准差（稳定性惩罚）
df['综合评分'] = df['AUC'] - df['std_auc'].fillna(0)
df_sorted = df.sort_values('综合评分', ascending=False)
bars = ax6.barh(range(len(df_sorted)), df_sorted['综合评分'], 
               alpha=0.7, color='purple')
ax6.set_yticks(range(len(df_sorted)))
ax6.set_yticklabels(df_sorted['方法'], fontsize=9)
ax6.set_xlabel('综合评分 (AUC - 标准差)', fontsize=12)
ax6.set_title('综合评分排名', fontsize=14, fontweight='bold')
ax6.grid(axis='x', alpha=0.3)
ax6.invert_yaxis()
# 添加数值标签
for i, (bar, score) in enumerate(zip(bars, df_sorted['综合评分'])):
    ax6.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
             f'{score:.4f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('../results/experiment_summary.png', dpi=300, bbox_inches='tight')
print("✓ 实验汇总图已保存: ../results/experiment_summary.png")
plt.close()

# 生成详细对比表
print("\n生成详细对比表...")
summary_table = df[['方法', '模型', 'AUC', 'Accuracy', 'std_auc', '特征数']].copy()
summary_table = summary_table.rename(columns={'std_auc': '标准差'})
summary_table['相对提升'] = ((summary_table['AUC'] - 0.5) / 0.5 * 100).round(1).astype(str) + '%'
summary_table.to_csv('../results/experiment_summary_table.csv', index=False, encoding='utf-8-sig')
print("✓ 对比表已保存: ../results/experiment_summary_table.csv")

print("\n" + "=" * 60)
print("汇总完成！")
print("=" * 60)

