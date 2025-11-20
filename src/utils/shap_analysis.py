"""
SHAP可解释性分析工具
"""

import numpy as np
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from typing import Optional


def compute_shap_values(
    model,
    X: np.ndarray,
    sample_size: Optional[int] = None
) -> np.ndarray:
    """
    计算SHAP值
    
    参数:
        model: 训练好的模型
        X: 特征矩阵
        sample_size: 采样大小（如果None则使用全部数据）
    
    返回:
        SHAP值数组
    """
    if sample_size is not None and sample_size < len(X):
        sample_idx = np.random.choice(len(X), sample_size, replace=False)
        X_sample = X[sample_idx]
    else:
        X_sample = X
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # 如果是二分类，取正类的SHAP值
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    return shap_values


def plot_shap_analysis(
    shap_values: np.ndarray,
    X: np.ndarray,
    top_n: int = 20,
    save_path: Optional[Path] = None
):
    """
    绘制SHAP分析图
    
    参数:
        shap_values: SHAP值数组
        X: 特征矩阵
        top_n: 显示前N个重要特征
        save_path: 保存路径
    """
    # 计算平均绝对SHAP值
    mean_abs_shap = np.abs(shap_values).mean(0)
    top_indices = np.argsort(mean_abs_shap)[-top_n:][::-1]
    
    plt.figure(figsize=(14, 10))
    
    # Top特征条形图
    plt.subplot(2, 1, 1)
    top_shap_values = mean_abs_shap[top_indices]
    feature_names = [f'Feature_{i}' for i in top_indices]
    colors = plt.cm.viridis(np.linspace(0, 1, len(top_indices)))
    plt.barh(range(len(top_indices)), top_shap_values, color=colors)
    plt.yticks(range(len(top_indices)), feature_names)
    plt.xlabel('平均|SHAP值|', fontsize=12)
    plt.title(f'Top {top_n} 重要特征（SHAP值）', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    
    # SHAP值分布图
    plt.subplot(2, 1, 2)
    top_shap_subset = shap_values[:, top_indices]
    for i, idx in enumerate(top_indices):
        y_pos = len(top_indices) - 1 - i
        shap_vals = top_shap_subset[:, i]
        plt.scatter(shap_vals, [y_pos] * len(shap_vals), 
                    alpha=0.5, s=20, c=shap_vals, cmap='RdBu_r', 
                    vmin=-abs(shap_vals).max(), vmax=abs(shap_vals).max())
    plt.yticks(range(len(top_indices)), feature_names)
    plt.xlabel('SHAP值', fontsize=12)
    plt.title(f'Top {top_n} 特征的SHAP值分布', fontsize=14, fontweight='bold')
    plt.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
    plt.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    # 尝试生成SHAP summary plot
    try:
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X, show=False, max_display=top_n, plot_size=(12, 8))
        if save_path:
            summary_path = save_path.parent / f"{save_path.stem}_summary.png"
            plt.savefig(summary_path, dpi=300, bbox_inches='tight')
            plt.close()
    except Exception:
        pass  # 如果失败则跳过

