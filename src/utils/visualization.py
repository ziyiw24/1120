"""
可视化工具
"""

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from typing import Optional


def plot_label_distribution(
    df: pd.DataFrame,
    label_col: str = "Label_1",
    save_path: Optional[Path] = None
):
    """
    绘制标签分布图
    
    参数:
        df: 数据DataFrame
        label_col: 标签列名
        save_path: 保存路径
    """
    label_counts = df[label_col].value_counts()
    
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    label_counts.plot(kind='bar', color=['#3498db', '#e74c3c'])
    plt.title('Label_1 分布（数量）', fontsize=14, fontweight='bold')
    plt.xlabel('Label_1', fontsize=12)
    plt.ylabel('数量', fontsize=12)
    plt.xticks(rotation=0)
    plt.grid(axis='y', alpha=0.3)
    
    plt.subplot(1, 2, 2)
    df[label_col].value_counts(normalize=True).plot(
        kind='bar', color=['#3498db', '#e74c3c']
    )
    plt.title('Label_1 分布（比例）', fontsize=14, fontweight='bold')
    plt.xlabel('Label_1', fontsize=12)
    plt.ylabel('比例', fontsize=12)
    plt.xticks(rotation=0)
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

