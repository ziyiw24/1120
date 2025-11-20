"""
模型评估和可视化工具
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix, roc_auc_score
from typing import List, Optional, Tuple

from ..config.settings import (
    AUC_THRESHOLD_EXCELLENT, AUC_THRESHOLD_GOOD, AUC_THRESHOLD_LEARNABLE
)


class ModelEvaluator:
    """模型评估和可视化类"""
    
    def __init__(self):
        pass
    
    @staticmethod
    def plot_roc_curve(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        title: str = "ROC曲线",
        save_path: Optional[str] = None
    ):
        """绘制ROC曲线"""
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC curve (AUC = {auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_confusion_matrix(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "混淆矩阵",
        save_path: Optional[str] = None
    ):
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Label 0', 'Label 1'],
                    yticklabels=['Label 0', 'Label 1'])
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('真实标签', fontsize=12)
        plt.xlabel('预测标签', fontsize=12)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_cv_results(
        fold_metrics: List[float],
        metric_name: str = "AUC",
        mean_value: Optional[float] = None,
        title: Optional[str] = None,
        save_path: Optional[str] = None
    ):
        """绘制交叉验证结果"""
        if title is None:
            title = f'各折{metric_name}分布'
        
        plt.figure(figsize=(8, 6))
        plt.bar(range(1, len(fold_metrics) + 1), fold_metrics, 
                color='steelblue', alpha=0.7)
        
        if mean_value is not None:
            plt.axhline(y=mean_value, color='r', linestyle='--', 
                        label=f'平均{metric_name}: {mean_value:.4f}')
            plt.legend()
        
        plt.xlabel('Fold', fontsize=12)
        plt.ylabel(metric_name, fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        plt.ylim([0, 1])
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_comprehensive_results(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        fold_aucs: List[float],
        fold_accuracies: List[float],
        save_path: Optional[str] = None
    ):
        """绘制综合结果图"""
        mean_auc = np.mean(fold_aucs)
        mean_acc = np.mean(fold_accuracies)
        
        plt.figure(figsize=(14, 10))
        
        # ROC曲线
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        overall_auc = roc_auc_score(y_true, y_pred_proba)
        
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
        
        # 混淆矩阵
        y_pred_binary = (np.array(y_pred_proba) >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred_binary)
        
        plt.subplot(2, 2, 2)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Label 0', 'Label 1'],
                    yticklabels=['Label 0', 'Label 1'])
        plt.title('混淆矩阵', fontsize=14, fontweight='bold')
        plt.ylabel('真实标签', fontsize=12)
        plt.xlabel('预测标签', fontsize=12)
        
        # AUC分布
        plt.subplot(2, 2, 3)
        plt.bar(range(1, len(fold_aucs) + 1), fold_aucs, color='steelblue', alpha=0.7)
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
        plt.bar(range(1, len(fold_accuracies) + 1), fold_accuracies, 
                color='green', alpha=0.7)
        plt.axhline(y=mean_acc, color='r', linestyle='--', 
                    label=f'平均Accuracy: {mean_acc:.4f}')
        plt.xlabel('Fold', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('各折Accuracy分布', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.ylim([0, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def get_learnability_conclusion(mean_auc: float) -> str:
        """根据AUC判断可学性"""
        if mean_auc > AUC_THRESHOLD_EXCELLENT:
            return "模型可学性：优秀（AUC > 0.85），可进入下一阶段"
        elif mean_auc > AUC_THRESHOLD_GOOD:
            return "模型可学性：良好（AUC > 0.8），可进入下一阶段"
        elif mean_auc > AUC_THRESHOLD_LEARNABLE:
            return "模型可学性：可学（AUC > 0.7），可进入下一阶段"
        else:
            return "模型可学性：较差（AUC < 0.7），需要进一步分析数据"

