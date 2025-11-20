"""
模型训练和评估模块
"""

from .trainer import train_model, evaluate_model, cross_validate
from .evaluator import ModelEvaluator

__all__ = ['train_model', 'evaluate_model', 'cross_validate', 'ModelEvaluator']

