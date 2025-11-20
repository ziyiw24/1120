"""
模型训练工具
"""

import numpy as np
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from typing import Tuple, List, Dict, Any, Optional
import lightgbm as lgb

from ..config.settings import (
    RANDOM_STATE, N_FOLDS, N_REPEATS,
    LIGHTGBM_PARAMS, RANDOM_FOREST_PARAMS
)


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str = "lightgbm",
    model_params: Optional[Dict[str, Any]] = None
):
    """
    训练模型
    
    参数:
        X: 特征矩阵
        y: 标签数组
        model_type: 模型类型 ("lightgbm", "random_forest", "logistic_regression")
        model_params: 模型参数字典
    
    返回:
        训练好的模型
    """
    if model_type == "lightgbm":
        params = LIGHTGBM_PARAMS.copy()
        if model_params:
            params.update(model_params)
        model = lgb.LGBMClassifier(**params)
    elif model_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        params = RANDOM_FOREST_PARAMS.copy()
        if model_params:
            params.update(model_params)
        model = RandomForestClassifier(**params)
    elif model_type == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        params = {'random_state': RANDOM_STATE, 'max_iter': 1000}
        if model_params:
            params.update(model_params)
        model = LogisticRegression(**params)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    model.fit(X, y)
    return model


def evaluate_model(
    model,
    X: np.ndarray,
    y: np.ndarray
) -> Dict[str, float]:
    """
    评估模型
    
    参数:
        model: 训练好的模型
        X: 特征矩阵
        y: 标签数组
    
    返回:
        评估指标字典
    """
    y_pred = model.predict(X)
    y_pred_proba = model.predict_proba(X)[:, 1]
    
    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_pred_proba)
    
    return {
        'accuracy': acc,
        'roc_auc': auc
    }


def cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str = "lightgbm",
    model_params: Optional[Dict[str, Any]] = None,
    cv_type: str = "stratified",
    n_splits: int = None,
    n_repeats: int = None,
    return_predictions: bool = False
) -> Dict[str, Any]:
    """
    交叉验证
    
    参数:
        X: 特征矩阵
        y: 标签数组
        model_type: 模型类型
        model_params: 模型参数字典
        cv_type: 交叉验证类型 ("stratified" 或 "repeated_stratified")
        n_splits: 折数
        n_repeats: 重复次数（仅用于 repeated_stratified）
        return_predictions: 是否返回预测结果
    
    返回:
        交叉验证结果字典
    """
    if n_splits is None:
        n_splits = N_FOLDS
    if n_repeats is None:
        n_repeats = N_REPEATS
    
    if cv_type == "stratified":
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        splits = list(cv.split(X, y))
    elif cv_type == "repeated_stratified":
        cv = RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_STATE
        )
        splits = list(cv.split(X, y))
    else:
        raise ValueError(f"不支持的交叉验证类型: {cv_type}")
    
    fold_accuracies = []
    fold_aucs = []
    fold_predictions = []
    fold_true_labels = []
    
    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # 训练模型
        model = train_model(X_train, y_train, model_type, model_params)
        
        # 评估
        results = evaluate_model(model, X_val, y_val)
        
        fold_accuracies.append(results['accuracy'])
        fold_aucs.append(results['roc_auc'])
        
        if return_predictions:
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            fold_predictions.extend(y_pred_proba)
            fold_true_labels.extend(y_val)
    
    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    
    result = {
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'mean_roc_auc': mean_auc,
        'std_roc_auc': std_auc,
        'fold_accuracies': fold_accuracies,
        'fold_aucs': fold_aucs,
        'n_folds': len(splits)
    }
    
    if return_predictions:
        result['predictions'] = fold_predictions
        result['true_labels'] = fold_true_labels
    
    return result

