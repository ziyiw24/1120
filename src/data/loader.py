"""
数据加载工具
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

from ..config.paths import DATA_FILE


def load_data(
    file_path: Optional[Path] = None,
    required_fields: Optional[list] = None,
    drop_na_fields: Optional[list] = None
) -> pd.DataFrame:
    """
    加载Excel数据文件
    
    参数:
        file_path: 数据文件路径，默认使用配置中的路径
        required_fields: 必需字段列表
        drop_na_fields: 需要删除NA的字段列表
    
    返回:
        DataFrame: 加载的数据
    """
    if file_path is None:
        file_path = DATA_FILE
    
    if not file_path.exists():
        raise FileNotFoundError(f"数据文件不存在: {file_path}")
    
    df = pd.read_excel(file_path)
    
    # 检查必需字段
    if required_fields:
        missing_fields = [field for field in required_fields if field not in df.columns]
        if missing_fields:
            raise ValueError(f"缺少必要字段: {missing_fields}")
    
    # 删除NA
    if drop_na_fields:
        df = df.dropna(subset=drop_na_fields)
    
    return df


def load_features(
    feature_file: Path,
    label_file: Optional[Path] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    加载保存的特征和标签
    
    参数:
        feature_file: 特征文件路径 (.npy)
        label_file: 标签文件路径 (.npy)，可选
    
    返回:
        (X, y): 特征矩阵和标签数组（如果提供了label_file）
    """
    if not feature_file.exists():
        raise FileNotFoundError(f"特征文件不存在: {feature_file}")
    
    X = np.load(feature_file)
    
    y = None
    if label_file and label_file.exists():
        y = np.load(label_file)
    
    return X, y


def save_features(
    X: np.ndarray,
    save_path: Path,
    y: Optional[np.ndarray] = None,
    label_path: Optional[Path] = None
):
    """
    保存特征和标签到文件
    
    参数:
        X: 特征矩阵
        save_path: 特征保存路径
        y: 标签数组，可选
        label_path: 标签保存路径，可选
    """
    # 确保目录存在
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    np.save(save_path, X)
    
    if y is not None and label_path is not None:
        label_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(label_path, y)

