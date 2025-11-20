"""
Morgan指纹和RDKit描述符特征提取
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import AllChem

from ..config.settings import MORGAN_RADIUS, MORGAN_N_BITS, RDKIT_DESC_DIM


def generate_morgan_fingerprint(smiles: str, radius: int = None, n_bits: int = None) -> np.ndarray:
    """
    生成Morgan指纹
    
    参数:
        smiles: SMILES字符串
        radius: 半径，默认使用配置值
        n_bits: 位数，默认使用配置值
    
    返回:
        numpy数组: Morgan指纹向量
    """
    if radius is None:
        radius = MORGAN_RADIUS
    if n_bits is None:
        n_bits = MORGAN_N_BITS
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(n_bits)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        return np.array(fp)
    except Exception:
        return np.zeros(n_bits)


def generate_rdkit_descriptors(smiles: str) -> np.ndarray:
    """
    生成RDKit描述符
    
    参数:
        smiles: SMILES字符串
    
    返回:
        numpy数组: RDKit描述符向量
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(RDKIT_DESC_DIM)
        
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
        
        # 如果不足目标维度，用0填充
        while len(descriptors) < RDKIT_DESC_DIM:
            descriptors.append(0.0)
        
        return np.array(descriptors[:RDKIT_DESC_DIM])
    except Exception:
        return np.zeros(RDKIT_DESC_DIM)

