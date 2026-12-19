# -*- coding: utf-8 -*-
"""utilz/rawcsv.py —— 读取数据集 CSV，只取 config['Headers'] 指定的前 n 列

支持两种输入：
  1) 无表头（如 SinD_v2_full_merged.csv：24 列，前 14 列标准列，后面是派生列）
     → 按 Headers 给前 len(Headers) 列命名；后面的列不读（省内存）
  2) 带表头的标准列文件 → 读前 len(Headers) 列并统一列名
（旧版里「原始 10 列长春 CSV 的内存转换」已删：当前主线只跑 SinD。）
"""
import pandas as pd


def _is_headerless(path):
    """第一行第一列能转成 float ⇒ 文件没有表头。"""
    try:
        first = pd.read_csv(path, nrows=1, header=None, encoding='utf-8-sig')
        enc = 'utf-8-sig'
    except UnicodeDecodeError:
        first = pd.read_csv(path, nrows=1, header=None, encoding='gbk')
        enc = 'gbk'
    try:
        float(first.iloc[0, 0])
        return True, enc
    except (TypeError, ValueError):
        return False, enc


def load_traffic_csv(config):
    """读取 config['detection_path'] → DataFrame（列名 = config['Headers']）。"""
    path = config['detection_path']
    headers = list(config['Headers'])
    n = len(headers)
    headerless, enc = _is_headerless(path)
    if headerless:
        return pd.read_csv(path, header=None, usecols=range(n), names=headers,
                           dtype=float, encoding=enc)
    df = pd.read_csv(path, header=0, usecols=range(n), dtype=float, encoding=enc)
    df.columns = headers
    return df
