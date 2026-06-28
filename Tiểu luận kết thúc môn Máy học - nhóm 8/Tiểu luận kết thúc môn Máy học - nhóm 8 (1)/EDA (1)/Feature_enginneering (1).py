"""
File: feature_engineering.py
--------------------------------------------------
Chức năng:
- Thực hiện Feature Engineering
- Xây dựng biến mục tiêu asthma_risk (3 mức)
- Encode biến thời gian
- Encode biến phân loại
- Chuẩn bị dữ liệu đầu vào cho bước chia train/test

Lưu ý học thuật:
- File này KHÔNG thực hiện chuẩn hóa dữ liệu
- Việc chuẩn hóa (scaling) được thực hiện SAU khi chia train/test
  để tránh data leakage

Output:
- data/processed/data_scaled.csv
--------------------------------------------------
"""

import pandas as pd
import numpy as np
import os


def load_clean_data(path: str) -> pd.DataFrame:
    """Đọc dữ liệu đã làm sạch"""
    return pd.read_csv(path)


# 1. XÂY DỰNG BIẾN MỤC TIÊU (asthma_risk)
def build_asthma_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Xây dựng biến mục tiêu asthma_risk dựa trên PM2.5

    Quy ước:
    - PM2.5 ≤ 35      → 0 (Thấp)
    - 35 < PM2.5 ≤ 75 → 1 (Trung bình)
    - PM2.5 > 75      → 2 (Cao)
    """

    conditions = [
        df['pm2.5'] <= 35,
        (df['pm2.5'] > 35) & (df['pm2.5'] <= 75),
        df['pm2.5'] > 75
    ]

    df['asthma_risk'] = np.select(conditions, [0, 1, 2])
    return df


# 2. XỬ LÝ BIẾN THỜI GIAN
def process_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode chu kỳ cho các biến thời gian nhằm phản ánh tính mùa vụ
    """

    # Encode hour (chu kỳ ngày)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # Encode month (chu kỳ năm)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # Loại bỏ các biến thời gian gốc không cần thiết
    df = df.drop(columns=['month', 'hour', 'day'])

    return df


# 3. ENCODE BIẾN PHÂN LOẠI
def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-Hot Encoding cho biến hướng gió (cbwd)
    """
    if 'cbwd' in df.columns:
        df = pd.get_dummies(df, columns=['cbwd'], drop_first=True)
    return df


# 4. TÁCH X – y
def split_features_target(df: pd.DataFrame, target: str = "asthma_risk"):
    """
    Tách dữ liệu thành:
    - X: đặc trưng đầu vào
    - y: biến mục tiêu
    """
    # Drop pm2.5 khỏi X để tránh target leakage
    X = df.drop(columns=[target, "pm2.5"])
    y = df[target]
    return X, y


# 5. LƯU DỮ LIỆU SAU FEATURE ENGINEERING
def save_scaled_data(X: pd.DataFrame, y: pd.Series, output_path: str):
    """
    Lưu dữ liệu sau feature engineering (chưa scale)
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df_out = pd.concat([X, y], axis=1)
    df_out.to_csv(output_path, index=False)


# 7. PIPELINE FEATURE ENGINEERING
def run_feature_engineering(input_path: str, output_path: str):
    """
    Pipeline feature engineering:
    data_clean → data_scaled (chưa chuẩn hóa)
    """
    df = load_clean_data(input_path)
    df = build_asthma_risk(df)
    df = process_time_features(df)
    df = encode_categorical_features(df)

    X, y = split_features_target(df)

    save_scaled_data(X, y, output_path)


if __name__ == "__main__":
    INPUT_PATH = "Data/Processed/data_clean.csv"
    OUTPUT_PATH = "Data/Processed/data_scaled.csv"

    print("📂 Current working directory:", os.getcwd())
    run_feature_engineering(INPUT_PATH, OUTPUT_PATH)
