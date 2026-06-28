"""
File: split_data.py
--------------------------------------------------
Chức năng:
- Chia dữ liệu thành train/test một lần duy nhất
- Áp dụng chia dữ liệu theo thời gian (time-based split)
- Cung cấp dữ liệu dùng chung cho tất cả mô hình

Lưu ý học thuật:
- Dataset có tính chuỗi thời gian (year, month, day, hour)
- Do đó KHÔNG sử dụng random split để tránh data leakage
- Không sử dụng stratify trong bối cảnh time-series

Input:
- data/processed/data_scaled.csv

Output:
- data/processed/splits/
    + X_train.csv
    + X_test.csv
    + y_train.csv
    + y_test.csv
--------------------------------------------------
"""

import pandas as pd
import os


def load_scaled_data(path: str) -> pd.DataFrame:
    """Đọc dữ liệu đã qua feature engineering"""
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame, target: str = "asthma_risk"):
    """
    Tách dữ liệu thành:
    - X: đặc trưng
    - y: biến mục tiêu (asthma_risk)
    """
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def split_train_test(df: pd.DataFrame):
    """
    Chia dữ liệu train/test theo thời gian:

    - Train: dữ liệu trước năm 2014
    - Test : dữ liệu từ năm 2014 trở đi

    Cách chia này phù hợp với dữ liệu chuỗi thời gian
    và giúp tránh hiện tượng data leakage.
    """
    train_df = df[df["year"] < 2014].copy()
    test_df = df[df["year"] >= 2014].copy()

    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)

    return X_train, X_test, y_train, y_test


def save_splits(X_train, X_test, y_train, y_test, output_dir: str):
    """Lưu các tập train/test ra file CSV"""

    os.makedirs(output_dir, exist_ok=True)

    X_train.to_csv(os.path.join(output_dir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(output_dir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(output_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(output_dir, "y_test.csv"), index=False)


def run_split_pipeline(input_path: str, output_dir: str):
    """
    Pipeline chia dữ liệu:
    data_scaled → train/test
    """
    df = load_scaled_data(input_path)

    X_train, X_test, y_train, y_test = split_train_test(df)
    save_splits(X_train, X_test, y_train, y_test, output_dir)


if __name__ == "__main__":
    INPUT_PATH = "Data/Processed/data_scaled.csv"
    OUTPUT_DIR = "Data/Splits"

    run_split_pipeline(INPUT_PATH, OUTPUT_DIR)
