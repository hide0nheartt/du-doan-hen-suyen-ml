"""
File: preprocessing.py
--------------------------------------------------
Chức năng:
- Tiền xử lý dữ liệu cơ bản (data cleaning)
- Xử lý missing values theo hướng an toàn cho dữ liệu chuỗi thời gian
- Loại bỏ cột không cần thiết

Output:
- data/processed/data_clean.csv
--------------------------------------------------
"""

import pandas as pd

# 1. LOAD RAW DATA
def load_raw_data(path: str) -> pd.DataFrame:
    """Đọc dữ liệu gốc từ thư mục data/raw"""
    return pd.read_csv(path)

# 2. DROP CỘT KHÔNG CẦN THIẾT
def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Loại bỏ các cột không cần thiết cho mô hình
    """
    if 'No' in df.columns:
        df = df.drop(columns=['No'])
    return df

# 3. XỬ LÝ GIÁ TRỊ KHUYẾT
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Xử lý missing values theo hướng an toàn cho dữ liệu chuỗi thời gian:
    - Với biến PM2.5: sử dụng forward fill (ffill) để tránh
      việc sử dụng thông tin từ tương lai (tránh data leakage).
    - Loại bỏ các dòng còn thiếu sau khi xử lý.
    """
    if 'pm2.5' in df.columns:
        # Forward fill: chỉ sử dụng giá trị trong quá khứ
        df["pm2.5"] = df["pm2.5"].ffill()

    # Loại bỏ các dòng vẫn còn missing
    df = df.dropna()
    return df

# 4. LƯU DỮ LIỆU SAU KHI LÀM SẠCH
def save_clean_data(df: pd.DataFrame, output_path: str):
    """Lưu dữ liệu sạch sau khi tiền xử lý"""
    df.to_csv(output_path, index=False)

# 5. PIPELINE PREPROCESSING
def run_preprocessing(input_path: str, output_path: str):
    """
    Pipeline preprocessing:
    raw data → clean data

    Pipeline này chỉ nhằm mục đích làm sạch dữ liệu,
    các bước xử lý nâng cao (feature engineering, scaling,
    tạo biến target, chia train/test) được thực hiện ở các file khác.
    """
    df = load_raw_data(input_path)
    df = drop_unused_columns(df)
    df = handle_missing_values(df)
    save_clean_data(df, output_path)


if __name__ == "__main__":
    INPUT_PATH = "Data/Raw/PRSA_data_2010.1.1-2014.12.31.csv"
    OUTPUT_PATH = "Data/Processed/data_clean.csv"

    run_preprocessing(INPUT_PATH, OUTPUT_PATH)
