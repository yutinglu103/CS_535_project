import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================================
# 1. 读取原始数据
# ============================================================================
data_path = "data/Digital Job-Seeking Experience of CS Graduate Students_April 28, 2026_12.51.csv"
df = pd.read_csv(data_path, skiprows=[1])  # 跳过第二行（JSON元数据）

print("=" * 80)
print("1. 原始数据信息")
print("=" * 80)
print(f"数据行数: {df.shape[0]}")
print(f"数据列数: {df.shape[1]}")

# ============================================================================
# 2. 删除系统行和元数据行
# ============================================================================
# 删除包含系统信息的行（如包含"ImportId"的行）
df_clean = df[~df['Status'].astype(str).str.contains('ImportId', na=False)].copy()
df_clean = df_clean[~df_clean['Status'].astype(str).str.contains('start', case=False, na=False)].copy()
df_clean = df_clean.reset_index(drop=True)

print(f"\n删除系统行后，数据行数: {df_clean.shape[0]}")

# ============================================================================
# 3. 删除不必要的列
# ============================================================================
# 删除个人信息列、元数据列和时间戳列
columns_to_drop = [
    'RecipientLastName', 'RecipientFirstName', 'RecipientEmail', 
    'ExternalReference', 'IPAddress', 'Q4_10_TEXT',
    'StartDate', 'EndDate', 'Status', 'Progress', 'Duration (in seconds)',
    'Finished', 'RecordedDate', 'ResponseId', 'LocationLatitude', 
    'LocationLongitude', 'DistributionChannel', 'UserLanguage'
]

# 删除存在的不必要列
columns_to_drop = [col for col in columns_to_drop if col in df_clean.columns]
df_clean = df_clean.drop(columns=columns_to_drop)

print("\n" + "=" * 80)
print("2. 删除列")
print("=" * 80)
print(f"删除的列数: {len(columns_to_drop)}")
print(f"删除后列数: {df_clean.shape[1]}")
print(f"删除的列: {columns_to_drop}")

# ============================================================================
# 4. 数据类型转换
# ============================================================================
# 转换问卷回答列为数字（Q1到Q28）
# Q4是多选题，保持为字符串
question_columns = [col for col in df_clean.columns if col.startswith('Q') and col not in ['Q4_10_TEXT', 'Q4']]
for col in question_columns:
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

print("\n" + "=" * 80)
print("3. 数据类型转换完成")
print("=" * 80)
print("Q4列保留为字符串（多选题）")
print(df_clean[['Q4'] + question_columns[:5]].dtypes)

# ============================================================================
# 5. 删除缺失值过多的行（超过5个问题空白）
# ============================================================================
initial_rows = df_clean.shape[0]
# 计算每行的缺失值个数
missing_count_per_row = df_clean.isnull().sum(axis=1)
# 只保留缺失值个数小于等于5个的行
df_clean = df_clean[missing_count_per_row <= 5]
df_clean = df_clean.reset_index(drop=True)
deleted_rows = initial_rows - df_clean.shape[0]

print("\n" + "=" * 80)
print("4. 删除超过5个问题空白的行")
print("=" * 80)
print(f"原始行数: {initial_rows}")
print(f"删除行数: {deleted_rows}")
print(f"保留行数: {df_clean.shape[0]}")

# ============================================================================
# 6. 删除Q25-Q28列有缺失值的行（用于分类的关键列）
# ============================================================================
initial_rows = df_clean.shape[0]
# 只保留Q25、Q26、Q27、Q28都有值的行
df_clean = df_clean.dropna(subset=['Q25', 'Q26', 'Q27', 'Q28'])
df_clean = df_clean.reset_index(drop=True)
deleted_rows = initial_rows - df_clean.shape[0]

print("\n" + "=" * 80)
print("5. 删除Q25-Q28列有缺失值的行（分类关键列）")
print("=" * 80)
print(f"原始行数: {initial_rows}")
print(f"删除行数: {deleted_rows}")
print(f"保留行数: {df_clean.shape[0]}")

# ============================================================================
# 6. 缺失值统计
# ============================================================================
print("\n" + "=" * 80)
print("6. 清洗后缺失值统计")
print("=" * 80)
missing_data = df_clean.isnull().sum()
missing_percent = (missing_data / len(df_clean)) * 100
missing_df = pd.DataFrame({
    '缺失值个数': missing_data,
    '缺失率(%)': missing_percent
})
missing_high = missing_df[missing_df['缺失值个数'] > 0].sort_values('缺失值个数', ascending=False)
if len(missing_high) > 0:
    print(missing_high)
else:
    print("无缺失值")

# ============================================================================
# 8. 数据质量统计
# ============================================================================
print("\n" + "=" * 80)
print("7. 清洗后数据质量统计")
print("=" * 80)
print(f"总行数: {df_clean.shape[0]}")
print(f"总列数: {df_clean.shape[1]}")
# 排除Q4列（字符串）计算完整率
numeric_cols = [col for col in df_clean.columns if col != 'Q4']
df_numeric = df_clean[numeric_cols]
print(f"\n完整行数（无缺失值）: {df_numeric.dropna().shape[0]}")
print(f"完整率: {(df_numeric.dropna().shape[0] / df_numeric.shape[0] * 100):.2f}%")

# ============================================================================
# 9. 样本数据展示
# ============================================================================
print("\n" + "=" * 80)
print("8. 清洗后数据样本（前5行）")
print("=" * 80)
print(df_clean.head())

# ============================================================================
# 10. 问卷回答的基本统计
# ============================================================================
print("\n" + "=" * 80)
print("9. 问卷回答统计（数值列）")
print("=" * 80)
if len(question_columns) > 0:
    stats = df_clean[question_columns].describe()
    print(stats)

print("\n" + "=" * 80)
print("10. Q4列（多选题）的取值情况")
print("=" * 80)
print(f"Q4列非空值个数: {df_clean['Q4'].notna().sum()}")
print(f"Q4列示例值（前10个不同的取值）:")
print(df_clean['Q4'].unique()[:10])
output_path = "data/survey_data_cleaned.csv"
df_clean.to_csv(output_path, index=False)
print(f"\n清洗后的数据已保存到: {output_path}")

# 同时保存数据清洗报告
report_path = "data/data_cleaning_report.txt"
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("数据清洗报告\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("原始数据：Digital Job-Seeking Experience of CS Graduate Students_April 16, 2026_10.40.csv\n")
    f.write(f"原始行数：89行（含标题和元数据）\n\n")
    
    f.write("清洗步骤：\n")
    f.write("1. 删除了CSV文件中的元数据行\n")
    f.write("2. 删除了个人信息列（RecipientLastName, RecipientFirstName, RecipientEmail等）\n")
    f.write("3. 删除了IP地址列（隐私保护）\n")
    f.write("4. 转换了数据类型（日期、数字）\n")
    f.write("5. 处理了缺失值\n\n")
    
    f.write(f"清洗后数据：\n")
    f.write(f"- 行数：{df_clean.shape[0]}\n")
    f.write(f"- 列数：{df_clean.shape[1]}\n")
    f.write(f"- 完整行数（无缺失）：{df_clean.dropna().shape[0]}\n")
    f.write(f"- 完整率：{(df_clean.dropna().shape[0] / df_clean.shape[0] * 100):.2f}%\n\n")
    
    f.write("保留的主要列：\n")
    for col in df_clean.columns:
        f.write(f"- {col}\n")

print(f"清洗报告已保存到: {report_path}")

print("\n" + "=" * 80)
print("清洗完成！")
print("=" * 80)
