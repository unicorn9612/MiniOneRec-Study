import pandas as pd
import ast
import matplotlib.pyplot as plt
import os

# 设置你的数据路径
base_dir = r"D:\Projects\MiniOneRec\data\Amazon"
dataset_name = "Industrial_and_Scientific_5_2016-10-2018-11.csv"

splits = ['train', 'valid', 'test']

for split in splits:
    file_path = os.path.join(base_dir, split, dataset_name)
    print(f"\n{'='*20} 正在审计 {split} 数据集 {'='*20}")
    
    # 1. 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"找不到文件: {file_path}")
        continue
        
    df = pd.read_csv(file_path)
    
    # 2. 行数和列数
    print(f"行数: {len(df)}, 列数: {len(df.columns)}")
    
    # 3. 列名和数据类型
    print(f"列名: {df.columns.tolist()}")
    
    # 4. 缺失值检查
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print(f"缺失值情况:\n{missing}")
    else:
        print("没有缺失值。")
        
    # 5. 用户和商品数量
    print(f"独立用户数量: {df['user_id'].nunique()}")
    print(f"目标商品数量: {df['item_id'].nunique()}")
    
    # 6. 历史交互长度分析
    # history_item_id 是字符串形式的列表，比如 "[1, 2, 3]"，我们需要把它转成真正的 List 才能算长度
    try:
        df['history_len'] = df['history_item_id'].apply(lambda x: len(ast.literal_eval(x)))
        print(f"历史长度均值: {df['history_len'].mean():.2f}")
        print(f"历史长度中位数: {df['history_len'].median()}")
        print(f"历史长度最大值: {df['history_len'].max()}")
        
        # 7. 检查是否包含 SID 列
        print(f"是否包含 history_item_sid 列: {'history_item_sid' in df.columns}")
        print(f"是否包含 item_sid 列: {'item_sid' in df.columns}")
        
        # 如果我们要画图（仅对 train 画）
        if split == 'train':
            plt.figure(figsize=(10, 6))
            plt.hist(df['history_len'], bins=50, color='skyblue', edgecolor='black')
            plt.title('History Length Distribution (Train)')
            plt.xlabel('History Length')
            plt.ylabel('Frequency')
            plt.savefig('history_length_distribution.png')
            print("已保存分布图到 history_length_distribution.png")
            
    except Exception as e:
        print(f"计算历史长度失败: {e}")

    # 8. 打印一条数据看看长啥样
    print("\n--- 抽取第一条数据 ---")
    for col in df.columns:
        val = df.iloc[0][col]
        # 截断太长的字符串方便查看
        if isinstance(val, str) and len(val) > 100:
            val = val[:100] + "..."
        print(f"{col}: {val}")