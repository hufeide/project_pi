import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import math
import ast
import numpy as np


score = pd.read_csv("/data/weidu_new/code_25/liankao/489/2191/39/1/20251212102333_22/48/39.csv")
score['image_name'] = score['image_name'].apply(lambda x: x.split('_')[0]).astype(int)
# score = score[(score['total_score_g1']-score['total_score_g2'])<8]
score.shape

# score["total_score"] = score["total_score_g1"] 
# score["content_score"] = score["content_score_g1"] 
# score["structure_score"] = score["structure_score_g1"] 
# score["language_score"] = score["language_score_g1"] 

# score["total_score"] = score["total_score_g2"] 
# score["content_score"] = score["content_score_g2"] 
# score["structure_score"] = score["structure_score_g2"] 
# score["language_score"] = score["language_score_g2"] 

# score["total_score"] = (score["total_score_g1"] + score["total_score_g2"] )/2
score["content_score"] = (score["content_score_g1"] + score["content_score_g2"] )/2
score["structure_score"] = (score["structure_score_g1"] + score["structure_score_g2"] )/2
score["language_score"] = (score["language_score_g1"] + score["language_score_g2"] )/2



score_online = pd.read_excel("/data/weidu_new/code_25/liankao/480/2137/小题分(语文).xls",skiprows=2)
score_online = score_online.iloc[:, [0, -4, -3, -2, -1]]
score_online.columns = ['image_name',  'content_score', 'structure_score','language_score','total_score']
# score_online = score_online.loc[score_online[]]
df_raw = score.merge(score_online,on='image_name',how='left')
df_raw.head()

correlation_matrix = df_raw[['total_score_x', 'total_score_y']].corr()
pearson_corr_pandas = correlation_matrix.loc['total_score_x', 'total_score_y']



df = df_raw.copy()
df.columns

df['absdiff_total'] = (df['total_score_x'] - df['total_score_y'])
df['absdiff_content'] = (df['content_score_x'] - df['content_score_y'])
df['absdiff_structure'] = (df['structure_score_x'] - df['structure_score_y'])
df['absdiff_language'] = (df['language_score_x'] - df['language_score_y'])
dfout = df.loc[:,['image_name', 'total_score_g1','total_score_g2','total_score_x','total_score_y','absdiff_total']]
dfout.columns = ["图片名","AI评分总分-组1","AI评分总分-组2","AI评分平均","人工评分","差异"]
dfout["图片名"] = dfout["图片名"].astype(str)
dfout.to_excel("/data/weidu_new/code_25/liankao/480/2137/25/0/20251126161640_15/19/result_analysis.xlsx",index=False)
",".join(dfout.loc[dfout["差异"]< -15,"图片名"]+"_00_2_14.PNG") + \
"," + ",".join(dfout.loc[dfout["差异"]< -15,"图片名"]+"_00_2_15.PNG") + \
"," + ",".join(dfout.loc[dfout["差异"]< -15,"图片名"]+"_00_2_16.PNG")


",".join(dfout.loc[dfout["差异"]>15,"图片名"]+"_00_2_14.PNG") + \
"," + ",".join(dfout.loc[dfout["差异"]>15,"图片名"]+"_00_2_15.PNG") + \
"," + ",".join(dfout.loc[dfout["差异"]>15,"图片名"]+"_00_2_16.PNG")


df[abs(df['absdiff_total'])>15]

bins = [float('-inf'),-15,-10,-5,-2,0, 2, 5, 10, 15, float('inf')]
labels = ['<-15', '(-15,-10)', '(-10,-5)', '(-5,-2)', '-2-0','0-2', '2-5', '5-10', '10-15', '>15']

# Use pd.cut to create binned series
column1_ranges = pd.cut(df['absdiff_total'], bins=bins, labels=labels, right=False)
column2_ranges = pd.cut(df['absdiff_content'], bins=bins, labels=labels, right=False)
column3_ranges = pd.cut(df['absdiff_structure'], bins=bins, labels=labels, right=False)
column4_ranges = pd.cut(df['absdiff_language'], bins=bins, labels=labels, right=False)

df["total_ranges"]=column1_ranges
# df.to_csv("/data/weidu_new/code_25/liankao/479/2130/23/0/20251124161343_13/55/result_analysis.csv",index=False)
# Get the counts for each column
column1_counts = column1_ranges.value_counts().sort_index()
column2_counts = column2_ranges.value_counts().sort_index()
column3_counts = column3_ranges.value_counts().sort_index()
column4_counts = column4_ranges.value_counts().sort_index()

# --- Combine the results into one DataFrame ---
combined_counts = pd.DataFrame({
    'total_diff': column1_counts,
    'content_diff': column2_counts,
    'structure_diff': column3_counts,
    'language_diff': column4_counts
})

# Display the result
print(combined_counts)

# 设置 Matplotlib 的字体，以支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像时负号 '-' 显示为方块的问题

# 文件路径
# file_path = "/data/aixz/liankao_data_cls/final_result_combine_3.csv"
# 保存图片的路径
output_image_path = "/data/aixz/hxf/dfjg-math-scoring-first/hu/AI评分总分箱线图"+tihao+".png"

try:
    # 读取 CSV 文件
    # df = pd.read_csv(file_path)
    df = df.loc[:,["ai_scoring","person_total_score"]]
    # 重命名列，使其更具可读性
    df.columns = ['AI评分总分', '人工评分总分']
    # 检查 DataFrame 是否包含 'AI评分总分' 列
    if 'AI评分总分' in df.columns:
        # 绘制箱线图
        plt.figure(figsize=(12, 8))
        sns.boxplot(x='人工评分总分', y='AI评分总分', data=df)

        # 添加标题和标签
        plt.title('AI评分总分箱线图（按人工评分分组）', fontsize=18)
        plt.xlabel('人工评分总分', fontsize=14)
        plt.ylabel('AI评分总分', fontsize=14)

        # 调整 x 轴标签的角度，防止重叠
        plt.xticks(rotation=45, ha='right')
        
        # 优化布局，确保所有标签都可见
        plt.tight_layout()

        # 保存图片，而不是显示
        plt.savefig(output_image_path, dpi=300)
        plt.close()

        print(f"分组箱线图已成功保存为 '{output_image_path}'。")
    else:
        print("错误：CSV 文件中不包含 'AI评分总分' 列。")

except FileNotFoundError:
    print(f"错误：文件 '{file_path}' 不存在。请检查文件路径是否正确。")
except Exception as e:
    print(f"发生了一个错误：{e}")


df["分差"] = df["AI评分总分"] - df["人工评分总分"]
df["分差绝对值"] = df["分差"].abs()

# 按人工评分总分分组汇总
summary_df = (
    df.groupby("人工评分总分")
    .agg(
        AI均值=("AI评分总分", "mean"),
        AI标准差=("AI评分总分", "std"),
        n=("AI评分总分", "count"),
        分差均值=("分差", "mean"),
        分差绝对值1=("分差绝对值", lambda x: (x <= 1).sum()),
        分差绝对值2=("分差绝对值", lambda x: (x <= 2).sum()),
        分差绝对值3=("分差绝对值", lambda x: (x <= 3).sum()),
        分差绝对值5=("分差绝对值", lambda x: (x <= 5).sum())
    )
    .reset_index()
)

# 转换为百分比
summary_df["分差±1内(%)"] = (summary_df["分差绝对值1"] / summary_df["n"] * 100).round(1)
summary_df["分差±2内(%)"] = (summary_df["分差绝对值2"] / summary_df["n"] * 100).round(1)
summary_df["分差±3内(%)"] = (summary_df["分差绝对值3"] / summary_df["n"] * 100).round(1)
summary_df["分差±5内(%)"] = (summary_df["分差绝对值5"] / summary_df["n"] * 100).round(1)

# 删除数量列，只保留百分比（如果需要保留数量可以不删）
summary_df = summary_df.drop(columns=["分差绝对值1", "分差绝对值2", "分差绝对值3", "分差绝对值5"])

# 保留两位小数
summary_df = summary_df.round(2)

print(summary_df)

# 导出
summary_df.to_csv(f"/data/aixz/hxf/dfjg-math-scoring-first/hu/量化表_分差百分比"+tihao+".csv", index=False, encoding="utf-8-sig")


