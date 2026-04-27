"""
产品智能（辅助）设计 - 新能源汽车完整分析流程
基于课程9步方法论，对210款中国新能源汽车数据集执行全流程分析

课程方法论闭环：
1. 数据收集与预处理
2. 关键指标识别与权重确定（随机森林、PCA、多元回归）
3. 客户偏好分类（LTB/STB/TTB/NCP）
4. 生成潜在设计空间（复制、交叉、变异）
5. 生成混合状态空间（筛选互为混合设计的潜在产品）
6. 计算相似度矩阵，划分产品辐射范围
7. 计算潜在设计的绝对销量 → 预期销量预测
8. 建立物理约束模型（模块划分 + 指标-模块映射）
9. 运用遗传算法进行产品组合优化

作者: 狗蛋
日期: 2026-04-27
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import warnings
import re
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============== 数据预处理辅助函数 ==============

def parse_range_value(val):
    """
    解析区间值，如 "10.98-13.98" 或 "420-510" 或 "48.0/57.6"
    返回平均值
    """
    if pd.isna(val) or val == '-' or val == '':
        return np.nan
    
    val_str = str(val).strip()
    
    # 处理范围格式: 10.98-13.98
    if '-' in val_str and '/' not in val_str:
        try:
            parts = val_str.split('-')
            if len(parts) == 2:
                return (float(parts[0]) + float(parts[1])) / 2
        except:
            pass
    
    # 处理多值格式: 48.0/57.6 或 48.0,57.6
    if '/' in val_str or ',' in val_str:
        try:
            parts = re.split(r'[/,]', val_str)
            nums = [float(p.strip()) for p in parts if p.strip()]
            if nums:
                return np.mean(nums)
        except:
            pass
    
    # 处理纯文本（如"纯电170"）
    try:
        # 提取数字
        nums = re.findall(r'\d+\.?\d*', val_str)
        if nums:
            return float(nums[0])
    except:
        pass
    
    return np.nan


def preprocess_dataframe(df):
    """
    预处理数据框，将区间值转换为数值
    """
    df_processed = df.copy()
    
    # 需要处理的列
    range_cols = ['售价区间(万元)', '续航里程CLTC(km)', '电池容量(kWh)', 
                  '电机总功率(kW)', '百公里加速(s)', '快充时间(min)',
                  '长(mm)', '宽(mm)', '高(mm)', '整备质量(kg)']
    
    for col in range_cols:
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].apply(parse_range_value)
    
    return df_processed


# ============== 模块1: 数据预处理 + 关键指标识别 ==============

def load_and_preprocess_data(file_path):
    """
    加载数据并进行预处理
    """
    print("=" * 60)
    print("模块1: 数据预处理 + 关键指标识别")
    print("=" * 60)
    
    # 读取Excel文件（注意header=2跳过前两行说明）
    xl = pd.ExcelFile(file_path)
    print(f"\n数据集包含 {len(xl.sheet_names)} 个Sheet: {xl.sheet_names}")
    
    # 读取主要数据表
    df_spec = pd.read_excel(file_path, sheet_name='车型技术规格', header=2)
    df_sales_2024 = pd.read_excel(file_path, sheet_name='2024年品牌销量排名', header=2)
    df_sales_2025 = pd.read_excel(file_path, sheet_name='2025年品牌销量数据', header=2)
    
    print(f"\n车型技术规格表: {df_spec.shape[0]} 行 × {df_spec.shape[1]} 列")
    print(f"2024年品牌销量: {df_sales_2024.shape[0]} 个品牌")
    print(f"2025年品牌销量: {df_sales_2025.shape[0]} 个品牌")
    
    # 预处理：将区间值转换为数值
    print("\n【数据预处理】")
    df_clean = preprocess_dataframe(df_spec)
    
    # 处理缺失值
    print(f"原始缺失值统计:")
    missing_cols = df_clean.isnull().sum()
    print(missing_cols[missing_cols > 0])
    
    # 数值型字段填充中位数
    numeric_cols = ['售价区间(万元)', '续航里程CLTC(km)', '电池容量(kWh)', '电机总功率(kW)', 
                    '百公里加速(s)', '快充时间(min)', '长(mm)', '宽(mm)', 
                    '高(mm)', '轴距(mm)', '整备质量(kg)', '安全气囊数']
    
    for col in numeric_cols:
        if col in df_clean.columns:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
    
    # 类别型字段填充众数
    categorical_cols = ['电池类型', '充电平台', '智能驾驶等级', '智能座舱芯片', '车身结构']
    for col in categorical_cols:
        if col in df_clean.columns:
            mode_val = df_clean[col].mode()
            fill_val = mode_val[0] if not mode_val.empty else '未知'
            df_clean[col] = df_clean[col].fillna(fill_val)
    
    print(f"\n预处理后缺失值: {df_clean.isnull().sum().sum()}")
    
    # 估算车型销量
    df_clean = estimate_sales(df_clean, df_sales_2024, df_sales_2025)
    
    return df_clean, df_sales_2024, df_sales_2025


def estimate_sales(df_spec, df_sales_2024, df_sales_2025):
    """
    估算每款车型的销量
    策略：根据品牌在数据集中的车型数量，按比例分配品牌销量
    """
    print("\n【销量估算】")
    
    # 统计每个品牌在数据集中的车型数量
    brand_counts = df_spec['品牌'].value_counts()
    
    # 合并2024和2025销量数据
    brand_col = '品牌/厂商' if '品牌/厂商' in df_sales_2024.columns else '品牌'
    sales_2024_col = '2024年销量(辆)' if '2024年销量(辆)' in df_sales_2024.columns else '2024年销量(万辆)'
    sales_2025_col = '2025年销量(辆)' if '2025年销量(辆)' in df_sales_2025.columns else '2025年销量(万辆)'
    
    df_sales = df_sales_2024[[brand_col, sales_2024_col]].copy()
    df_sales_2025_subset = df_sales_2025[[brand_col, sales_2025_col]].copy() if brand_col in df_sales_2025.columns else df_sales_2025.iloc[:, :2].copy()
    df_sales = df_sales.merge(df_sales_2025_subset, on=brand_col, how='left')
    df_sales[sales_2025_col] = df_sales[sales_2025_col].fillna(df_sales[sales_2024_col] * 1.1)
    
    # 统一列名为品牌
    df_sales.rename(columns={brand_col: '品牌'}, inplace=True)
    
    # 计算平均销量（转换为万辆）
    df_sales['平均销量(万辆)'] = (df_sales[sales_2024_col] + df_sales[sales_2025_col]) / 2 / 10000
    
    # 为每款车型分配销量
    df_spec['估算销量(辆)'] = 0
    
    for brand in df_spec['品牌'].unique():
        brand_data = df_sales[df_sales['品牌'] == brand]
        if len(brand_data) > 0:
            total_sales = brand_data['平均销量(万辆)'].values[0] * 10000  # 转换为辆
            model_count = brand_counts.get(brand, 1)
            avg_sales_per_model = total_sales / model_count
            df_spec.loc[df_spec['品牌'] == brand, '估算销量(辆)'] = avg_sales_per_model
    
    print(f"销量估算完成，平均销量: {df_spec['估算销量(辆)'].mean():.0f} 辆")
    print(f"销量范围: {df_spec['估算销量(辆)'].min():.0f} - {df_spec['估算销量(辆)'].max():.0f} 辆")
    
    return df_spec


def identify_key_indicators(df):
    """
    关键指标识别：随机森林 + PCA
    """
    print("\n【关键指标识别】")
    
    # 选择数值型特征（使用实际的列名）
    feature_cols = ['售价区间(万元)', '续航里程CLTC(km)', '电池容量(kWh)', '电机总功率(kW)', 
                    '百公里加速(s)', '快充时间(min)', '长(mm)', '宽(mm)', 
                    '高(mm)', '轴距(mm)', '整备质量(kg)', '安全气囊数']
    
    # 过滤存在的列
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    # 准备数据
    X = df[feature_cols].copy()
    y = df['估算销量(辆)'].values
    
    # 处理异常值
    for col in feature_cols:
        X[col] = X[col].clip(lower=X[col].quantile(0.01), upper=X[col].quantile(0.99))
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 1. 随机森林特征重要性
    print("\n1. 随机森林特征重要性分析...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, y)
    
    feature_importance = pd.DataFrame({
        '特征': feature_cols,
        '重要性': rf.feature_importances_
    }).sort_values('重要性', ascending=False)
    
    print("\n特征重要性排序:")
    print(feature_importance.to_string(index=False))
    
    # 绘制特征重要性图
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance, x='重要性', y='特征', palette='viridis')
    plt.title('随机森林特征重要性分析', fontsize=14)
    plt.xlabel('重要性得分')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n特征重要性图已保存: feature_importance.png")
    
    # 2. PCA主成分分析
    print("\n2. PCA主成分分析...")
    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)
    
    # 解释方差比
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    print(f"\n前5个主成分解释方差比:")
    for i in range(min(5, len(explained_variance_ratio))):
        print(f"  PC{i+1}: {explained_variance_ratio[i]:.3f} (累计: {cumulative_variance[i]:.3f})")
    
    # 绘制PCA解释方差图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 解释方差比
    axes[0].bar(range(1, len(explained_variance_ratio)+1), explained_variance_ratio, alpha=0.7)
    axes[0].plot(range(1, len(cumulative_variance)+1), cumulative_variance, 'ro-')
    axes[0].axhline(y=0.8, color='g', linestyle='--', label='80%阈值')
    axes[0].set_xlabel('主成分')
    axes[0].set_ylabel('解释方差比')
    axes[0].set_title('PCA解释方差分析')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 主成分散点图（按销量着色）
    scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.6)
    axes[1].set_xlabel(f'PC1 ({explained_variance_ratio[0]:.1%})')
    axes[1].set_ylabel(f'PC2 ({explained_variance_ratio[1]:.1%})')
    axes[1].set_title('PCA主成分散点图（按销量着色）')
    plt.colorbar(scatter, ax=axes[1], label='销量')
    
    plt.tight_layout()
    plt.savefig('pca_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("PCA分析图已保存: pca_analysis.png")
    
    # 3. 相关性分析
    print("\n3. 相关性分析...")
    corr_matrix = X.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, 
                fmt='.2f', square=True, linewidths=0.5)
    plt.title('特征相关性热力图', fontsize=14)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("相关性热力图已保存: correlation_heatmap.png")
    
    # 选择关键指标（随机森林重要性前8 + 去除高度相关的）
    top_features = feature_importance.head(8)['特征'].tolist()
    
    # 去除高度相关的特征（相关系数>0.85）
    key_indicators = []
    for feat in top_features:
        if not key_indicators:
            key_indicators.append(feat)
        else:
            # 检查与已选特征的相关性
            correlations = [abs(corr_matrix.loc[feat, selected]) for selected in key_indicators]
            if max(correlations) < 0.85:
                key_indicators.append(feat)
    
    print(f"\n筛选后的关键指标 ({len(key_indicators)}个):")
    for i, indicator in enumerate(key_indicators, 1):
        importance = feature_importance[feature_importance['特征']==indicator]['重要性'].values[0]
        print(f"  {i}. {indicator} (重要性: {importance:.3f})")
    
    return key_indicators, feature_importance, X_scaled, scaler


# ============== 模块2: 偏好分类 + 潜在设计空间生成 ==============

def classify_customer_preferences(df, key_indicators):
    """
    客户偏好分类：LTB(低技术偏好)、STB(标准偏好)、TTB(高技术偏好)、NCP(非客户)
    基于K-Means聚类实现
    """
    print("\n" + "=" * 60)
    print("模块2: 偏好分类 + 潜在设计空间生成")
    print("=" * 60)
    
    print("\n【客户偏好分类】")
    
    # 使用关键指标进行聚类
    X = df[key_indicators].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-Means聚类（4类对应4种偏好）
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # 分析每个簇的特征
    df['偏好类别'] = clusters
    
    # 根据簇的中心特征命名
    cluster_centers = pd.DataFrame(kmeans.cluster_centers_, columns=key_indicators)
    cluster_stats = df.groupby('偏好类别')[key_indicators + ['估算销量(辆)']].mean()
    
    print("\n各偏好类别的平均特征:")
    print(cluster_stats.round(2))
    
    # 根据技术水平和价格进行命名
    # 通常：高续航+高功率+高价格 = TTB，低续航+低功率+低价格 = LTB
    preference_names = {}
    for cluster_id in range(4):
        center = cluster_centers.iloc[cluster_id]
        # 简化：基于续航和售价判断
        endurance_score = (center['续航里程CLTC(km)'] - cluster_centers['续航里程CLTC(km)'].min()) / \
                     (cluster_centers['续航里程CLTC(km)'].max() - cluster_centers['续航里程CLTC(km)'].min() + 1e-6)
        price_score = (center['售价区间(万元)'] - cluster_centers['售价区间(万元)'].min()) / \
                     (cluster_centers['售价区间(万元)'].max() - cluster_centers['售价区间(万元)'].min() + 1e-6)
        
        if endurance_score > 0.6 and price_score > 0.6:
            preference_names[cluster_id] = 'TTB(高技术偏好)'
        elif endurance_score < 0.4 and price_score < 0.4:
            preference_names[cluster_id] = 'LTB(低技术偏好)'
        elif 0.3 <= endurance_score <= 0.7 and 0.3 <= price_score <= 0.7:
            preference_names[cluster_id] = 'STB(标准偏好)'
        else:
            preference_names[cluster_id] = 'NCP(非核心客户)'
    
    df['偏好类别名称'] = df['偏好类别'].map(preference_names)
    
    print("\n偏好类别分布:")
    print(df['偏好类别名称'].value_counts())
    
    # 可视化偏好分类
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 散点图：续航 vs 售价，按偏好类别着色
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    for i, (cluster_id, name) in enumerate(preference_names.items()):
        cluster_data = df[df['偏好类别'] == cluster_id]
        axes[0].scatter(cluster_data['续航里程CLTC(km)'], cluster_data['售价区间(万元)'], 
                       c=colors[i], label=name, alpha=0.6, s=50)
    
    axes[0].set_xlabel('续航里程CLTC(km)')
    axes[0].set_ylabel('售价(万元)')
    axes[0].set_title('客户偏好分类（续航-价格空间）')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 饼图：各类别占比
    preference_counts = df['偏好类别名称'].value_counts()
    axes[1].pie(preference_counts.values, labels=preference_counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90)
    axes[1].set_title('客户偏好类别分布')
    
    plt.tight_layout()
    plt.savefig('customer_preferences.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n偏好分类图已保存: customer_preferences.png")
    
    return df, preference_names


def generate_potential_design_space(df, key_indicators, n_designs=500):
    """
    生成潜在设计空间
    使用遗传算法思想：复制、交叉、变异
    """
    print("\n【生成潜在设计空间】")
    
    # 获取现有产品的指标范围
    design_space = {}
    for col in key_indicators:
        design_space[col] = {
            'min': df[col].min(),
            'max': df[col].max(),
            'mean': df[col].mean(),
            'std': df[col].std()
        }
    
    print(f"\n关键指标范围:")
    for col, stats in design_space.items():
        print(f"  {col}: {stats['min']:.1f} - {stats['max']:.1f}")
    
    # 生成潜在设计
    np.random.seed(42)
    potential_designs = []
    
    # 1. 复制：基于现有产品的小扰动
    n_copy = n_designs // 3
    for _ in range(n_copy):
        # 随机选择一个现有产品
        idx = np.random.randint(0, len(df))
        base_design = df.iloc[idx][key_indicators].values
        # 添加小扰动（变异）
        noise = np.random.normal(0, 0.05, len(key_indicators))
        new_design = base_design * (1 + noise)
        potential_designs.append(new_design)
    
    # 2. 交叉：两个现有产品的组合
    n_crossover = n_designs // 3
    for _ in range(n_crossover):
        idx1, idx2 = np.random.choice(len(df), 2, replace=False)
        parent1 = df.iloc[idx1][key_indicators].values
        parent2 = df.iloc[idx2][key_indicators].values
        # 随机交叉点
        crossover_point = np.random.randint(1, len(key_indicators))
        new_design = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
        potential_designs.append(new_design)
    
    # 3. 变异：在范围内随机生成
    n_mutation = n_designs - n_copy - n_crossover
    for _ in range(n_mutation):
        new_design = []
        for col in key_indicators:
            # 在范围内随机采样，偏向均值
            val = np.random.normal(design_space[col]['mean'], design_space[col]['std'])
            val = np.clip(val, design_space[col]['min'], design_space[col]['max'])
            new_design.append(val)
        potential_designs.append(new_design)
    
    # 转换为DataFrame
    df_potential = pd.DataFrame(potential_designs, columns=key_indicators)
    df_potential['设计ID'] = range(len(df_potential))
    df_potential['来源'] = ['复制']*n_copy + ['交叉']*n_crossover + ['变异']*n_mutation
    
    print(f"\n生成潜在设计空间: {len(df_potential)} 个设计方案")
    print(f"  - 复制: {n_copy}")
    print(f"  - 交叉: {n_crossover}")
    print(f"  - 变异: {n_mutation}")
    
    # 可视化潜在设计空间
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 现有产品 vs 潜在设计
    axes[0].scatter(df['续航里程CLTC(km)'], df['售价区间(万元)'], c='blue', alpha=0.6, s=30, label='现有产品')
    axes[0].scatter(df_potential['续航里程CLTC(km)'], df_potential['售价区间(万元)'], c='red', alpha=0.3, s=10, label='潜在设计')
    axes[0].set_xlabel('续航里程CLTC(km)')
    axes[0].set_ylabel('售价(万元)')
    axes[0].set_title('潜在设计空间（续航-价格）')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 设计来源分布
    source_counts = df_potential['来源'].value_counts()
    axes[1].bar(source_counts.index, source_counts.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[1].set_xlabel('设计来源')
    axes[1].set_ylabel('数量')
    axes[1].set_title('潜在设计来源分布')
    
    plt.tight_layout()
    plt.savefig('potential_design_space.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("潜在设计空间图已保存: potential_design_space.png")
    
    return df_potential, design_space


def generate_mixed_state_space(df_existing, df_potential, key_indicators):
    """
    生成混合状态空间：筛选互为混合设计的潜在产品
    混合设计：与现有产品相似度适中（0.3-0.7）的潜在设计
    """
    print("\n【生成混合状态空间】")
    
    # 计算潜在设计与现有产品的相似度
    X_existing = df_existing[key_indicators].values
    X_potential = df_potential[key_indicators].values
    
    # 标准化
    scaler = StandardScaler()
    X_existing_scaled = scaler.fit_transform(X_existing)
    X_potential_scaled = scaler.transform(X_potential)
    
    # 计算欧氏距离
    distances = cdist(X_potential_scaled, X_existing_scaled, metric='euclidean')
    
    # 转换为相似度（距离越小越相似）
    max_dist = distances.max()
    similarity_matrix = 1 - distances / max_dist
    
    # 筛选混合设计：与至少一个现有产品相似度在0.3-0.7之间
    mixed_designs = []
    for i in range(len(df_potential)):
        max_sim = similarity_matrix[i].max()
        if 0.3 <= max_sim <= 0.7:
            mixed_designs.append(i)
    
    df_mixed = df_potential.iloc[mixed_designs].copy()
    df_mixed['最大相似度'] = similarity_matrix[mixed_designs].max(axis=1)
    
    print(f"混合状态空间: {len(df_mixed)} 个混合设计")
    print(f"  筛选条件: 与现有产品相似度 0.3-0.7")
    print(f"  相似度范围: {df_mixed['最大相似度'].min():.3f} - {df_mixed['最大相似度'].max():.3f}")
    
    return df_mixed, similarity_matrix


# ============== 模块3: 相似度矩阵 + 辐射范围 + 销量预测 ==============

def calculate_similarity_and_radiation(df_existing, df_mixed, key_indicators):
    """
    计算相似度矩阵，划分产品辐射范围
    """
    print("\n" + "=" * 60)
    print("模块3: 相似度矩阵 + 辐射范围划分 + 销量预测")
    print("=" * 60)
    
    print("\n【计算相似度矩阵】")
    
    # 合并现有产品和混合设计
    df_all = pd.concat([df_existing[key_indicators], df_mixed[key_indicators]], ignore_index=True)
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_all)
    
    # 计算相似度矩阵
    n_existing = len(df_existing)
    n_mixed = len(df_mixed)
    
    # 只计算混合设计与现有产品之间的相似度
    X_existing = X_scaled[:n_existing]
    X_mixed = X_scaled[n_existing:]
    
    # 欧氏距离转相似度
    distances = cdist(X_mixed, X_existing, metric='euclidean')
    max_dist = distances.max()
    similarity_matrix = 1 - distances / (max_dist + 1e-6)
    
    print(f"相似度矩阵: {similarity_matrix.shape}")
    print(f"  行: {n_mixed} 个混合设计")
    print(f"  列: {n_existing} 个现有产品")
    
    # 可视化相似度矩阵（采样显示）
    plt.figure(figsize=(12, 8))
    sample_size = min(50, n_mixed)
    sample_indices = np.random.choice(n_mixed, sample_size, replace=False)
    sns.heatmap(similarity_matrix[sample_indices, :], cmap='YlOrRd', 
                xticklabels=False, yticklabels=False, cbar_kws={'label': '相似度'})
    plt.title(f'相似度矩阵热力图（{sample_size}个混合设计样本）', fontsize=14)
    plt.xlabel('现有产品')
    plt.ylabel('混合设计')
    plt.tight_layout()
    plt.savefig('similarity_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("相似度矩阵图已保存: similarity_matrix.png")
    
    return similarity_matrix, X_scaled, scaler


def divide_radiation_range(df_existing, df_mixed, similarity_matrix, key_indicators):
    """
    划分产品辐射范围
    每个混合设计归属于与其最相似的现有产品
    """
    print("\n【划分产品辐射范围】")
    
    # 为每个混合设计找到最相似的现有产品
    max_sim_indices = similarity_matrix.argmax(axis=1)
    max_similarities = similarity_matrix.max(axis=1)
    
    df_mixed = df_mixed.copy()
    df_mixed['最相似产品索引'] = max_sim_indices
    df_mixed['最相似产品'] = df_existing.iloc[max_sim_indices]['车型'].values
    df_mixed['相似度'] = max_similarities
    
    # 统计每个现有产品的辐射范围
    radiation_stats = df_mixed.groupby('最相似产品索引').agg({
        '设计ID': 'count',
        '相似度': 'mean'
    }).rename(columns={'设计ID': '辐射设计数', '相似度': '平均相似度'})
    
    radiation_stats['产品名称'] = df_existing.iloc[radiation_stats.index]['车型'].values
    radiation_stats['产品销量'] = df_existing.iloc[radiation_stats.index]['估算销量(辆)'].values
    
    print(f"\n辐射范围统计（前10名）:")
    print(radiation_stats.sort_values('辐射设计数', ascending=False).head(10).to_string())
    
    # 可视化辐射范围
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 辐射设计数分布
    top10 = radiation_stats.sort_values('辐射设计数', ascending=False).head(10)
    axes[0].barh(range(len(top10)), top10['辐射设计数'], color='steelblue')
    axes[0].set_yticks(range(len(top10)))
    axes[0].set_yticklabels(top10['产品名称'], fontsize=9)
    axes[0].set_xlabel('辐射设计数')
    axes[0].set_title('产品辐射范围TOP10')
    axes[0].invert_yaxis()
    
    # 相似度分布
    axes[1].hist(df_mixed['相似度'], bins=30, color='coral', alpha=0.7, edgecolor='black')
    axes[1].axvline(df_mixed['相似度'].mean(), color='red', linestyle='--', 
                   label=f'均值: {df_mixed["相似度"].mean():.3f}')
    axes[1].set_xlabel('相似度')
    axes[1].set_ylabel('设计数量')
    axes[1].set_title('混合设计与现有产品相似度分布')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('radiation_range.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("辐射范围图已保存: radiation_range.png")
    
    return df_mixed, radiation_stats


def predict_sales(df_existing, df_mixed, similarity_matrix, radiation_stats):
    """
    预测潜在设计的预期销量
    基于辐射范围内现有产品的销量加权
    """
    print("\n【销量预测】")
    
    # 计算每个混合设计的绝对销量
    # 公式：绝对销量 = Σ(相似度_i × 产品i销量) / Σ(相似度_i)
    
    absolute_sales = []
    for i in range(len(df_mixed)):
        sim_weights = similarity_matrix[i]
        weighted_sales = np.sum(sim_weights * df_existing['估算销量(辆)'].values)
        total_weight = np.sum(sim_weights)
        abs_sales = weighted_sales / total_weight if total_weight > 0 else 0
        absolute_sales.append(abs_sales)
    
    df_mixed = df_mixed.copy()
    df_mixed['绝对销量'] = absolute_sales
    
    # 预期销量 = 绝对销量 × 相似度调整因子
    # 相似度越高，越可能替代现有产品，预期销量越高
    df_mixed['预期销量'] = df_mixed['绝对销量'] * (0.5 + 0.5 * df_mixed['相似度'])
    
    print(f"\n销量预测结果:")
    print(f"  绝对销量范围: {df_mixed['绝对销量'].min():.0f} - {df_mixed['绝对销量'].max():.0f} 辆")
    print(f"  预期销量范围: {df_mixed['预期销量'].min():.0f} - {df_mixed['预期销量'].max():.0f} 辆")
    print(f"  平均预期销量: {df_mixed['预期销量'].mean():.0f} 辆")
    
    # 可视化销量预测
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 绝对销量分布
    axes[0].hist(df_mixed['绝对销量'], bins=30, color='skyblue', alpha=0.7, edgecolor='black')
    axes[0].axvline(df_mixed['绝对销量'].mean(), color='red', linestyle='--',
                   label=f'均值: {df_mixed["绝对销量"].mean():.0f}')
    axes[0].set_xlabel('绝对销量(辆)')
    axes[0].set_ylabel('设计数量')
    axes[0].set_title('混合设计绝对销量分布')
    axes[0].legend()
    
    # 预期销量 vs 相似度
    scatter = axes[1].scatter(df_mixed['相似度'], df_mixed['预期销量'], 
                             c=df_mixed['预期销量'], cmap='viridis', alpha=0.6)
    axes[1].set_xlabel('与最相似产品的相似度')
    axes[1].set_ylabel('预期销量(辆)')
    axes[1].set_title('预期销量与相似度关系')
    plt.colorbar(scatter, ax=axes[1], label='预期销量')
    
    plt.tight_layout()
    plt.savefig('sales_prediction.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("销量预测图已保存: sales_prediction.png")
    
    return df_mixed


# ============== 模块4: 模块约束建模 ==============

def build_module_constraints(df, key_indicators):
    """
    建立模块约束模型
    参考课程11模块划分方案
    """
    print("\n" + "=" * 60)
    print("模块4: 模块约束建模")
    print("=" * 60)
    
    print("\n【模块划分方案】")
    
    # 11模块划分（基于课程案例）
    modules = {
        '能源模块': ['电池容量(kWh)', '电池类型'],
        '电驱模块': ['电机总功率(kW)', '驱动方式'],
        '车身模块': ['长(mm)', '宽(mm)', '高(mm)', '轴距(mm)', '整备质量(kg)', '车身结构', '车型级别'],
        '制动模块': [],  # 数据中无直接字段
        '转向模块': [],  # 数据中无直接字段
        '悬挂模块': [],  # 数据中无直接字段
        '传动模块': ['驱动方式'],
        '安全电气模块': ['安全气囊数'],
        '智能电气模块': ['智能驾驶等级', '智能座舱芯片'],
        '发动机模块': ['动力类型'],  # 纯电/插混/增程
        '车载电气模块': ['充电平台', '快充时间(min)']
    }
    
    # 根据实际数据调整模块-指标映射
    available_modules = {}
    for module_name, module_indicators in modules.items():
        available_indicators = [ind for ind in module_indicators if ind in df.columns]
        if available_indicators:
            available_modules[module_name] = available_indicators
    
    print(f"\n可用模块 ({len(available_modules)}个):")
    for module_name, indicators in available_modules.items():
        print(f"  {module_name}: {indicators}")
    
    # 构建模块约束矩阵
    module_constraint_matrix = pd.DataFrame(index=key_indicators, columns=available_modules.keys())
    
    for module_name, module_indicators in available_modules.items():
        for indicator in key_indicators:
            if indicator in module_indicators:
                module_constraint_matrix.loc[indicator, module_name] = 1
            else:
                module_constraint_matrix.loc[indicator, module_name] = 0
    
    module_constraint_matrix = module_constraint_matrix.fillna(0).astype(int)
    
    print("\n模块约束矩阵:")
    print(module_constraint_matrix)
    
    # 可视化模块约束
    plt.figure(figsize=(10, 8))
    sns.heatmap(module_constraint_matrix, annot=True, cmap='Blues', 
                cbar_kws={'label': '约束关系'}, linewidths=0.5)
    plt.title('指标-模块约束矩阵', fontsize=14)
    plt.xlabel('模块')
    plt.ylabel('关键指标')
    plt.tight_layout()
    plt.savefig('module_constraints.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("模块约束图已保存: module_constraints.png")
    
    # 物理约束方程（简化版）
    print("\n【物理约束方程】")
    print("1. 重量约束: 整备质量 = f(电池容量, 车身尺寸)")
    print("2. 续航约束: 续航 = f(电池容量, 整备质量, 电机功率)")
    print("3. 价格约束: 售价 = f(电池容量, 智驾等级, 电机功率, 品牌溢价)")
    print("4. 空间约束: 轴距与车身长度正相关")
    
    return available_modules, module_constraint_matrix


# ============== 模块5: 遗传算法优化 ==============

def genetic_algorithm_optimization(df_mixed, key_indicators, n_subproducts=5, 
                                   population_size=50, generations=100):
    """
    遗传算法优化：寻找最优子产品组合
    
    目标：最大化组合的预期销量总和，同时保证产品差异化
    """
    print("\n" + "=" * 60)
    print("模块5: 遗传算法优化")
    print("=" * 60)
    
    print(f"\n【遗传算法参数】")
    print(f"  种群大小: {population_size}")
    print(f"  迭代次数: {generations}")
    print(f"  子产品数量: {n_subproducts}")
    print(f"  交叉概率: 0.8")
    print(f"  变异概率: 0.01")
    
    # 准备数据
    n_designs = len(df_mixed)
    
    # 适应度函数：最大化预期销量 + 产品差异化奖励
    def fitness(chromosome):
        """
        适应度函数
        chromosome: 选中的设计索引列表
        """
        selected_designs = df_mixed.iloc[chromosome]
        
        # 基础适应度：预期销量总和
        base_fitness = selected_designs['预期销量'].sum()
        
        # 差异化奖励：产品间距离越大越好
        if len(chromosome) > 1:
            X = selected_designs[key_indicators].values
            distances = pdist(X, metric='euclidean')
            diversity_bonus = distances.mean() * 1000  # 缩放因子
        else:
            diversity_bonus = 0
        
        return base_fitness + diversity_bonus
    
    # 初始化种群
    np.random.seed(42)
    population = []
    for _ in range(population_size):
        # 随机选择n_subproducts个不同的设计
        chromosome = np.random.choice(n_designs, n_subproducts, replace=False).tolist()
        population.append(chromosome)
    
    # 遗传算法主循环
    best_fitness_history = []
    avg_fitness_history = []
    
    for generation in range(generations):
        # 计算适应度
        fitness_scores = [fitness(chrom) for chrom in population]
        
        # 记录历史
        best_fitness = max(fitness_scores)
        avg_fitness = np.mean(fitness_scores)
        best_fitness_history.append(best_fitness)
        avg_fitness_history.append(avg_fitness)
        
        if generation % 20 == 0:
            print(f"  第{generation}代: 最优适应度={best_fitness:.0f}, 平均适应度={avg_fitness:.0f}")
        
        # 选择（轮盘赌）
        total_fitness = sum(fitness_scores)
        if total_fitness == 0:
            probabilities = [1/len(fitness_scores)] * len(fitness_scores)
        else:
            probabilities = [f/total_fitness for f in fitness_scores]
        
        # 生成新一代
        new_population = []
        
        # 保留最优个体（精英保留）
        best_idx = fitness_scores.index(best_fitness)
        new_population.append(population[best_idx])
        
        while len(new_population) < population_size:
            # 选择父代
            parent1_idx = np.random.choice(len(population), p=probabilities)
            parent2_idx = np.random.choice(len(population), p=probabilities)
            parent1 = population[parent1_idx]
            parent2 = population[parent2_idx]
            
            # 交叉
            if np.random.random() < 0.8:
                # 均匀交叉：从两个父代中随机选择
                child = []
                available_from_p1 = set(parent1)
                available_from_p2 = set(parent2)
                
                for i in range(n_subproducts):
                    if np.random.random() < 0.5 and available_from_p1:
                        choice = np.random.choice(list(available_from_p1))
                        child.append(choice)
                        available_from_p1.remove(choice)
                    elif available_from_p2:
                        choice = np.random.choice(list(available_from_p2))
                        child.append(choice)
                        available_from_p2.remove(choice)
                    else:
                        # 随机补充
                        remaining = set(range(n_designs)) - set(child)
                        if remaining:
                            child.append(np.random.choice(list(remaining)))
                
                # 确保长度正确
                while len(child) < n_subproducts:
                    remaining = set(range(n_designs)) - set(child)
                    if remaining:
                        child.append(np.random.choice(list(remaining)))
                
                child = child[:n_subproducts]
            else:
                child = parent1.copy()
            
            # 变异
            if np.random.random() < 0.01:
                # 随机替换一个基因
                mutate_idx = np.random.randint(n_subproducts)
                remaining = set(range(n_designs)) - set(child)
                if remaining:
                    child[mutate_idx] = np.random.choice(list(remaining))
            
            # 去重
            child = list(dict.fromkeys(child))
            while len(child) < n_subproducts:
                remaining = set(range(n_designs)) - set(child)
                if remaining:
                    child.append(np.random.choice(list(remaining)))
            
            new_population.append(child[:n_subproducts])
        
        population = new_population
    
    # 获取最优解
    final_fitness = [fitness(chrom) for chrom in population]
    best_idx = final_fitness.index(max(final_fitness))
    best_solution = population[best_idx]
    
    print(f"\n【优化结果】")
    print(f"  最优适应度: {max(final_fitness):.0f}")
    
    # 可视化收敛过程
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(best_fitness_history, label='最优适应度', linewidth=2)
    plt.plot(avg_fitness_history, label='平均适应度', linewidth=2, alpha=0.7)
    plt.xlabel('迭代次数')
    plt.ylabel('适应度')
    plt.title('遗传算法收敛曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 最优解的特征
    best_designs = df_mixed.iloc[best_solution]
    plt.subplot(1, 2, 2)
    plt.scatter(df_mixed['续航里程CLTC(km)'], df_mixed['售价区间(万元)'], 
               c='lightgray', alpha=0.3, s=20, label='所有设计')
    plt.scatter(best_designs['续航里程CLTC(km)'], best_designs['售价区间(万元)'], 
               c='red', s=200, marker='*', label='最优子产品', edgecolors='black')
    plt.xlabel('续航里程CLTC(km)')
    plt.ylabel('售价(万元)')
    plt.title('最优子产品组合（续航-价格空间）')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('genetic_algorithm.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("遗传算法优化图已保存: genetic_algorithm.png")
    
    return best_solution, best_designs, best_fitness_history


def sensitivity_analysis(df_mixed, key_indicators, n_subproducts_list=[3, 4, 5, 6, 7]):
    """
    敏感度分析：不同子产品数量下的最优解
    """
    print("\n【敏感度分析】")
    
    results = []
    for n in n_subproducts_list:
        print(f"\n  测试子产品数量: {n}")
        solution, designs, history = genetic_algorithm_optimization(
            df_mixed, key_indicators, n_subproducts=n,
            population_size=50, generations=50  # 减少迭代次数加速
        )
        total_sales = designs['预期销量'].sum()
        results.append({
            '子产品数量': n,
            '总预期销量': total_sales,
            '平均预期销量': total_sales / n,
            '最优解': solution
        })
        print(f"    总预期销量: {total_sales:.0f} 辆")
    
    df_results = pd.DataFrame(results)
    
    # 可视化敏感度分析
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(df_results['子产品数量'], df_results['总预期销量'], 'bo-', linewidth=2, markersize=8)
    axes[0].set_xlabel('子产品数量')
    axes[0].set_ylabel('总预期销量(辆)')
    axes[0].set_title('子产品数量 vs 总预期销量')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(df_results['子产品数量'], df_results['平均预期销量'], 'ro-', linewidth=2, markersize=8)
    axes[1].set_xlabel('子产品数量')
    axes[1].set_ylabel('平均预期销量(辆)')
    axes[1].set_title('子产品数量 vs 平均预期销量')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sensitivity_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n敏感度分析图已保存: sensitivity_analysis.png")
    
    return df_results


# ============== 主函数 ==============

def main():
    """
    主函数：执行完整分析流程
    """
    print("\n" + "=" * 70)
    print("  产品智能（辅助）设计 - 新能源汽车完整分析流程")
    print("=" * 70)
    
    # 数据文件路径
    file_path = '中国电动汽车综合数据集.xlsx'
    
    # 模块1: 数据预处理 + 关键指标识别
    df, df_sales_2024, df_sales_2025 = load_and_preprocess_data(file_path)
    key_indicators, feature_importance, X_scaled, scaler = identify_key_indicators(df)
    
    # 模块2: 偏好分类 + 潜在设计空间
    df, preference_names = classify_customer_preferences(df, key_indicators)
    df_potential, design_space = generate_potential_design_space(df, key_indicators, n_designs=500)
    df_mixed, similarity_matrix_mixed = generate_mixed_state_space(df, df_potential, key_indicators)
    
    # 模块3: 相似度矩阵 + 辐射范围 + 销量预测
    similarity_matrix, X_all_scaled, all_scaler = calculate_similarity_and_radiation(
        df, df_mixed, key_indicators)
    df_mixed, radiation_stats = divide_radiation_range(df, df_mixed, similarity_matrix, key_indicators)
    df_mixed = predict_sales(df, df_mixed, similarity_matrix, radiation_stats)
    
    # 模块4: 模块约束建模
    available_modules, module_constraint_matrix = build_module_constraints(df, key_indicators)
    
    # 模块5: 遗传算法优化
    best_solution, best_designs, fitness_history = genetic_algorithm_optimization(
        df_mixed, key_indicators, n_subproducts=5, population_size=50, generations=100)
    
    # 敏感度分析
    sensitivity_results = sensitivity_analysis(df_mixed, key_indicators)
    
    # 输出最优子产品组合详情
    print("\n" + "=" * 70)
    print("  最优子产品组合详情")
    print("=" * 70)
    
    best_designs_display = best_designs[key_indicators + ['预期销量', '相似度']].copy()
    best_designs_display['排名'] = range(1, len(best_designs_display) + 1)
    print("\n")
    print(best_designs_display.to_string())
    
    # 保存结果
    print("\n" + "=" * 70)
    print("  结果保存")
    print("=" * 70)
    
    # 保存最优子产品组合
    best_designs_display.to_csv('optimal_subproducts.csv', index=False, encoding='utf-8-sig')
    print("\n最优子产品组合已保存: optimal_subproducts.csv")
    
    # 保存完整混合设计数据
    df_mixed.to_csv('mixed_designs_with_predictions.csv', index=False, encoding='utf-8-sig')
    print("混合设计数据已保存: mixed_designs_with_predictions.csv")
    
    print("\n" + "=" * 70)
    print("  分析完成！")
    print("=" * 70)
    print("\n生成的图表文件:")
    print("  1. feature_importance.png - 特征重要性分析")
    print("  2. pca_analysis.png - PCA主成分分析")
    print("  3. correlation_heatmap.png - 特征相关性热力图")
    print("  4. customer_preferences.png - 客户偏好分类")
    print("  5. potential_design_space.png - 潜在设计空间")
    print("  6. similarity_matrix.png - 相似度矩阵")
    print("  7. radiation_range.png - 产品辐射范围")
    print("  8. sales_prediction.png - 销量预测")
    print("  9. module_constraints.png - 模块约束矩阵")
    print("  10. genetic_algorithm.png - 遗传算法优化")
    print("  11. sensitivity_analysis.png - 敏感度分析")
    print("\n生成的数据文件:")
    print("  - optimal_subproducts.csv - 最优子产品组合")
    print("  - mixed_designs_with_predictions.csv - 混合设计完整数据")


if __name__ == '__main__':
    main()
