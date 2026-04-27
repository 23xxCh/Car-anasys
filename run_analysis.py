"""
产品智能（辅助）设计 - 新能源汽车完整分析流程
基于课程9步方法论
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist, pdist
import warnings, re, os

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = r"e:\Show work\Car anasys"
FILE = "中国电动汽车综合数据集.xlsx"

# 原始列名（来自Excel header=2）
COL = {
    '序号': '序号',
    '品牌': '品牌',
    '子品牌': '子品牌',
    '车型': '车型',
    '车型版本': '车型版本',
    '车型级别': '级别',
    '动力类型': '动力类型',
    '驱动方式': '驱动方式',
    '售价': '售价区间(万元)',
    '续航': '续航里程CLTC(km)',
    '电池容量': '电池容量(kWh)',
    '电池类型': '电池类型',
    '电机功率': '电机总功率(kW)',
    '加速': '百公里加速(s)',
    '快充': '快充时间(min)',
    '充电平台': '充电平台',
    '长': '长(mm)',
    '宽': '宽(mm)',
    '高': '高(mm)',
    '轴距': '轴距(mm)',
    '整备质量': '整备质量(kg)',
    '智驾': '智能驾驶等级',
    '座舱芯片': '智能座舱芯片',
    '气囊': '安全气囊数',
    '车身结构': '车身结构',
}

# 反向映射：原始列名 -> 短名
RMAP = {v: k for k, v in COL.items()}


def short(df):
    """列名改为短名"""
    return df.rename(columns=RMAP)


def parse_range(val):
    if pd.isna(val) or str(val).strip() in ('-', '', '未知', '—', 'nan'):
        return np.nan
    s = str(val).strip()
    if '-' in s and '/' not in s:
        try:
            p = s.split('-')
            return (float(p[0]) + float(p[1])) / 2
        except:
            pass
    if '/' in s:
        try:
            p = re.split(r'[/,，]', s)
            nums = [float(x.strip()) for x in p if x.strip()]
            return np.mean(nums) if nums else np.nan
        except:
            pass
    try:
        return float(re.findall(r'[\d.]+', s)[0])
    except:
        return np.nan


def load_data():
    path = os.path.join(BASE, FILE)
    xl = pd.ExcelFile(path)

    # 车型技术规格
    df = pd.read_excel(path, sheet_name='车型技术规格', header=2)
    df = short(df)

    # 解析区间值
    range_cols = ['售价', '续航', '电池容量', '电机功率', '加速', '快充',
                  '长', '宽', '高', '轴距', '整备质量']
    for col in range_cols:
        if col in df.columns:
            df[col] = df[col].apply(parse_range)

    # 填充数值列
    for col in range_cols:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # 填充分类列
    cat_cols = ['电池类型', '充电平台', '智驾', '座舱芯片', '车身结构']
    for col in cat_cols:
        if col in df.columns:
            mode_v = df[col].mode()
            df[col] = df[col].fillna(mode_v[0] if not mode_v.empty else '未知')

    # 销量数据
    df24 = pd.read_excel(path, sheet_name='2024年品牌销量排名', header=2)
    df25 = pd.read_excel(path, sheet_name='2025年品牌销量数据', header=2)

    # 品牌列名可能不同
    brand_col_24 = df24.columns[1]
    sales_col_24 = df24.columns[2]
    brand_col_25 = df25.columns[1]
    sales_col_25 = df25.columns[2]

    # 统一列名
    df24 = df24.iloc[:, :3].copy()
    df24.columns = ['排名', '品牌', '销量2024']
    df25 = df25.iloc[:, :3].copy()
    df25.columns = ['排名', '品牌', '销量2025']

    # 处理销量单位
    if df24['销量2024'].dtype == object:
        df24['销量2024'] = pd.to_numeric(df24['销量2024'].astype(str).str.replace(',', ''), errors='coerce')
    if df25['销量2025'].dtype == object:
        df25['销量2025'] = pd.to_numeric(df25['销量2025'].astype(str).str.replace(',', ''), errors='coerce')

    sales = df24[['品牌', '销量2024']].merge(df25[['品牌', '销量2025']], on='品牌', how='left')
    sales['销量2025'] = sales['销量2025'].fillna(sales['销量2024'] * 1.1)
    sales['平均销量'] = (sales['销量2024'] + sales['销量2025']) / 2

    # 估算每款车型销量
    brand_counts = df['品牌'].value_counts()
    df['估算销量'] = 0.0
    for brand in df['品牌'].unique():
        bd = sales[sales['品牌'] == brand]
        if len(bd) > 0:
            total = bd['平均销量'].values[0]
            if pd.isna(total):
                total = 0
            n = brand_counts.get(brand, 1)
            df.loc[df['品牌'] == brand, '估算销量'] = total / n

    print(f"数据加载完成: {df.shape[0]} 款车型, {df.shape[1]} 列")
    print(f"估算销量: {df['估算销量'].min():.0f} - {df['估算销量'].max():.0f} 辆")
    return df, sales


def module1(df):
    print("\n" + "=" * 60)
    print("模块1: 关键指标识别")
    print("=" * 60)

    fc = ['售价', '续航', '电池容量', '电机功率', '加速', '快充',
           '长', '宽', '高', '轴距', '整备质量', '气囊']
    fc = [c for c in fc if c in df.columns]

    X = df[fc].copy()
    y = df['估算销量'].values

    # 填充 + 去极端值
    for col in fc:
        X[col] = X[col].fillna(X[col].median())
        lo, hi = X[col].quantile(0.01), X[col].quantile(0.99)
        X[col] = X[col].clip(lo, hi)

    # 标准化
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)

    # 1. 随机森林
    print("\n[1] 随机森林特征重要性...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(Xs, y)
    imp = pd.DataFrame({'特征': fc, '重要性': rf.feature_importances_})
    imp = imp.sort_values('重要性', ascending=False).reset_index(drop=True)
    print(imp.to_string(index=False))

    plt.figure(figsize=(10, 6))
    sns.barplot(data=imp, x='重要性', y='特征', palette='viridis')
    plt.title('随机森林特征重要性')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'feature_importance.png'), dpi=150)
    plt.close()

    # 2. PCA
    print("\n[2] PCA主成分分析...")
    pca = PCA()
    Xpca = pca.fit_transform(Xs)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    for i in range(min(5, len(evr))):
        print(f"  PC{i+1}: {evr[i]:.3f} (累计 {cum[i]:.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(range(1, len(evr)+1), evr, alpha=0.7)
    axes[0].plot(range(1, len(cum)+1), cum, 'ro-')
    axes[0].axhline(0.8, color='g', ls='--', label='80%')
    axes[0].set_xlabel('主成分')
    axes[0].set_ylabel('解释方差比')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    sc = axes[1].scatter(Xpca[:, 0], Xpca[:, 1], c=y, cmap='viridis', alpha=0.6, s=30)
    axes[1].set_xlabel(f'PC1 ({evr[0]:.1%})')
    axes[1].set_ylabel(f'PC2 ({evr[1]:.1%})')
    axes[1].set_title('PCA散点图')
    plt.colorbar(sc, ax=axes[1])
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'pca_analysis.png'), dpi=150)
    plt.close()

    # 3. 相关性热力图
    print("\n[3] 相关性分析...")
    corr = X.corr()
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, cmap='RdBu_r', center=0, fmt='.2f', square=True)
    plt.title('特征相关性热力图')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'correlation_heatmap.png'), dpi=150)
    plt.close()

    # 筛选关键指标
    top = imp.head(8)['特征'].tolist()
    key = []
    for feat in top:
        if not key:
            key.append(feat)
        else:
            corrs = [abs(corr.loc[feat, k]) for k in key]
            if max(corrs) < 0.85:
                key.append(feat)

    print(f"\n关键指标 ({len(key)}个): {key}")
    return key, Xs, scaler


def module2(df, key):
    print("\n" + "=" * 60)
    print("模块2: 客户偏好分类 + 潜在设计空间")
    print("=" * 60)

    # 偏好分类
    print("\n[1] K-Means 4类偏好分类...")
    Xk = df[key].copy()
    Xk = Xk.fillna(Xk.median())
    sc = StandardScaler()
    Xks = sc.fit_transform(Xk)
    Xks = np.nan_to_num(Xks, nan=0.0)

    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = km.fit_predict(Xks)
    df['偏好类别'] = labels

    centers = pd.DataFrame(km.cluster_centers_, columns=key)
    # 确保列名存在
    endurance_col = '续航' if '续航' in key else key[0]
    price_col = '售价' if '售价' in key else key[1] if len(key) > 1 else key[0]
    r_min, r_max = centers[endurance_col].min(), centers[endurance_col].max()
    p_min, p_max = centers[price_col].min(), centers[price_col].max()
    eps = 1e-6

    names = {}
    for i in range(4):
        c = centers.iloc[i]
        r_score = (c[endurance_col] - r_min) / (r_max - r_min + eps)
        p_score = (c[price_col] - p_min) / (p_max - p_min + eps)
        if r_score > 0.6 and p_score > 0.6:
            names[i] = 'TTB(高技术偏好)'
        elif r_score < 0.4 and p_score < 0.4:
            names[i] = 'LTB(低技术偏好)'
        elif 0.3 <= r_score <= 0.7 and 0.3 <= p_score <= 0.7:
            names[i] = 'STB(标准偏好)'
        else:
            names[i] = 'NCP(非核心客户)'

    df['偏好名称'] = df['偏好类别'].map(names)
    print("偏好分布:")
    print(df['偏好名称'].value_counts().to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    for i, (cid, name) in enumerate(names.items()):
        d = df[df['偏好类别'] == cid]
        axes[0].scatter(d['续航'], d['售价'], c=colors[i], label=name, alpha=0.6, s=50)
    axes[0].set_xlabel('续航(km)')
    axes[0].set_ylabel('售价(万元)')
    axes[0].set_title('客户偏好分类')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    cnt = df['偏好名称'].value_counts()
    axes[1].pie(cnt.values, labels=cnt.index, autopct='%1.1f%%',
                 colors=colors[:len(cnt)], startangle=90)
    axes[1].set_title('偏好类别占比')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'customer_preferences.png'), dpi=150)
    plt.close()
    print("  customer_preferences.png 已保存")

    # 潜在设计空间
    print("\n[2] 生成潜在设计空间...")
    n_total = 500
    n_copy = n_total // 3
    n_cross = n_total // 3
    n_mut = n_total - n_copy - n_cross

    np.random.seed(42)
    designs = []

    # 复制+扰动
    for _ in range(n_copy):
        base = df.iloc[np.random.randint(0, len(df))][key].values.astype(float)
        noise = np.random.normal(0, 0.05, len(key))
        designs.append(base * (1 + noise))

    # 交叉
    for _ in range(n_cross):
        i1, i2 = np.random.choice(len(df), 2, replace=False)
        p1 = df.iloc[i1][key].values.astype(float)
        p2 = df.iloc[i2][key].values.astype(float)
        cp = np.random.randint(1, len(key))
        designs.append(np.concatenate([p1[:cp], p2[cp:]]))

    # 变异
    for _ in range(n_mut):
        row = []
        for c in key:
            v = np.random.normal(df[c].mean(), df[c].std())
            v = np.clip(v, df[c].min(), df[c].max())
            row.append(v)
        designs.append(row)

    df_pot = pd.DataFrame(designs, columns=key)
    df_pot = df_pot.fillna(df_pot.median())
    df_pot['设计ID'] = range(len(df_pot))
    df_pot['来源'] = ['复制']*n_copy + ['交叉']*n_cross + ['变异']*n_mut

    print(f"  生成 {len(df_pot)} 个潜在设计")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # 使用实际存在的列名
    endurance_col = '续航' if '续航' in key else key[0]
    price_col = '售价' if '售价' in key else key[1] if len(key) > 1 else key[0]
    axes[0].scatter(df[endurance_col], df[price_col], c='blue', alpha=0.5, s=25, label='现有产品')
    axes[0].scatter(df_pot[endurance_col], df_pot[price_col], c='red', alpha=0.3, s=10, label='潜在设计')
    axes[0].set_xlabel('续航(km)')
    axes[0].set_ylabel('售价(万元)')
    axes[0].set_title('潜在设计空间')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].bar(['复制', '交叉', '变异'], [n_copy, n_cross, n_mut],
                 color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[1].set_ylabel('数量')
    axes[1].set_title('设计来源分布')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'potential_design_space.png'), dpi=150)
    plt.close()
    print("  potential_design_space.png 已保存")

    # 混合状态空间
    print("\n[3] 生成混合状态空间...")
    sc2 = StandardScaler()
    X_ex_clean = df[key].fillna(df[key].median())
    X_ex_s = sc2.fit_transform(X_ex_clean)
    X_pot_s = sc2.transform(df_pot[key])
    dist = cdist(X_pot_s, X_ex_s, metric='euclidean')
    dist = np.nan_to_num(dist, nan=0.0)
    max_d = dist.max()
    sim = 1 - dist / (max_d + 1e-6)

    mask = sim.max(axis=1) >= 0.3
    df_mixed = df_pot[mask].copy()
    df_mixed['最大相似度'] = sim[mask].max(axis=1)
    print(f"  混合设计: {len(df_mixed)} 个 (相似度>=0.3)")

    return df, df_pot, df_mixed


def module3(df, df_mixed, key):
    print("\n" + "=" * 60)
    print("模块3: 辐射范围划分 + 销量预测")
    print("=" * 60)

    sc = StandardScaler()
    X_ex_clean = df[key].fillna(df[key].median())
    X_mixed_clean = df_mixed[key].fillna(df_mixed[key].median())
    X_all = sc.fit_transform(pd.concat([X_ex_clean, X_mixed_clean], ignore_index=True))
    X_all = np.nan_to_num(X_all, nan=0.0)
    n_ex = len(df)
    X_e = X_all[:n_ex]
    X_m = X_all[n_ex:]
    dist = cdist(X_m, X_e, metric='euclidean')
    dist = np.nan_to_num(dist, nan=0.0)
    max_dist = dist.max() if dist.size > 0 else 1.0
    sim_mat = 1 - dist / (max_dist + 1e-6)

    print(f"\n相似度矩阵: {sim_mat.shape}")

    best_idx = sim_mat.argmax(axis=1)
    best_sim = sim_mat.max(axis=1)
    df_mixed = df_mixed.copy()
    df_mixed['最相似索引'] = best_idx
    df_mixed['相似度'] = best_sim
    df_mixed['最相似产品'] = df.iloc[best_idx]['车型'].values

    print("\n辐射范围 TOP10:")
    rad = df_mixed.groupby('最相似索引').agg(
        辐射数=('设计ID', 'count'),
        平均相似度=('相似度', 'mean')
    )
    rad['产品名称'] = df.iloc[rad.index]['车型'].values
    rad['产品销量'] = df.iloc[rad.index]['估算销量'].values
    print(rad.sort_values('辐射数', ascending=False).head(10).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    top10 = rad.sort_values('辐射数', ascending=False).head(10)
    if len(top10) > 0:
        y_pos = range(len(top10))
        axes[0].barh(y_pos, top10['辐射数'].values, color='steelblue')
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(top10['产品名称'].values, fontsize=8)
        axes[0].invert_yaxis()
    axes[0].set_xlabel('辐射设计数')
    axes[0].set_title('辐射范围 TOP10')

    axes[1].hist(df_mixed['相似度'], bins=30, color='coral', alpha=0.7, edgecolor='black')
    axes[1].axvline(df_mixed['相似度'].mean(), color='red', ls='--')
    axes[1].set_xlabel('相似度')
    axes[1].set_ylabel('设计数')
    axes[1].set_title('相似度分布')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'radiation_range.png'), dpi=150)
    plt.close()
    print("  radiation_range.png 已保存")

    # 销量预测
    print("\n销量预测...")
    abs_sales = []
    for i in range(len(df_mixed)):
        w = sim_mat[i]
        total_w = w.sum()
        abs_s = (w * df['估算销量'].values).sum() / total_w if total_w > 0 else 0
        abs_sales.append(abs_s)
    df_mixed['绝对销量'] = abs_sales
    df_mixed['预期销量'] = df_mixed['绝对销量'] * (0.5 + 0.5 * df_mixed['相似度'])

    print(f"  预期销量: {df_mixed['预期销量'].min():.0f} - {df_mixed['预期销量'].max():.0f} 辆")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].hist(df_mixed['绝对销量'], bins=30, color='skyblue', alpha=0.7, edgecolor='black')
    axes[0].axvline(df_mixed['绝对销量'].mean(), color='red', ls='--')
    axes[0].set_xlabel('绝对销量(辆)')
    axes[0].set_ylabel('设计数')
    axes[0].set_title('绝对销量分布')

    sc2 = axes[1].scatter(df_mixed['相似度'], df_mixed['预期销量'],
                           c=df_mixed['预期销量'], cmap='viridis', alpha=0.6, s=20)
    axes[1].set_xlabel('相似度')
    axes[1].set_ylabel('预期销量(辆)')
    axes[1].set_title('预期销量 vs 相似度')
    plt.colorbar(sc2, ax=axes[1])
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'sales_prediction.png'), dpi=150)
    plt.close()
    print("  sales_prediction.png 已保存")

    return df_mixed, sim_mat


def module4(df, key):
    print("\n" + "=" * 60)
    print("模块4: 模块约束建模")
    print("=" * 60)

    modules = {
        '能源模块': ['电池容量', '电池类型'],
        '电驱模块': ['电机功率', '驱动方式'],
        '车身模块': ['长', '宽', '高', '轴距', '整备质量', '车身结构', '级别'],
        '传动模块': ['驱动方式'],
        '安全电气': ['气囊'],
        '智能电气': ['智驾', '座舱芯片'],
        '发动机': ['动力类型'],
        '车载电气': ['充电平台', '快充'],
    }
    avail = {k: [c for c in v if c in df.columns] for k, v in modules.items() if any(c in df.columns for c in v)}

    print("\n模块-指标映射:")
    for k, v in avail.items():
        print(f"  {k}: {v}")

    mat = pd.DataFrame(0, index=key, columns=avail.keys())
    for mod, inds in avail.items():
        for ind in inds:
            if ind in mat.index:
                mat.loc[ind, mod] = 1

    print("\n约束矩阵:")
    print(mat.to_string())

    plt.figure(figsize=(10, max(6, len(key)*0.5)))
    sns.heatmap(mat, annot=True, cmap='Blues', fmt='d', cbar_kws={'label': '是否约束'})
    plt.title('指标-模块约束矩阵')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'module_constraints.png'), dpi=150)
    plt.close()
    print("  module_constraints.png 已保存")
    return avail, mat


def module5(df_mixed, key, n_sub=5, pop_size=50, gens=100):
    print("\n" + "=" * 60)
    print("模块5: 遗传算法优化")
    print("=" * 60)
    print(f"  子产品数={n_sub}, 种群={pop_size}, 迭代={gens}")

    n = len(df_mixed)
    if n == 0:
        print("  警告: 混合设计为空，跳过遗传算法")
        return [], df_mixed.head(0)
    if n < n_sub:
        print(f"  警告: 混合设计数量({n})少于子产品数({n_sub})，调整子产品数为{n}")
        n_sub = n

    def fitness(chrom):
        sel = df_mixed.iloc[list(chrom)]
        base = sel['预期销量'].sum()
        if len(chrom) > 1:
            X = sel[key].values.astype(float)
            d = pdist(X).mean() if len(X) > 1 else 0
            return base + d * 1000
        return base

    np.random.seed(42)
    pop = [list(np.random.choice(n, n_sub, replace=False)) for _ in range(pop_size)]

    best_hist, avg_hist = [], []
    for gen in range(gens):
        scores = [fitness(c) for c in pop]
        best = max(scores)
        avg = np.mean(scores)
        best_hist.append(best)
        avg_hist.append(avg)
        if gen % 20 == 0:
            print(f"  第{gen:3d}代: 最优={best:.0f}, 平均={avg:.0f}")

        total = sum(scores)
        probs = [s/total for s in scores] if total > 0 else [1/len(scores)]*len(scores)

        new_pop = [pop[np.argmax(scores)]]

        while len(new_pop) < pop_size:
            p1 = pop[np.random.choice(len(pop), p=probs)]
            p2 = pop[np.random.choice(len(pop), p=probs)]
            if np.random.rand() < 0.8:
                child = []
                s1, s2 = set(p1), set(p2)
                for _ in range(n_sub):
                    if np.random.rand() < 0.5 and s1:
                        child.append(s1.pop())
                    elif s2:
                        child.append(s2.pop())
                    else:
                        rem = set(range(n)) - set(child)
                        if rem:
                            child.append(np.random.choice(list(rem)))
                child = child[:n_sub]
            else:
                child = p1[:]
            if np.random.rand() < 0.01:
                rem = list(set(range(n)) - set(child))
                if rem:
                    child[np.random.randint(n_sub)] = np.random.choice(rem)
            child = list(dict.fromkeys(child))
            while len(child) < n_sub:
                rem = list(set(range(n)) - set(child))
                if rem:
                    child.append(np.random.choice(rem))
            new_pop.append(child[:n_sub])
        pop = new_pop

    final_scores = [fitness(c) for c in pop]
    best_idx = np.argmax(final_scores)
    best_sol = pop[best_idx]
    best_df = df_mixed.iloc[best_sol].copy()

    print(f"\n最优适应度: {max(final_scores):.0f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(best_hist, label='最优', lw=2)
    axes[0].plot(avg_hist, label='平均', lw=2, alpha=0.7)
    axes[0].set_xlabel('迭代次数')
    axes[0].set_ylabel('适应度')
    axes[0].set_title('遗传算法收敛曲线')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # 用key中实际存在的前两个特征做散点图
    x_col = key[0]
    y_col = key[1] if len(key) > 1 else key[0]

    axes[1].scatter(df_mixed[x_col], df_mixed[y_col], c='lightgray', alpha=0.3, s=15, label='所有设计')
    axes[1].scatter(best_df[x_col], best_df[y_col], c='red', s=200, marker='*',
                      edgecolors='black', label='最优子产品')
    axes[1].set_xlabel(x_col)
    axes[1].set_ylabel(y_col)
    axes[1].set_title('最优子产品组合')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, 'genetic_algorithm.png'), dpi=150)
    plt.close()
    print("  genetic_algorithm.png 已保存")
    return best_sol, best_df


def generate_report(df, key, best_df, df_mixed):
    print("\n生成分析报告...")
    out = best_df[key + ['预期销量', '相似度']].copy()
    out.insert(0, '排名', range(1, len(out)+1))
    out.to_csv(os.path.join(BASE, 'optimal_subproducts.csv'), index=False, encoding='utf-8-sig')
    print("  optimal_subproducts.csv")

    df_mixed.to_csv(os.path.join(BASE, 'mixed_designs.csv'), index=False, encoding='utf-8-sig')
    print("  mixed_designs.csv")

    # HTML报告
    pngs = ['feature_importance.png', 'pca_analysis.png', 'correlation_heatmap.png',
             'customer_preferences.png', 'potential_design_space.png',
             'radiation_range.png', 'sales_prediction.png', 'genetic_algorithm.png']

    imgs_html = ''
    for p in pngs:
        imgs_html += f'        <img src="{p}" style="width:48%;margin:1%;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,0.1);">\n'

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>新能源汽车产品智能设计分析报告</title>
<style>
body {{ font-family:'Microsoft YaHei',sans-serif; margin:40px; background:#f5f5f5; }}
h1 {{ color:#2c3e50; border-bottom:3px solid #3498db; padding-bottom:10px; }}
h2 {{ color:#34495e; margin-top:30px; }}
table {{ border-collapse:collapse; width:100%; margin:15px 0; background:white; }}
th,td {{ border:1px solid #ddd; padding:10px; text-align:center; }}
th {{ background:#3498db; color:white; }}
tr:nth-child(even) {{ background:#f9f9f9; }}
.metric {{ display:inline-block; background:white; padding:20px; margin:10px 10px 10px 0;
            border-radius:8px; box-shadow:0 2px 8px rgba(0,0,0,0.1); min-width:150px; text-align:center; }}
.metric .val {{ font-size:28px; font-weight:bold; color:#2980b9; }}
.metric .lbl {{ font-size:13px; color:#7f8c8d; }}
.img-grid {{ display:flex; flex-wrap:wrap; margin:20px 0; }}
</style></head><body>
<h1>新能源汽车产品智能设计分析报告</h1>
<p>基于课程方法论（数据预处理 → 关键指标识别 → 偏好分类 → 设计空间 → 辐射范围 → 销量预测 → 遗传算法优化）</p>
<h2>数据集概览</h2>
<div class="metric"><div class="val">{len(df)}</div><div class="lbl">车型数量</div></div>
<div class="metric"><div class="val">{len(df['品牌'].unique())}</div><div class="lbl">品牌数量</div></div>
<div class="metric"><div class="val">{df['估算销量'].mean():.0f}</div><div class="lbl">平均销量(辆)</div></div>
<div class="metric"><div class="val">{len(key)}</div><div class="lbl">关键指标数</div></div>
<h2>分析图表</h2>
<div class="img-grid">
{imgs_html}
</div>
<h2>最优子产品组合（遗传算法）</h2>
{out.to_html(index=False, classes='optimal-table')}
<p style="color:#7f8c8d;font-size:13px;">注：预期销量基于相似度加权计算。</p>
</body></html>"""

    with open(os.path.join(BASE, 'analysis_report.html'), 'w', encoding='utf-8') as f:
        f.write(html)
    print("  analysis_report.html")
    print(f"\n报告路径: {BASE}\\analysis_report.html")
    print("用浏览器打开 analysis_report.html 查看完整报告")


if __name__ == '__main__':
    df, sales = load_data()
    key, Xs, scaler = module1(df)
    df, df_pot, df_mixed = module2(df, key)
    df_mixed, sim_mat = module3(df, df_mixed, key)
    avail, mat = module4(df, key)
    best_sol, best_df = module5(df_mixed, key)
    generate_report(df, key, best_df, df_mixed)
    print("\n" + "=" * 60)
    print("全部完成！")
    print("=" * 60)
