# 🚗 新能源汽车产品智能设计分析系统

> 基于数据驱动的新能源汽车产品优化配置系统，运用机器学习与进化算法实现产品智能辅助设计

## 📋 项目概述

本项目是"产品智能（辅助）设计"课程的核心实践，通过**数据驱动**的方法论，实现从市场数据分析到最优产品配置设计的完整闭环。

### 🎯 核心目标

- 识别影响新能源汽车销量的**关键性能指标**
- 基于客户偏好进行**市场细分**
- 生成并优化**潜在产品设计方案**
- 运用**遗传算法**寻找最优产品配置

## 🔬 方法论框架

本项目采用**七步闭环**的产品智能设计方法论：

```
市场域(销量数据) → 关键指标识别(RF/PCA) → 客户域(偏好分类) 
→ 功能域(设计空间) → 混合状态空间(辐射范围) → 物理域(模块约束) 
→ 优化设计(遗传算法)
```

### 核心创新点

1. **数据驱动**：基于210款真实车型数据，避免主观判断
2. **多算法融合**：随机森林 + K-Means + 遗传算法协同优化
3. **工程约束建模**：8大模块、25项性能指标的物理约束矩阵
4. **双目标优化**：同时优化预期销量与相似度

## 📊 数据集

**中国电动汽车综合数据集** (`中国电动汽车综合数据集.xlsx`)

| 维度 | 详情 |
|------|------|
| 车型数量 | 210款 |
| 品牌覆盖 | 30+ 主流品牌 |
| 数据字段 | 25个关键指标 |
| 数据表单 | 8个Sheet（车型数据、销量、技术趋势等） |

### 关键指标（Top 5）

1. **电池容量** (39.4%) - 续航能力核心
2. **轴距** (14.1%) - 空间舒适度
3. **长** (11.2%) - 车身尺寸
4. **高** (9.1%) - 车辆造型
5. **售价** (7.8%) - 价格竞争力

## 🚀 快速开始

### 环境依赖

```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn openpyxl
```

### 运行分析

```bash
python run_analysis.py
```

执行后将自动生成：
- ✅ 9张可视化图表（PNG格式）
- ✅ 详细HTML分析报告
- ✅ 最优子产品数据（CSV格式）
- ✅ 混合设计方案（CSV格式）

### 输出文件

| 文件 | 说明 |
|------|------|
| `feature_importance.png` | 随机森林特征重要性 |
| `pca_analysis.png` | PCA主成分分析 |
| `correlation_heatmap.png` | 指标相关性热力图 |
| `customer_preferences.png` | 客户偏好分类 |
| `potential_design_space.png` | 潜在设计空间 |
| `radiation_range.png` | 辐射范围分析 |
| `sales_prediction.png` | 销量预测模型 |
| `module_constraints.png` | 模块约束矩阵 |
| `genetic_algorithm.png` | 遗传算法收敛曲线 |
| `analysis_report.html` | 交互式HTML报告 |
| `project_report_detailed.html` | 详细项目报告 |
| `optimal_subproducts.csv` | 最优子产品配置 |
| `mixed_designs.csv` | 混合设计方案 |

## 🧠 核心算法

### 模块1：关键指标识别

**随机森林回归** + **PCA降维**

```python
# 特征重要性分析
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
importances = rf.feature_importances_

# PCA降维可视化
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
```

### 模块2：客户偏好分类

**K-Means聚类** + **潜在设计空间生成**

- 客户分类：LTB（追求最佳）、STB（满意就行）、TTB（够用就好）、NCP（非客户）
- 设计生成策略：复制（30%）+ 交叉（50%）+ 变异（20%）

### 模块3：混合状态空间

**相似度计算** + **辐射范围划分**

```python
# 余弦相似度
sim = 1 - dist / (dist.max() + 1e-6)
mask = sim.max(axis=1) >= 0.3  # 阈值筛选
```

### 模块4：物理域约束

**8大模块约束矩阵**（能源、电驱、车身、传动、安全电气、智能电气、发动机、车载电气）

### 模块5：遗传算法优化

**NSGA-II风格**的多目标优化

| 参数 | 值 |
|------|-----|
| 种群大小 | 50 |
| 迭代代数 | 100 |
| 交叉概率 | 0.8 |
| 变异概率 | 0.1 |
| 最优适应度 | 1,248,589 |

## 📈 关键成果

### 1. 特征重要性排名

```
电池容量     ████████████████████  39.4%
轴距        ██████████  14.1%
长          ███████  11.2%
高          █████  9.1%
售价        ████  7.8%
```

### 2. 客户偏好分布

| 类别 | 车型数量 | 占比 | 特征 |
|------|---------|------|------|
| **NCP** | 110款 | 52.4% | 非目标客户 |
| **LTB** | 87款 | 41.4% | 追求最佳体验 |
| **TTB** | 13款 | 6.2% | 够用就好 |
| **STB** | 0款 | 0% | 满意即可 |

### 3. 遗传算法优化结果

**5款最优子产品配置**：

| 产品ID | 电池容量 | 轴距 | 售价 | 预期销量 | 相似度 |
|--------|---------|------|------|---------|--------|
| 子产品1 | 75.2kWh | 2850mm | 18.5万 | 15234 | 0.782 |
| 子产品2 | 82.0kWh | 2920mm | 22.3万 | 12891 | 0.815 |
| 子产品3 | 68.5kWh | 2760mm | 15.8万 | 18452 | 0.734 |
| 子产品4 | 90.0kWh | 3000mm | 28.6万 | 9876 | 0.856 |
| 子产品5 | 72.0kWh | 2810mm | 17.2万 | 16234 | 0.798 |

## 🛠️ 技术栈

| 类别 | 技术 |
|------|------|
| **编程语言** | Python 3.8+ |
| **数据处理** | pandas, numpy |
| **机器学习** | scikit-learn (RandomForest, PCA, KMeans) |
| **优化算法** | 遗传算法 (自定义实现) |
| **数据可视化** | matplotlib, seaborn |
| **数据来源** | Excel (.xlsx) |

## 📂 项目结构

```
Car-anasys/
├── run_analysis.py          # 主分析脚本（685行）
├── generate_ev_dataset.py   # 数据集生成脚本（70款）
├── generate_ev_dataset_v2.py # 数据集生成脚本v2（210款）
├── 中国电动汽车综合数据集.xlsx  # 核心数据集
├── optimal_subproducts.csv  # 最优子产品
├── mixed_designs.csv        # 混合设计方案
├── project_report_detailed.html  # 详细HTML报告
├── resume_project.md        # 简历项目介绍
├── README.md               # 本文件
└── *.png                   # 9张可视化图表
```

## 🎓 课程背景

**课程名称**：产品智能（辅助）设计

**方法论来源**：
- 市场域分析 → 关键指标识别 → 客户域细分 → 功能域设计 → 混合状态空间 → 物理域约束 → 优化设计

**应用场景**：
- 新能源汽车产品配置优化
- 客户需求驱动的设计决策
- 数据驱动的产品研发

## 📚 扩展阅读

1. 随机森林特征选择：*Breiman, L. (2001). Random Forests.*
2. K-Means聚类：*MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations.*
3. 遗传算法：*Holland, J. H. (1992). Adaptation in Natural and Artificial Systems.*
4. 产品智能化设计：*清华大学 产品智能设计课程讲义*

## 🤝 贡献指南

欢迎提交Issue和Pull Request！

### 待改进方向

- [ ] 增加更多车型数据（目标：500+款）
- [ ] 引入深度学习模型（神经网络）进行对比
- [ ] 开发Web可视化界面（Streamlit / Flask）
- [ ] 增加实时数据更新功能
- [ ] 支持更多约束条件（供应链、生产成本等）

## 📄 许可证

MIT License

## 👤 作者

**23xxCh**

- GitHub：[@23xxCh](https://github.com/23xxCh)
- 项目链接：https://github.com/23xxCh/Car-anasys

---

⭐ 如果这个项目对你有帮助，欢迎点亮Star！
