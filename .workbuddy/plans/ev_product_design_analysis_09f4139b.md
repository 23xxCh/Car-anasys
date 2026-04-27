---
name: ev_product_design_analysis
overview: 基于课程方法论，用Python实现新能源汽车数据集的完整分析流程（数据预处理→关键指标识别→潜在设计空间→辐射范围→销量预测→遗传算法优化），产出求职作品集级别的分析报告和可视化图表。
todos:
  - id: data-preprocess-rf
    content: 读取xlsx数据并完成预处理，用随机森林识别关键指标与权重，输出特征重要性/PCA/相关性图表
    status: completed
  - id: preference-space
    content: 完成客户偏好分类(LTB/STB/TTB/NCP)，生成潜在设计空间和混合状态空间
    status: completed
    dependencies:
      - data-preprocess-rf
  - id: radiation-sales
    content: 计算相似度矩阵、划分辐射范围、求解绝对销量与预期销量，输出可视化
    status: completed
    dependencies:
      - preference-space
  - id: module-constraint
    content: 建立11模块物理约束模型，定义指标-模块映射和物理约束
    status: completed
    dependencies:
      - radiation-sales
  - id: ga-optimization
    content: 实现遗传算法优化产品组合，敏感度分析，生成最优N款子产品组合及全部输出图表
    status: completed
    dependencies:
      - module-constraint
---

