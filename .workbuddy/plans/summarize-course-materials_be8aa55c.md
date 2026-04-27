---
name: summarize-course-materials
overview: 将 Car anasys 文件夹中的16个课件与数据文件（PPT、PDF、Excel）内容提取、转述并汇总为一个结构化的 Markdown 文档。
todos:
  - id: fix-extraction
    content: 重写 Python 提取脚本，修复 UTF-8 编码问题并提取全部文件内容
    status: completed
  - id: categorize-content
    content: 按算法工具、产品工程、实验数据三大主题归类整理提取内容
    status: completed
    dependencies:
      - fix-extraction
  - id: summarize-markdown
    content: 对各文件进行转述总结并生成结构化 Markdown 文件
    status: completed
    dependencies:
      - categorize-content
---

## 产品概述

将 `e:\作品集\Car anasys` 文件夹下的 16 个文件（涵盖 PPT、PDF、Excel 三种格式）的内容进行提取、转述与总结，最终输出为一份结构化的 Markdown 文件。

## 核心需求

- **内容提取**：正确读取 `.pptx`、`.ppt`、`.pdf`、`.xlsx` 文件中的文本与数据
- **主题归类**：将文件按主题分为三大类——算法与工具类、产品工程课程类、实验数据类
- **转述总结**：对每份材料的核心概念、方法、流程进行中文转述，避免简单罗列
- **统一输出**：生成一份结构清晰的 `总结.md`，包含总览、分章节详细内容、关键结论

## 文件清单与主题

| 类别 | 文件 |
| --- | --- |
| 算法与工具 | 遗传算法简介.pptx、因果性-相关性-聚类算法.pptx、优化设计简介.ppt、Matlab神经网络.pptx、Matlab优化.pptx |
| 产品工程课程 | PPT1.pdf、Part1.pdf、Part1_2.pdf、Part2.pdf、Part2.pptx、Part2_2.pptx、Part3.pdf、Part3.pptx、Part4.pdf、Part4_2.pdf |
| 实验数据 | 四驱电动遥控车数据.xlsx |


## 技术栈

- **Python 3.14**（已确认可用）
- **pandas / openpyxl**：读取 Excel 数据
- **python-pptx**：读取 PPTX 幻灯片文本
- **PyPDF2 / pdfplumber**：读取 PDF 文本
- **python-pptx 旧格式兼容**：尝试通过 `olefile` 或 `libreoffice` 转换 `.ppt` 为 `.pptx`

## 实施方案

1. **编码修复提取**：重写提取脚本，强制使用 UTF-8 编码输出，避免 GBK 乱码；对 `.ppt` 尝试转换后读取
2. **内容结构化**：提取完成后，按三大主题分类整理原始文本
3. **LLM 转述总结**：基于提取的原始内容，对每份材料进行学术化转述，提炼核心概念、公式、流程与应用场景
4. **Markdown 生成**：统一排版，生成目录、章节、表格与要点列表

## 执行要点

- **编码问题**：Windows PowerShell 默认 GBK，必须在脚本中显式指定 `encoding='utf-8'`
- **PDF 提取**：部分 PDF 含特殊字符导致编码错误，使用 `pdfplumber` 作为 fallback
- **.ppt 兼容**：若 `python-pptx` 无法读取旧版 `.ppt`，尝试通过 `libreoffice --headless` 转换为 `.pptx`
- **Excel 数据**：对 `四驱电动遥控车数据.xlsx` 的各 Sheet 进行结构描述与数据样本展示
- **Blast radius**：仅新增提取脚本和最终 Markdown 文件，不修改原始文件