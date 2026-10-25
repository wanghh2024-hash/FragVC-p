<a id="top"></a>

<div align="center">

<h1>FragVC-P</h1>
<h3>面向先导优化的片段感知药物转录响应预测</h3>

<p>
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/lang-English-0969DA"></a>
  <a href="README_zh-CN.md"><img alt="简体中文" src="https://img.shields.io/badge/lang-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0969DA"></a>
  <img alt="Perturbation prediction" src="https://img.shields.io/badge/scope-perturbation%20prediction-7B61FF">
  <img alt="Drug response" src="https://img.shields.io/badge/scope-drug%20response-7B61FF">
  <img alt="Lead optimization" src="https://img.shields.io/badge/scope-lead%20optimization-7B61FF">
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-2ea44f"></a>
  <a href="https://doi.org/10.5281/zenodo.23524612"><img alt="Data DOI" src="https://img.shields.io/badge/data-10.5281%2Fzenodo.23524612-1682D4"></a>
</p>

<p>
  <a href="#quick-start">🚀 快速开始</a> ·
  <a href="docs/DATA.md">📦 数据</a> ·
  <a href="docs/REPRODUCE.md">🧪 复现</a> ·
  <a href="#model">🧬 模型</a> ·
  <a href="#downstream">💊 下游任务</a> ·
  <a href="CITATION.cff">📚 引用</a>
</p>

</div>

**FragVC-P** 预测化合物如何改变细胞的转录状态。输入 978 个 LINCS L1000 landmark 基因的基础表达谱和
一个 SMILES，模型输出每个基因的表达变化量。与仅使用整分子表示的模型不同，化合物同时以**三个粒度**进入
模型：池化后的分子嵌入、逐键表示、以及显式的 BRICS 片段 token。基因 token 通过交叉注意力读取这些药物
token，因此一次预测可以回溯到驱动它的片段。

<table align="center" width="100%">
  <tr>
    <td align="center" width="25%"><h3>78,569</h3></td>
    <td align="center" width="25%"><h3>8,316</h3></td>
    <td align="center" width="25%"><h3>164</h3></td>
    <td align="center" width="25%"><h3>978</h3></td>
  </tr>
  <tr>
    <td align="center"><sub>扰动签名</sub></td>
    <td align="center"><sub>化合物条目</sub></td>
    <td align="center"><sub>细胞系</sub></td>
    <td align="center"><sub>landmark 基因</sub></td>
  </tr>
</table>

### ✨ 能做什么

- **预测未见化合物的响应。** cold-drug 设置下五折平均 Pearson 相关 **0.645**，warm-start 下 **0.673**，
  在两种设置中均为所评估模型里最高（Supplementary Table 1）。
- **保留强响应的幅度。** 多个基线把预测变化收缩向零，FragVC-P 能同时还原最大基因级响应的方向与幅度。
- **把预测归因到片段。** 屏蔽某个片段并测量预测谱的移动距离，可定位预测所依赖的片段，包括已知的药效团基团。
- **骨干冻结即可迁移。** 冻结扰动骨干后，一个轻量响应头在 GDSC drug-blind 划分上达到平均 Pearson 相关
  **0.676**；同一表示通过独立的响应头迁移到 NCI-60 和 PRISM。
- **为合成排序候选物。** 用预测响应对疾病表达签名打分，在 50 个设计衍生物中优先选出 2 个，二者均完成合成，
  并在两株肝癌细胞系中降低细胞活力。

<a id="quick-start"></a>

## 🚀 快速开始

```bash
git clone https://github.com/wanghh2024-hash/FragVC-p.git
cd FragVC-p
python -m venv .venv && source .venv/bin/activate     # 或任意 Python 3.10+ 环境
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu   # 或 CUDA 版本
pip install -e .
python examples/moa_metrics_demo.py
```

该 demo 重新计算仓库内置的 PLK 与 HSP90 预测的逐签名相关系数，并与同目录下保存的汇总值比对。它不需要
下载、不需要 GPU、不需要 checkpoint，因此可以在拉取 2 GB 输入之前先确认安装与指标代码正常。

<details>
<summary><b>预期输出</b></summary>

```text
recomputing FragVC-P metrics from vision/data/moa

PLK inhibitors
  signatures        366 x 978 genes   (summary records 366)
  split field       test, train
  fold field        -1
  mean PCC          0.785746   stored 0.785746   |diff| 2.29e-08
  median PCC        0.794251   stored 0.794251   |diff| 2.55e-08
  agrees            yes
HSP90 inhibitors
  signatures        325 x 978 genes   (summary records 325)
  split field       test, train, valid
  fold field        -1
  mean PCC          0.811195   stored 0.811195   |diff| 7.93e-09
  median PCC        0.823773   stored 0.823773   |diff| 7.09e-08
  agrees            yes

all sets agree with the stored summary within 1e-06
```

这两个相关系数描述的是一份内置导出文件，不是某个评估设置的结果。基准数字由 `src/fragvc_p/train.py` 在
[docs/REPRODUCE.md](docs/REPRODUCE.md) 列出的划分下产生。

</details>

<details>
<summary><b>安装选项</b></summary>

| 安装内容 | 命令 |
| :--- | :--- |
| 模型、训练与评估 | `pip install -e .` |
| 从 SMILES 重新计算 KPGT 特征 | `pip install -e ".[kpgt]"`，另见下面的 DGL 说明 |
| 先导优化流程 | `pip install -e ".[lead]"` |
| 测试 | `pip install -e ".[dev]"` 然后 `pytest` |

PyTorch 锁定在 2.3.1 但未指定 CUDA 后缀，请先从 PyTorch 索引安装与硬件匹配的版本。

**DGL 是特例。** 它在 PyPI 上没有 Linux wheel，必须从 DGL 索引安装：

```bash
pip install dgl==2.2.1 -f https://data.dgl.ai/wheels/torch-2.3/repo.html
```

只有在为已发布缓存之外的分子计算 KPGT 特征时才需要它。使用已归档缓存的训练与评估不会 import 它。

</details>

<details>
<summary><b>运行环境</b></summary>

| | |
| :--- | :--- |
| **操作系统** | Linux。demo 与测试在 Ubuntu + Python 3.11 下运行通过，其他系统未测试。 |
| **Python** | 3.10 及以上。 |
| **硬件** | demo 与测试：任意 CPU。训练与下游流程：一块 CUDA GPU。 |
| **磁盘** | 归档输入与 checkpoint 约 2 GB。 |
| **demo 运行时间** | 约 1 秒。 |

</details>

<a id="model"></a>

## 🧬 模型

化合物编码为五类特征，细胞编码为每个基因一个 token。

| 侧 | Token | 来源 |
| :--- | :--- | :--- |
| **药物** | 池化整分子嵌入、指纹虚拟节点、描述符虚拟节点 | 冻结的预训练 KPGT |
| | 池化前保留的逐键节点表示 | 冻结的预训练 KPGT |
| | 每个 BRICS 片段一个 token，以 Morgan 指纹表示 | RDKit |
| **细胞** | 每个 landmark 基因一个 token：可学习的基因身份嵌入加分箱后的基础表达嵌入 | LINCS L1000 基础表达谱 |

五个药物自注意力块与三个细胞自注意力块分别产生两条 token 序列。随后四个融合层交替进行药物自注意力、
以基因 token 为 query、药物 token 为 key 与 value 的交叉注意力、以及基因自注意力。共享解码器预测每个
基因的表达变化，另一个解码器重建基础表达谱作为辅助目标。

训练目标由三项组成：预测表达变化的均方误差、权重 0.8 的相关性项（惩罚跨基因响应模式的不一致）、
权重 0.1 的基础表达重建项。

```bash
python src/fragvc_p/train.py \
  --dev cuda:0 --seed 364039 --split_data_type smiles_split \
  --kpgt_node_cache_path data/LINCS2020/kpgt_node_feats_max64_fp16.pkl \
  --out_dir result --out_tag fragvcp_model
```

评估设置、折划分与消融预设见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。

<a id="downstream"></a>

## 💊 下游任务

三个流程都冻结扰动骨干并复用其表示。

| 流程 | 入口 | 作用 |
| :--- | :--- | :--- |
| **药物敏感性** | `downstream/drp/run.py` | 缓存药物特征，用冻结骨干遍历每个 GDSC 对，再在四种划分方案下用十折交叉验证训练响应头。 |
| **表型驱动的化合物优先级** | `downstream/disease/disease_signature_reversal.py` | 按预测表达变化对疾病签名的逆转程度排序化合物，并以各基因的疾病关联强度加权。 |
| **先导优化** | `python -m downstream.lead_optimization` | 校验设计结构、预测其转录变化、并对疾病签名打分。 |

```bash
python downstream/drp/run.py all --device cuda:0
```

<a id="data"></a>

## 📦 数据

大体积输入与两个 checkpoint 归档于
[**doi:10.5281/zenodo.23524612**](https://doi.org/10.5281/zenodo.23524612)，CC BY 4.0。
[docs/DATA.md](docs/DATA.md) 列出每个文件、放置路径、MD5 校验值、两个不在归档中的文件及其获取方式，
以及每份处理后输入对应的上游资源。

转录谱来自 LINCS L1000 2020，按 TranSiGen 流程预处理：10 µM 处理 24 h，与同板 DMSO 对照配对，
重复样本用 moderated z-score 合并。

> [!IMPORTANT]
> 本仓库发布：模型、训练与评估代码、三个下游流程、解释与绘图脚本，以及 [docs/DATA.md](docs/DATA.md)
> 中列出的内置输入。未发布：表示与通路分析、NCI-60 与 PRISM 响应头、对比模型的重训代码、以及补充材料中
> 的蛋白互作网络实验。[docs/REPRODUCE.md](docs/REPRODUCE.md) 说明每个入口分别产生什么。

## 🧪 测试

```bash
pip install -e ".[dev]"
pytest -q
```

测试用 SciPy 校验指标实现及其边界行为，验证内置预测能复现保存的汇总值，并在随机张量上跑通模型前向与
每个消融开关。全部测试不下载任何数据，也不需要 GPU。

<a id="citation"></a>

## 📚 引用

使用 FragVC-P 时请同时引用论文与归档数据。软件元数据见 [`CITATION.cff`](CITATION.cff)。

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@article{FragVCP,
  title  = {Fragment-aware prediction of drug-induced transcriptional responses
            for lead optimization},
  author = {},
  year   = {2026}
}

@dataset{FragVCP_data,
  title     = {FragVC-P data and model checkpoints},
  doi       = {10.5281/zenodo.23524612},
  publisher = {Zenodo},
  year      = {2026}
}
```

</details>

**许可。** 代码：[MIT](LICENSE)。`src/fragvc_p/kpgt_runtime/` 下重分发的 KPGT 运行时保持
Apache License 2.0，其描述符模块保持 BSD 3-Clause 声明，详见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。归档数据：CC BY 4.0。每份处理后输入背后的上游资源
保持各自条款，见 [docs/DATA.md](docs/DATA.md)。问题与缺陷报告：
[提 issue](https://github.com/wanghh2024-hash/FragVC-p/issues)。

<p align="center"><sub><a href="#top">回到顶部 ↑</a></sub></p>
