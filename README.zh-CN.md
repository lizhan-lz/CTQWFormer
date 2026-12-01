# CTQWFormer

[English](README.md)

CTQWFormer 是基于 PyTorch 与 PyTorch Geometric 的图分类研究实现，结合连续时间量子行走的概率编码、图 Transformer 和逐节点时间序列分支。量子演化通过经典计算机上的稠密矩阵运算模拟。

**本仓库是修正后的研究版本。** 可学习 Hamiltonian 与分类器联合优化，循环网络沿时间轴处理序列，变长图使用掩码，模型选择采用独立的内部验证集。上述改动改变了历史实现与评估协议，因此本仓库不声称复现历史论文中的准确率，也不声称具有量子计算优势或已完成全部基准实验。

## 安装

使用 Python 3.10 或更新版本，在仓库根目录执行：

```sh
python -m venv .venv
# 按当前终端的方式激活 .venv。
python -m pip install --upgrade pip
python -m pip install -e .
```

需要 CUDA 时，请先按机器环境选择合适的 PyTorch 版本，参阅 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)及 [PyG 安装说明](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)。支持 CPU；实验实际设备以运行记录为准。

## 快速运行

无需下载数据的合成图 CPU 冒烟检查：

```sh
ctqwformer demo --output outputs/demo
```

首次使用时下载六个 TU 图分类数据集：

```sh
ctqwformer download --datasets MUTAG PTC_MR PROTEINS DD IMDB-BINARY IMDB-MULTI --data-root data
```

先做单折短运行，再执行配置中声明的交叉验证：

```sh
ctqwformer train --config configs/default.yaml --dataset MUTAG --fold 0 --epochs 2 --output outputs/mutag_smoke
ctqwformer train --config configs/default.yaml --dataset MUTAG --output outputs/mutag
```

单折两轮训练只用于检查流程，不能作为完整基准分数。配置变化时使用新的输出目录。首次下载需要网络；数据、缓存、checkpoint 和输出不提交到 Git。

## 消融与参数实验

先检查实验清单，再启动训练：

```sh
ctqwformer suite --config configs/default.yaml --suite configs/ablations.yaml --dataset MUTAG --output outputs/ablation --dry-run
ctqwformer suite --config configs/default.yaml --suite configs/ablations.yaml --dataset MUTAG --output outputs/ablation
ctqwformer summarize outputs/ablation
```

支持固定/可学习 CTQW、热扩散、随机游走，GRU 时间分支、MLP 时间控制、重复末时刻控制、去除注意力概率偏置、关闭序列分支。关闭注意力偏置仍保留 Transformer；各层保留图级池化与广播结构。具体语义见[架构说明](docs/architecture.md)。

完整清单包含 27 个配置，默认十折时共 270 次折训练。可用 `--group architecture`、`fusion`、`dynamics`、`temporal`、`depth` 或 `time` 选择一个组；每组自带参考配置，能够独立完成组内对比。单个配置只允许覆盖模型字段，数据、划分和训练协议在组内保持一致。

默认设置为隐藏维度 64、两层、四头、四个时间点、时间间隔 1、dropout 0.3、Adam 学习率 0.001、batch size 1、最多 100 个 epoch、早停耐心值 50、十折和 seed 42；每个外层训练分区再分出 10% 作为分层验证集。默认值是可检查的起点，不代表经过验证的最优配置。完整字段见[参数说明](docs/parameters.md)。

## 评估边界

外层采用分层交叉验证；验证集只从当前外层训练分区中产生。以验证损失选择 checkpoint，恢复后才评估外层测试折。保存划分索引和运行证据，详见[实验协议](docs/protocol.md)。

合成演示和短运行只证明实现能执行。正式均值/标准差必须来自同一协议下的完整折集合。固定与可学习算子对比同时改变可学习性，移除分支同时改变容量，不能仅凭这些结果把性能变化归因于量子机制。

稠密传播张量的存储随节点数平方增长，矩阵指数可能成为运行瓶颈；DD 的大图尤其昂贵。实现不会为获取结果而静默过滤大图或改变 batch size。

## 文档、测试与许可

- [架构与修正](docs/architecture.md)
- [实验协议](docs/protocol.md)
- [数据集与预处理](docs/datasets.md)
- [参数](docs/parameters.md)
- [发布说明与历史差异](docs/release_notes.md)
- [源文件溯源](docs/source_provenance.json)
- [第三方说明](THIRD_PARTY_NOTICES.md)

```sh
python -m pip install pytest
python -m pytest -q
```

本次发布的原创代码采用 [MIT 许可](LICENSE)，数据集和依赖各自遵循其许可。软件引用信息见 [CITATION.cff](CITATION.cff)，不附加未经核实的论文标题、DOI 或发表状态。
