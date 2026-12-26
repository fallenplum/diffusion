# B1 病理图像补全结直肠癌患者的 50 项 Hallmark 通路

研究问题是整份 bulk RNA 缺失时，能否用 H&E 切片估计患者的通路活性，以及能否进一步判断哪些估计误差较小。实验模拟回顾性遮蔽，补全值与实测值应分开标记，不能替代分子检测。

本目录延续 [B1-0 的 TITAN 快检](../phase_b1_0_icme_quickcheck/RESULTS.md)。本轮重新训练全表预测器，使用相同的历史患者划分，风险排序属于次要实验。

## 方法

1. 在同一张切片内计算全局图块散度，并对外观相近的图块取平均后计算空间四邻域差分的散度。分别在训练患者内归一化，两路内积等权合并。两套编码器单独评估。
2. 用多输出岭回归得到 50 项直接预测。训练时分别删除一名参考患者和其整个组织来源，得到两组删除残差。在保留的参考患者中，用图像权重差组合基因表达秩，拟合共同的残差校正。
3. 将校正吸收到固定的图像权重。新患者只需同一人的 UNI2-h 图块和坐标。单例推理始终输出全部 50 项，附带的误差排序没有概率或置信区间含义。

[冻结分析计划](PROTOCOL.md) · [核心算法](src/model.py) · [图像处理](src/vision.py) · [正式拟合](src/study.py) · [误差排序](src/risk.py) · [推理](src/deploy.py)

## 怎样看结果

先看 [profiles.csv](results/profiles.csv) 中的 `Direct` 和 `Contrast`，再从 [comparisons.csv](results/comparisons.csv) 核对两者的配对差值。TCGA 两种五折划分的全表 MSE 均下降，只有四分之一配对训练病例时历史五折结果反转。只用 50 个标签校正和普通秩堆叠已能解释大部分收益。CPTAC 预先指定的平均通路相关性增量区间跨零，未能证实跨队列优势。

个体可靠性要在同一个补全器下比较。查看 [risk.csv](results/risk.csv) 时筛选 `encoder=uni`、`k=25`。自由选择时加入病理邻域会降低历史五折入选误差。按来源留出并控制预测幅度和入选频次后，Profile 与 Profile+Neighbors 的 MAE 几乎一致。不能据此为单项补全提供可靠性保证。

完整数字各存一份，见下方的[聚合表索引](#聚合表索引)。本目录不含原始图像、图块、RNA、基因秩相似度矩阵、患者名单、患者级预测、权重或任何投稿文件。

## 快速复核

以下 Bash 命令从仓库根目录开始。合成自检和从聚合表重绘四张图均不需要患者数据。后续命令在同一实验目录运行。源码不自动下载数据。

```bash
cd reports/phase_b1_pathway_imputation
umask 077
mkdir -p private results
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python src/model.py
python src/vision.py --check
python src/risk.py
python src/report.py --check
python src/guidance.py --check
python paper/figures.py --out figures
```

重绘输出为 `pipeline.pdf`、`effects.pdf`、`pathways.pdf` 和 `selection.pdf`。可加 `--svg` 生成可编辑版本。自检覆盖删除重拟合、对偶求解、图像网格、配额分配、统计估计和训练分支。

## 复现环境

| 环节 | 实测版本 |
|---|---|
| 主实验和评估 | Python 3.10.15，NumPy 1.26.4，SciPy 1.13.0，pandas 2.2.1，h5py 3.10.0，scikit-learn 1.4.1.post1，PyTorch 2.7.1+cu118 |
| 标签与基因级分析 | Python 3.11.14，NumPy 1.26.4，SciPy 1.11.4，pandas 2.1.4，h5py 3.16.0，scikit-learn 1.7.2，GSEApy 1.3.2 |
| 图表 | Python 3.11.14，NumPy 1.26.4，pandas 2.1.4，Matplotlib 3.10.8 |

`python` 指当前步骤所用的解释器，`$LABELS_PY` 是标签环境的 Python 可执行文件。自检和绘图可以使用装有上述相应包的 CPU 环境。正式训练用 CUDA 单卡任务和 CPU 核回归。重复运行会覆盖同名输出，建议在独立工作副本中执行。

## 数据与权限

完整训练需自行提供已有授权的本地输入。精确复现需要原始队列顺序、患者折表、基因集版本和切片清单。各变量指向对应文件或目录。只读取分组所需的元数据，本轮不读取生存标签。

| 数据 | 输入约定和处理 |
|---|---|
| 历史患者 | `$FOLDS` 为原项目的 `fixed_patient_folds.csv`，按原行序只读 patient_id、fold。既往入组与分层曾使用结局。原折 1–4 的 410 人用于开发，折 5 的 102 人单列。全五折和来源留出均复用开发患者。 |
| TITAN | `$TITAN` 为原生 `patient_representations.npz`，使用 `native` 和 `patient_ids`，512 × 768。 |
| TCGA 组织图像 | `$MANIFEST` 指向原切片清单 CSV，含 `filename, project, patient_id, status, uni_n_patches, conch_n_patches`，其中 `EXACT_SLIDE_MATCH` 的行进入 CONCH。`$UNI`、`$CONCH` 下有 TCGA-COAD 和 TCGA-READ 两个子目录。UNI2-h 共 520 张、3,295,129 块，CONCH v1.5 共 519 张、1,278,642 块。步长分别是 level 0 的 512 和 1,024 像素。H5 内使用 `features`、`coords` 与坐标的 `patch_size_level0` 属性。 |
| [TCGA-CRC RNA](https://www.cbioportal.org/study/summary?id=coadread_tcga_pan_can_atlas_2018) | `$TCGA` 指向 `coadread_tcga_pan_can_atlas_2018` 数据目录，其中 `data_mrna_seq_v2_rsem.txt` 为批次归一化 RSEM。另从两份 clinical 表只读 ID、原发标记、来源代码和 COAD/READ 类别。历史 203 人存在同一组 3,024 行缺失。按固定测量背景去掉非共同可用行，保留负值，同名符号取均值，得到 17,496 个符号。 |
| [Hallmark](https://www.gsea-msigdb.org/gsea/msigdb/human/collections.jsp#H) | `$GENES` 为历史 `mmp_hallmarks_signatures.csv`，50 列。按样本排名，GSEApy ssGSEA、权重 0.25、集合 15–500、置换 0、种子 42，取 ES。秩相似度采用样本内平均并列秩，不使用患者间分位归一化。 |
| 同队列增补 | 原发 RNA 与 UNI2-h H5 均可用、且不在历史表内的 45 人，33 例 COAD 和 12 例 READ，共 45 张、331,983 块。来源代码均在历史数据中出现。仅做一次增补评估。 |
| [CPTAC-COAD](https://www.cancerimagingarchive.net/collection/cptac-coad/) | 在 `$CPTAC` 放置经授权的 [UNI2-h 特征](https://huggingface.co/datasets/MahmoodLab/UNI2-h-features/tree/main/CPTAC) `cptac_coad.tar.gz`，本地名为 `uni.tar.gz`，以及 [LinkedOmics 前瞻性 RNA](https://linkedomics.org/data_download/CPTAC-COAD/) gene-level RSEM-UQ log2(x+1)，本地名为 `rna.cct.gz`。遵守原授权，特征不再分发。两队列共同 11,720 个基因，分别重新评分，模型仅在 TCGA 训练。 |
| 切片索引 | `$INDEX` 可传 [IDC 归档](https://github.com/ImagingDataCommons/idc-wsi-conversion#cptac) 的 CO.json、含该文件的原 ZIP 或本地精简 CSV（case、slide、type）。索引只用于标本类型核对，不参与筛选或预测。 |

[TCIA 原始集合页](https://www.cancerimagingarchive.net/collection/cptac-coad/)列出 106 人、373 张图像。实际授权的 UNI2-h 特征包中有 178 个不同的病例前缀、372 张切片，无法根据公开信息解释全部差异。严格采用 RNA 和特征包的交集，保留 106 人的 223 张切片与 1,137,000 个图块。按切片名首个连字符前的病例标识精确匹配。187 张可在 ESAC 公开索引复核切片与病例同时一致，涉及 99 人，其中 184 张关联多类标本，3 张只标有肿瘤。另 36 张在索引中没有对应记录。不能证明切片与 RNA 同一取材。179 张有多个网格偏移，构边使用原始坐标差。未见病例标识交集，两个队列间切片均值最大余弦相似度为 0.849。无法排除重新编码的病例重合或图像编码器预训练暴露。外部主终点是按通路计算跨患者 Pearson 后取算术平均，保留源尺度误差和均值偏移。

## 授权数据上的复现顺序

[队列构造](src/cohorts.py)读取原始文件，输出存放在受控的 `private/`。原始 RNA、图块、交叉内积、逐人预测与编译权重均应保留在授权环境。

### 1　准备数据与外部图像内积

```bash
"$LABELS_PY" src/cohorts.py --tcga "$TCGA" --manifest "$MANIFEST" \
  --folds "$FOLDS" \
  --titan "$TITAN" --genes "$GENES" --uni "$UNI" --conch "$CONCH" \
  --cptac "$CPTAC" --specimens "$INDEX" --out private

python src/vision.py --external --fields bag adj morph lap perm1 mean sd grid \
  --out private/coad/cross.npz
```

### 2　正式拟合与汇总

```bash
python src/vision.py --encoder uni --out private/uni_kernels.npz
python src/vision.py --encoder conch --out private/conch_kernels.npz
python src/train.py mmd
python src/train.py clusters
python src/study.py --encoder uni
python src/study.py --encoder conch
for model in mean attn var query top compact alignment
do
  python src/train.py "$model"
done
python src/train.py summary --raw-centers
python src/report.py --out results
python src/attribution.py
```

`study.py` 运行核方法和嵌套风险拟合。神经基线每个模型写一个私有归档。两个汇总模型使用不同预处理，`summary` 需带 `--raw-centers`。仅重做汇总时，已有全部拟合产物即可执行最后两行。

### 3　编译和推理

```bash
python src/deploy.py kernel-check
python src/deploy.py compile
python src/deploy.py check
python src/deploy.py infer --model private/readout.npz \
  --slides "$SLIDE_A" "$SLIDE_B" --out private/imputed.csv --device cuda
```

最后一条命令需提供同一患者的兼容 20× UNI2-h H5 文件，每个文件一张切片，单张时去掉 `"$SLIDE_B"`。支持 `--device cpu`。编译使用 512 人与原始基因背景，输出为研究用原始 ES 估计、训练标准分、探索性风险分和优先顺序。不能用这一权重回报训练患者的折外表现。

### 4　开发集补充分析

只用原始前四折的 410 人。以下结果属于事后分析，未用于重新选择正式模型。

```bash
python src/refits.py
python src/guidance.py
python src/limited.py
cp private/limited.csv results/development.csv
"$LABELS_PY" src/auxiliary.py --genes "$GENES" --folds "$FOLDS" \
  --rna "$TCGA/data_mrna_seq_v2_rsem.txt"
```

## 聚合表索引

`history` 是历史五折合并，`fold5` 是其中单独列出的最后一折，`site` 是 36 个组织来源代码不跨折的五折，`extra` 是同 TCGA 增补，`external` 是 CPTAC。来源代码不能保证与医院一一对应。历史五折人数为 103、103、102、102、102，按来源为 128、96、96、96、96。两个 512 人结果不能合并为 1,024 人。

| 文件 | 统计单位与方向 |
|---|---|
| [profiles.csv](results/profiles.csv) | 完整 50 项。每人先对通路平均再对患者平均。MSE、MAE 越低越好。R² 的基准是各外折训练均值。PCC、Spearman 是按通路跨人计算后取均值。常数预测的相关留空。win_fraction 为对照误差更大的患者比例。 |
| [comparisons.csv](results/comparisons.csv) | reference 为参照方法，comparison 为对照。误差增益是对照减参照，相关和净收益增益是参照减对照。使用 5,000 次患者配对自助抽样的 2.5 和 97.5 百分位，来源留出另整组抽样。区间以已有预测与分配为条件，不含模型搜索、再训练、置换或配额重算的不确定性。 |
| [pathways.csv](results/pathways.csv) | 每个非重复对照的各通路误差、偏移、离散程度和相关。Direct 行给出对 Contrast 的配对差区间。未做多重比较校正，仅作探索。 |
| [gene_coverage.csv](results/gene_coverage.csv) | 每个签名的大小和覆盖数、两种背景在同一批 TCGA 上的一致性、源和外部队列的均值与离散度。目标域标签统计只在评分时使用。 |
| [risk.csv](results/risk.csv) | 每人保留 k 项。net_gain 为同一入选名单上训练中位数 MAE 减补全 MAE。swap_gain 是同折交换名单的期望误差减原误差，site_swap_gain 限制为同折同来源。tail_recall 的分母为所有低于训练第 10 或高于第 90 百分位的实测项。 |
| [selection.csv](results/selection.csv) | 事后核对每人 25 项的自由选择。末尾 50 列为各项入选人数。fold_n 是该行人数。对绝对误差表及风险表分别先减每人均值，再减同折每项均值（fold），或同折同来源每项均值（source）。对剩余的患者与通路交互报告相关。绝对误差估计器还报交互 MSE 和以零交互为基准的 R²。该结果不用于拟合。comparisons 中 risk_interaction 开头的 endpoint 是此损失的配对差。 |
| [stability.csv](results/stability.csv) | 外折、诊断、来源、缺失面板、训练比例、随机干预和神经种子。事后最差和最好十分位按观测误差定义，不可作为部署规则。 |
| [cost.csv](results/cost.csv) | 每折的训练选择和时间。核模型的 model_s 包含拟合和预测，不含构图和其他对照。神经训练的 total_with_loading 含输入加载，另给出 PyTorch 记录的分配峰值。另列中心化分子核数值秩、特征值和的平方除以平方和、最小非零与最大特征值之比。 |
| [mechanism.csv](results/mechanism.csv) | 事后固定预测分解。基准残差 e，改变量 u，MSE 改善为 2eu−u² 的平均。按每项的常数、沿基准预测缩放和其余变化分解。来源内与来源均值分解、尾部与中部贡献分别加和为总改善。 |
| [attribution.csv](results/attribution.csv) | 事后把校正量依次投影至含截距的 50 项列空间、加入来源后的增量、两者的正交补。分别在训练供体系数与该外折查询预测上分解。各项为分量与两种预测残差之和的内积，合计为原增益。查询投影依赖批次且不使用实测标签，45 人时列空间饱和而省略。不能据此推断重新训练后的替代性能。 |
| [refits.csv](results/refits.csv) | 仅开发。30 个重新划分的四折，逐次完整重训。共享患者的划分不能当作独立研究。 |
| [development.csv](results/development.csv) | 仅开发。配对训练比例 25%、50%、100% 和内层学习的校正收缩。 |
| [guidance.csv](results/guidance.csv) | 仅开发。额外的 RNA 引导注意力对照。fold 为 0 表示四折合并，seed 为 ensemble 表示三个种子的预测平均。 |
| [auxiliary.csv](results/auxiliary.csv) | 仅开发。补集秩、非线性 50 维、教师平滑及先重建秩再重评分。按每折 n 加权。Fixed 为固定参数，其他有多选项的模型由四折内层误差选择。ReScoreRank 与 ReScorePath 分别用训练秩和通路误差选视觉正则，先重建秩再 ssGSEA，Raw、Refit、Residual 为直接评分、从评分回归目标及回归直接预测残差。TaskScore、TaskRank 和 Axis 系列是下文的多任务核对照。 |

### 代码中的对照名称与适配差异

- **Direct** 保持两路视觉核及其正则搜索完全一致，仅输出直接结果。**DirectSearch** 用训练留一损失选择 7 种视觉组合的线性和 5 个 RBF 宽度，共 42 个核，每个 13 个正则。**DirectPerTask** 按通路分别定惩罚。**Matched50** 与 **Matched50Equal** 用标签 Gram 替换全基因秩 Gram，分别取 0.004 和 0.002。**StackRanks** 是相同两套删除下的普通秩残差堆叠。**RankSpan** 只保留标签和来源列空间，**RankBlock** 去掉正交补间的交叉项。**Rotate** 固定标签及来源线性关联、旋转其余患者方向，保持二阶矩但不再对应真实的秩向量。
- **GlobalCov** 和 **BagContrast** 使用同一批图块的无序协方差，分别直接回归和加秩校正。**Shuffle** 在每张切片同度数结点间置换图块与物理位置的对应。**HistoKernel** 按[原文](https://arxiv.org/html/2408.05195v1)计算图块高斯内积和分布距离的核，内层宽度为 5、10、20，含对角项。每人固定抽取 512 个图块，与 Cov512、MeanSD512 使用相同样本。
- **mean / attn / var / query / top** 共享 128 维图块层，依次为均值、门控注意力、加权离散度、每条通路独立注意力、[HE2RNA](https://www.nature.com/articles/s41467-020-17678-4) 式可变 top-k。var 拼接加权标准差。top 保留有符号输出。训练每轮重新抽 1,024 个图块，测试使用完整切片。AdamW，学习率 0.0002，批量 32，前四个 16 轮，top 为 32 轮。与全图块核方法的训练访问预算不同。
- **summary / compact** 采用 [SEQUOIA](https://www.nature.com/articles/s41467-024-54182-5) 的局部与全局摘要混合思路，每片 100 个聚类中心，25 次迭代。从头预测 50 项，不使用原论文检查点或预训练。两个版本分别是原中心、6 层 16 头、3 轮及折内标准化中心、2 层 4 头、6 轮。
- **Align / AlignType** 参考 [Winter 等](https://arxiv.org/html/2606.29949v1) 的对齐与检索。采用训练图像核坐标和基因秩核坐标做残差 MLP 对齐，温度 0.07，纯配对 100 轮，或 0.15 的 COAD/READ 组内软正例、10 轮。输出为 5 近邻逆距离、温度 0.1 全参考库软检索及对齐后的岭读出。没有使用 THREADS、BulkFormer 或论文检查点。**Bridge** 则直接用图像回归训练秩坐标。所有神经模型按预设三个种子平均预测。
- **Global / Mean / Profile / NeighborSD / Profile+Neighbors / Oracle** 在本次共同预测器上重做风险比较。Global 用训练折外逐通路绝对误差，Mean 树含通路、该项预测和患者总体幅度等，Profile 加入完整预测，Profile+Neighbors 再加 10 和 30 个近邻的分歧、偏差和相似度，NeighborSD 单用 30 邻居的通路离散度。Oracle 只在评估时使用真值。free 为独立选择，pairs 在患者内按距训练中位数的幅度相邻成对选一，pairs+quota 再用网络流固定折内通路入选次数。配额取整独立于真实误差。在配额条件下 Global 的目标对所有可行分配相同，具体名单由求解器的平局处理决定，不对这一行作性能推断。旧 B1-0 的 TITAN 预测器、邻居定义和内层折不同，不能混成同一张比较表。
- **TaskScore / TaskRank / AxisScore / AxisRank** 只在 410 人上作事后开发对照。参考[多任务核回归](https://jmlr.org/papers/v6/evgeniou05a.html)，以 $Y^\top Y$ 或 $Y^\top R Y$ 的特征向量定义通路方向。Task 将特征值取 0、0.25、0.5、0.75、1 次幂并归一化到均值 1，记为 $w$。各方向的等效视觉正则为 $\lambda/w$，权重为零的方向不预测偏移。幂次与 13 种 $\lambda$ 组合共 65 项，用训练内四折选择。Axis 沿同样的基底逐方向用解析留一误差选择正则。结果与折内拟合的通路校正、秩校正和直接回归同表保存。
- **image / reconstruct / guided** 仅在 410 人上补充比较，借鉴 [PathLUPI](https://github.com/ChengJin-git/PathLUPI/tree/main/models/PathLUPI) 的分子重建和特征一致性。用相同的 100 个聚类中心和四头注意力比较纯图像、额外重建秩坐标、再加入训练期 RNA 引导的注意力。只从训练 Gram 矩阵取得秩坐标，预测时只保留图像分支。以回归替代分类，没有使用原版的逐集合基因向量或 RRT。该对照检验这一机制，不能视作原论文性能。

## 数据署名

TCGA 数据来自 The Cancer Genome Atlas Research Network。CPTAC 采用 [TCIA 数据集条目](https://doi.org/10.7937/TCIA.YZWQ-ZZ63) 与 [LinkedOmics 结肠癌数据](https://linkedomics.org/data_download/CPTAC-COAD/)。Data used in this publication were generated by the National Cancer Institute Clinical Proteomic Tumor Analysis Consortium (CPTAC). UNI2-h 的预计算图块遵循[数据卡](https://huggingface.co/datasets/MahmoodLab/UNI2-h-features/blob/main/README.md)所列非商业学术研究条款。项目不提供这些资源的再分发。

OpenAI Codex（GPT-6）参与研究设计、代码、实验执行、统计和文档整理。研究工作流参考文献为 T. Kassis, V. Agarwal, Y. He, D. Patel and A. M. Brueckner, [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://arxiv.org/abs/2609.00065), arXiv:2609.00065, 2026. DOI [10.48550/arXiv.2609.00065](https://doi.org/10.48550/arXiv.2609.00065).
