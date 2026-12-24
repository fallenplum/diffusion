# B1-0 数据来源、偏差和复现

## 文件来源与核验

原包内 check.py、test_check.py、requirements.txt 及 README.md 保持原样，位于 code 目录。工作区的 .git 未能识别为有效仓库，通过 .git_local 只读检查到 research/ranking-damage-phase-a，提交 f97576e，存在原有暂存、未暂存和未跟踪内容。未切分支，本地未解析到参考提交 c85471df。用历史工作树和审计哈希确认输入，不声称在参考提交上执行。

| 用途 | 本机来源 |
|:--|:--|
| TITAN | E:\diffusion_phase6a_titan\server_cache_v1\patient_representations.npz |
| 固定五折 | phase-m3r/outputs/phase_m1r/fixed_patient_folds.csv |
| Hallmark | .worktrees/phase-m2r2/src/phase_m2/metadata/mmp_hallmarks_signatures.csv |
| RNA | data/data_8/coadread_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt |
| 审计分组 | 同一数据集的 data_clinical_patient.txt 和 data_clinical_sample.txt，仅读 verification.json 中列明的字段 |

- TITAN 直接使用 native。Phase6A 历史提取将每名患者的切片向量等权平均后归一化，519 张切片得到 512 个患者向量。副本与源文件、Phase6A validation.json 的 SHA-256 一致。未使用投影语义、临床特征或 RNA 作为 Ridge 输入。
- RNA、TITAN、Hallmark 与 reports/phase7_p0_biology_prompt_audit/manifest.json 中记录逐字节一致。M3R 的 Hallmark 表与所用副本解析后相同。折表原文件 SHA-256 与 reports/semantic_b0b7/P0_HISTORICAL_BASELINE_BRIDGE.json 一致。verified_inputs.json 中折表的 phase7_match 为 false 是因为 CRLF 换行，规范化成 LF 后 fold_lf_sha256 与 Phase7 的 273ec884… 完全匹配。保留原表顺序。
- 历史 M1R 入组条件涉及终点有效性，原折按癌种及事件状态分层。本次复用既定队列及仅有 patient_id、fold 两列的表，不读取生存标签，不重新分层。外推时需考虑历史入组选择。
- COAD/READ 来自 CANCER_TYPE_ACRONYM。按 SAMPLE_ID 精确匹配原发样本，确认 SAMPLE_TYPE 为 Primary。来源中心用 TISSUE_SOURCE_SITE_CODE，组织部位用 TUMOR_TISSUE_SITE。仅在结果审计中使用。分组文件的 ALL_STRATA 是分层后按人数合并，singletons 为所在层只有一人的患者数。个别中心仅列总人数至少 10 的合并值，避免报告小层结果。联合分层 TSS_by_pattern 属补充诊断。
 
## RNA 处理

原始文件为批次归一化 RSEM，首两列为 Hugo_Symbol 和 Entrez_Gene_Id，592 个样本无重名、无重复患者。512 人的 613,872 个非有限位置均为字面 NA，符合 203 × 3,024 的同一缺失矩形。完整的 592 列也只有两种模式，队列外 80 人有 24 人同模式。只用队列外列的 NA 标记固定基因行，随后确认全表共同区域有限。直接复制对应原始数据行，未改写表达值。保留全部 167,186 个有限负值，最小值为 −0.96417865。没有按零处理缺失、跨患者插补、对数变换或训练折特征筛选。缺失机制未确定，不能据此确认技术批次。

原始全表有 13 个空基因名和 7 个重复符号。共同区域仅有 6 个空名和 5 个重复符号，按原脚本在每位患者内按符号取均值。保留匹配到的 4,013 个 Hallmark 基因，其中 1,624 个属于多条通路。pathways.csv 中 raw_matched 为未取交集前覆盖，matched 为最终覆盖，六个方法列对应 512 人在 k=25 时各通路入选总次数。

## 固定实验与核查

1. 按原版 test_check.py 和 check.py demo 的顺序先做模拟自检。模拟结果只用于校验。
2. 原版 prepare 使用 GSEApy 1.3.2，样本内 rank、correl_norm_type=rank、weight=0.25、permutation_num=0、seed=42，取 raw ES。首例独立复算通过。补充核查从原始文件按缺失标记和行顺序恢复各折首位患者的输入，检查两列基因标识并逐人重算。Entrez ID 不能假定唯一。
3. 原版 run 使用患者外五折，每个外训练集 KFold 内四折打乱，种子 42–46。每次在参照分区内按通路计算均值和总体标准差，将 L2 归一化的病理向量送入多输出 Ridge（alpha=1，Cholesky）。按余弦相似度取训练邻居。误差回归只用内折外绝对误差，HistGradientBoostingRegressor 的通路编号为分类变量，迭代 70 次，至多 9 个叶节点，最小叶样本数 75，L2 为 3，禁用早停。最终模型用完整外训练集预测外测试集。测试患者的真实分数仅供评估和 Oracle。
4. 保留误差评分最低的 k 项，平分按原通路列顺序。交换期望为逐项绝对误差乘同折或同层该项的入选频率，再求和除以 k。同掩码对照用外训练集通路中位数。R² 为 1 减折外标准化残差平方和除以折外相对各折训练均值的标准化真值平方和。extremes.csv 中无未保留项时对应 MAE 留空。
5. verification.json 记录重放全部 144 行风险表与 R² 的数值检查，入选频次逐项一致。独立目录重新从原始输入执行，3 张原始 CSV、3 张补充 CSV、3 个 JSON 逐字节一致，配对文件哈希相同。复跑共 55.56 秒，不计入首轮耗时。
6. timing.csv 保留各步骤实测时长。preflight 初次报出折表原始哈希差异和非有限值，panel 初次计数时末列含换行符，audit 初次假设 Entrez ID 唯一。修正后三项均通过。补充审计在最终版按折汇总组内交换，单列中心仅给合并结果。主实验脚本与参数未改动。环境与哈希见 verified_inputs.json。

## 本地复现

在仓库外新建隔离环境，按 verified_inputs.json 中的版本安装依赖，保留仓库原 zip 和上述相对路径。进入本结果包的 code 目录后，在 PowerShell 中运行以下命令。最后一个参数应为尚不存在的仓库外本地目录。脚本会生成含患者信息的中间文件，勿将该工作目录提交或外发。

```powershell
python -m pip install -r requirements.txt
python reproduce.py 'D:\develop\diffusion' 'E:\diffusion_phase6a_titan\server_cache_v1\patient_representations.npz' (Join-Path $env:TEMP ('B1_repro_' + [guid]::NewGuid()))
```

main 目录保存原始聚合 CSV，audited 目录保存扩展审计。交付压缩包仅含聚合结果、说明、校验信息、脚本及模拟自检日志。没有原始患者表、配对缓存或逐患者预测。
