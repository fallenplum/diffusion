# 给桌面 Codex 的 B1 快检任务

在 fallenplum/diffusion 已有工作环境执行，参考 research/qpr-fusion-v1 分支 c85471df。先检查当前分支与未提交内容，勿覆盖既有实验、删除缓存或自动推送。只使用已经授权的本地数据。先在临时目录运行本包自检，之后跑真实 CRC。脚本是研究筛查工具，不能当作临床工具或已完成的论文方法。

## 1　先锁定问题

输入只有患者的 H&E 全切片特征，推理时整份 bulk RNA 不可用。先用固定多输出 Ridge 估计 50 项 Hallmark ssGSEA 分数。已知通路身份和全部 50 个预测值后，参考队列中形态相似患者的真实通路分歧能否进一步判断哪 25 项更容易补错？先锁定 25 项为主结果，同时展示 10、40、50 项。不要按结果改变主指标。

拟检验机制是相似病理可以对应不同的分子状态。对某条通路，如果形态邻居之间真实分数相差大，或邻居均值与直接预测冲突，或许应降低该项可信度。它也可能只反映邻域偏差、模型欠拟合、取样部位、组织来源和批次。即使有效也不能据此识别生物学上绝对不可恢复的成分。

## 2　复用数据与检查接口

- 读 scripts/phase6a_titan_semantic_preflight.py 与 reports/phase6a_titan_semantic_preflight/RESULTS.md。定位本地 patient_representations.npz，需要 patient_ids 和 native。主实验用冻结 TITAN 原生患者向量。若缺缓存，优先按现有代码定位本机或服务器镜像。若只能用 CONCH，按每张切片 patch 均值再按患者等权平均，单独注明替代输入。不得用临床、真实 RNA 或生存标签得到的表征作为输入。
- 读 src/phase_m2/data.py、src/phase_m1r.py 及 outputs/phase_m1r/RESULTS.md，查找本地 outputs/phase_m1r/fixed_patient_folds.csv。该文件可能未入 Git。优先恢复有依据的原划分，核对患者和历史校验值。若原折完全不可得，可另建固定种子的患者五折用于探索，记录原因并标为新划分，不能冒充历史五折。禁止按切片分折。
- RNA 来自 data/data_8/coadread_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt。核对列名、原发肿瘤后缀、重复样本、负值、非有限值与基因名称。基因集用 src/phase_m2/metadata/mmp_hallmarks_signatures.csv，核对 50 列并保留交叉成员。不要用历史模型经过训练折筛选的 Top512 或随意删除重叠基因。已有 Hallmark token 不等于实测 RNA 的 ssGSEA 标签。
- 默认精确匹配 512 名患者，任何不一致先输出原因。不要把正常组织充当原发肿瘤。脚本用受试者内表达排序、重复基因符号求均值、raw ES。对 RNA 缺失或特殊编码先根据实际格式核查，不用全体患者中位数插补。需要变更匹配与预处理时单独记录。若只得到较小完整交集，先核对原因、固定交集，重新导出本地一致的 cache 和 folds，用 --expected 指定实际人数。不得静默删人。
- 记录环境、数目、输入摘要哈希、每条通路基因覆盖和抽样复算。脚本对首个样本做独立 ES 一致性检查。CPTAC 不参与本轮开发、调参和归一化。

## 3　执行顺序

在现有隔离环境内运行。以下 PowerShell 变量由 Codex 根据实际路径设置。$repo 是仓库根目录，$cache 是病理缓存文件路径，$folds 是折表路径，$rna 是表达矩阵路径，$work 是仓库外新建的本地输出目录。在解压目录执行。

```powershell
python -m pip install -r requirements.txt
python test_check.py
python check.py demo
$genes = Join-Path $repo "src/phase_m2/metadata/mmp_hallmarks_signatures.csv"
python check.py prepare --cache $cache --folds $folds --rna $rna --genes $genes --out "$work/paired.npz"
python check.py run "$work/paired.npz" "$work/main"
```

run 使用新输出目录，重跑时更换目录名。两个测试只生成模拟数据。真实结果须由 prepare 和 run 新生成。若缓存存在格式差异，允许写最小适配脚本，保留原文件并核对映射顺序。禁止在 Git 中提交患者标识、输入表、配对缓存或逐患者预测。

## 4　比较与判读

五个外折逐折测试。每个外折的训练集再分四折，用内层折外预测构造误差监督。每个样本的标签标准化与邻居均不接触该样本及其所在验证折。最终在整个外层训练集拟合 Ridge 后预测外层测试集。基础模型超参数固定，未充分调参，结果只能用于决定研究投入。

- Global 取训练内部折外平均绝对误差最低的固定通路名单。
- Mean 使用通路编号、该通路预测分数及变换、全体预测的几个统计量。Profile 再加完整 50 维预测向量。两者均不看额外图像邻域信息。
- NeighborSD 直接按 30 个训练病理邻居的实测通路分歧排序。
- Profile+Neighbors 为主候选。与 Profile 使用相同误差回归器，加入 10 和 30 个训练邻居的分歧、邻居均值与 Ridge 预测之差、平均相似度。
- Oracle 使用真实误差排序，仅表示事后理论空间。无须训练，不参与模型选择。误差由随机波动产生时 Oracle 也会非常好。
- 同一预算内所有方法共用预测值。gain 都是对照误差减当前误差，正数代表改善。gain_vs_swap 用外折内整份名单随机置换的精确期望，包括置换的不动点。若掩码矩阵为 M，患者 i 的打乱风险期望为各项实际误差乘对应列的平均入选率、求和再除以 k。该量用于诊断，不是 p 值。
- gain_vs_median_same_mask 检查相同保留项是否真的比训练集通路中位数更准。quality.csv 给出相对于折内训练均值的各通路样本外 R²。selection_counts.csv 检查每条通路被选几次。保留比例不是置信区间覆盖率。
- 在主结果之外检查仅保留一般水平病例的风险。建议按训练分位数定义上下各 10% 的极端真实分数，汇报这些位置的保留率和误差；真实值仅用于结果审计。按 COAD、READ 及样本量允许的组织来源分组，检查患者间交换名单在组内是否仍有效。没有元数据时显式列为未检验，不要自行推测组织来源。

## 5　交付给研究者

输出一个简洁 RESULTS.md 和原始聚合 CSV。给出 k=25 的完整主表、五折差值、其余 k 的方向、每通路 R² 与入选频次、数据核验和任何偏差。检查 k=50 所有方法的 MAE 相同，Global 的交换收益为零，Oracle 不劣于其他排序。返回真实耗时和实际使用的患者数。

若主候选能持续降低相对于 Global、Mean、Profile 和名单交换的误差，并在同一掩码下优于中位数，再投入方法开发与独立外测。若仅赢 Global 或仅赢交换检验，应把结果归为预测值可以解释或额外信息尚不明确。若近邻策略无改善，仅否定该候选在该设置下的增益，不证明所有图像信号不存在。不要自动启动 B2、补训练重型模型或遍历大量超参数后只汇报最优数字。

## 相关工作

- https://doi.org/10.64898/2026.10.23.760875 （空间转录组误差与预测均值，邻近任务）
- https://github.com/ratschlab/uncertainty-vst-2026 （作者基准代码）
- https://arxiv.org/abs/2603.26071 （MUST，共享与特异表征分解）
- https://arxiv.org/html/2605.11622v1 （RNA-FM，不确定性实验见附录 F）
