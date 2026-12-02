# Awesome LLM Post-Training RL

**中文** | [English](README.md)

> 一个目标，三条主线，122 条 delta：从 REINFORCE 到 2026 年 GRPO 变体群的谱系。

2024 年 2 月 GRPO 出来之后，截至 2026-10，名称里带 G 的变体超过四十个；DPO 的变体数量是它本身的十倍以上。任何想入门的人遇到的第一个问题不是「哪篇论文最重要」，而是「这些论文彼此是什么关系」——为什么 GRPO 之后会冒出这么多 G，为什么 2025 年被舍弃的 critic 在 2026 年又被重新引入。
这份清单的回答是：把它们折叠回同一个目标 $J(\theta)=\mathbb{E}_{\tau\sim p_\theta}[R(\tau)]$，然后只问一句——它改了 $J$ 的哪个因子、为什么改、付了什么代价。

> **配套教程即将发布**：正文与图中的章节号（「第一章」…「第四章」等）指向即将发布的配套教程（将置于 `docs/`）；当前版本可先按本 README 的族结构阅读，教程发布后补交叉链接。

> **数据截至**：文献收录至 2026-10（最新编号 2610.13015）；数据快照 2026-12-02。

表里 119 个 arXiv 编号都能回到 `arxiv.org/abs/<id>` 核对；`✓` 是逐篇抽验过的 104 条，`◆` 是只核过标题的 17 条，`无` 是早于 arXiv 惯例的 1 条。

## 目录

- [谱系图](#谱系图)
- [三条主线怎么分](#三条主线怎么分)
- [怎么读这张表](#怎么读这张表)
- [主线一：在线策略梯度](#主线一在线策略梯度)
- [主线二：离线偏好优化](#主线二离线偏好优化)
- [主线三：拒绝采样与专家迭代](#主线三拒绝采样与专家迭代)
- [横切面：奖励从哪来](#横切面奖励从哪来5-条)
- [三次回摆](#三次回摆)
- [论文库（110 篇精读）](#论文库110-篇精读)
- [已有榜单与综述：能用什么，不能用什么](#已有榜单与综述能用什么不能用什么)
- [引用陷阱](#引用陷阱)
- [贡献与许可](#贡献与许可)

## 谱系图

![总谱系](figures/fig1.svg)

三条主线画在同一张图上：主线一（在线策略梯度，REINFORCE → PPO → GRPO）、主线二（离线偏好优化，DPO 与六群）、主线三（拒绝采样与专家迭代，只换数据来源不改梯度），横切面是从人类标注到 RLVR 的奖励来源切换。总谱系画到 GRPO 为止，GRPO 之后的改进面在图 4 与 F2–F6 各表展开。其余五图各管一个主题：图 2 七段演进与三次回摆、图 3 锚点 + delta 记法、图 4 GRPO 之后的五个改进面、图 5 clip 的四情形、图 6 DPO 省掉了什么；均在 [`figures/`](figures/)，提供 SVG、PNG、draw.io 三种形态。图中章节号指向即将发布的配套教程。

## 三条主线怎么分

判据只有一条：**奖励是否进入梯度**。进入（哪怕只进基线）是主线一；进损失、采样循环被消去是主线二；只决定哪些样本进下一轮监督训练、根本不估计 $\nabla_\theta J$ 是主线三。

| 主线 | 判据 | 本仓库覆盖 |
|---|---|---|
| 主线一 在线策略梯度 | 奖励进基线或进优势，估计 $\nabla_\theta J$ | F1–F6，54 条 |
| 主线二 离线偏好优化 | 奖励进损失，采样循环被消去 | F7，53 条 |
| 主线三 拒绝采样与专家迭代 | 奖励只决定样本去留，梯度是纯监督的 | 10 条，含树搜索格 |
| 横切面 | 不回答「怎么优化」，回答「奖励从哪来」 | F8，5 条 |

三个跨界点单独标：SPIN 同时属于 F7 的 B4 群与主线三（自采样自筛选），TreePO 同时见于 F4 与主线三的树搜索格，ReST-MCTS\* 同时属于主线三与树搜索格。谱系图允许双重登记，前提是两处各自写明归属理由、不重复计数。

## 怎么读这张表

| 记号 | 含义 |
|---|---|
| `主` `分` `尾` | 改变主轴 / 分支出 / 长尾实证 |
| `✓` | 读过该文方法节，公式与描述对应（104 条） |
| `◆` | 只核过 abs 页标题，机制描述转引自其他已核来源（17 条） |
| `无` | 无 arXiv 版，或只有会议/期刊版（1 条） |
| 某列 `—` | 该维度暂缺可靠依据，宁缺毋滥（现集中在 F5 长尾条目的动机列），欢迎按 CONTRIBUTING 补齐 |

`✓` 与「精读」是两个口径：`✓` 只要求抽验方法节、公式与描述对应；「论文库」是按官方 HTML 通读全文的清单。两个集合不重合：主线三有 9 篇（STaR、RFT、ReST、ReST^EM、ReST-MCTS\*、LATS、TreeRL、Tree-GRPO、rStar-Math）抽验过方法节但未列入通读库。

## 主线一：在线策略梯度

这一条主线回答 $p_\theta(\tau)$ 怎么进梯度。它的历史可以切成两段：前一段是方差与稳定性工程（F1），后一段从 2024 年 GRPO 开始，是把 PPO 剩下的部件逐个拆开重估（F2–F6）。下表按族的提出时序排列，每族先给一段「为什么这一族存在」，再给清单。

### F1 脊线·从策略梯度到迁入语言模型（9 条）

这条线从 REINFORCE 开始：奖励由环境或规则给出，对参数不可微，对数导数技巧把它降级成权重，代价是整条轨迹的总回报原封不动进入梯度——方差随序列长度增长。此后所有工作都在处理这一条式子的方差与稳定性。
基线减常数不改变期望（第一章），TRPO 用信任域换取单调改进但每步要二阶信息（第二章），PPO 把信任域一阶化成 clip。第三章没有新算法：奖励从环境常量变成人类偏好后，学一个 RM、加一项 KL、把三段式管线固化；谱系图上从 PPO 到 InstructGPT 的箭头标的是「迁入」，不是「改进」。

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| REINFORCE `主` `无` | — | 对数导数技巧，无基线 | 奖励对参数不可微，无法反向传播；需要一个只靠采样就能构造的无偏梯度估计 | 整条轨迹的总回报原封不动进梯度，方差随序列长度增长，样本效率低 |
| [TRPO](https://arxiv.org/abs/1502.05477) `主` `✓` | 1502.05477 | 用 KL 信任域约束步长，PPO 的 clip 是对它的一阶近似 | 固定步长在策略更新上不稳定 | 每步解约束优化，二阶信息成本高 |
| [GAE](https://arxiv.org/abs/1506.02438) `主` `✓` | 1506.02438 | 优势估计，偏差-方差折中 | 单步 TD 偏差大、蒙特卡洛方差大，需要一个可调的偏差–方差折中 | 引入 λ 超参；依赖价值函数估计，critic 的误差会传导进优势 |
| [PPO](https://arxiv.org/abs/1707.06347) `主` `✓` | 1707.06347 | clip 比例替代 KL 约束 | TRPO 的约束优化要二阶信息、实现昂贵，需要能用标准一阶优化器训练的近似 | clip 是启发式约束，不保证单调改进；token 级比率的方差在长序列上累积（F4 重估的对象） |
| [Ziegler RLHF](https://arxiv.org/abs/1909.08593) `主` `✓` | 1909.08593 | 奖励换成学出来的 RM，并在目标里显式加 KL 惩罚 | 人类偏好无法直接当标量奖励，须先训 RM；KL 防策略跑离 SFT 分布 | 需三段管线（SFT→RM→RL），RM 误差直接进梯度 |
| [Stiennon 摘要](https://arxiv.org/abs/2009.01325) `主` `◆` | 2009.01325 | 把 KL 系数写进逐 token 惩罚项，规模化偏好训练 | 长文本生成里 RM 只给末端标量，KL 逐 token 约束可稳定长序列 | KL 系数对长度敏感，需按 token 数调 |
| [InstructGPT](https://arxiv.org/abs/2203.02155) `主` `✓` | 2203.02155 | 加 PPO-ptx：RL 目标里混入预训练对数似然 | 纯 RL 会让模型在非目标任务上退化 | 混入比例成为新超参，且需保留预训练数据 |
| [Anthropic HH](https://arxiv.org/abs/2204.05862) `主` `✓` | 2204.05862 | 迭代在线：每轮用当前策略重采偏好数据再训 RM | 离线 RM 与当前策略分布偏移，偏好信号失效 | 每轮都要人工标注，成本随轮数线性增长 |
| [WebGPT](https://arxiv.org/abs/2112.09332) `分` `◆` | 2112.09332 | 交互环境里用拒绝采样替代策略梯度更新 | 工具调用场景动作空间离散且需外部执行，梯度法不便 | 只做 best-of-n 式筛选，样本效率低 |

### F2 基线·去 critic：把基线换成采样统计（10 条）

2024 年的动因是成本：价值网络让显存和常驻模型翻倍。既然策略梯度只需要同状态下动作的相对好坏，就未必需要学一个网络来估基线。ReMax 用单条贪心样本的奖励，RLOO 用 k 次采样的留一均值，GRPO 用组均值并除以组内 std。
GRPO 保留 PPO 的 clip、去掉 critic，所以它是 PPO 的子节点，不是 DPO 的子节点——这也是它与离线轴的分界线。此后四十余个名称带 G 的变体，基本都在改这个除法与归一化的位置：除以 std 还是除以长度、组内还是全局、整组还是只留负样本。

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [ReMax](https://arxiv.org/abs/2310.10505) `主` `✓` | 2310.10505 | 基线 = 单条贪心样本的奖励 | 价值网络让显存与常驻模型翻倍，希望以最小代价去掉 critic | 每步需额外一次贪心解码；单样本基线噪声高于多样本均值 |
| [RLOO](https://arxiv.org/abs/2402.14740) `主` `✓` | 2402.14740 | 基线 = k 次采样留一均值 | critic 训练贵且不稳，希望不学网络就得到无偏基线 | 每 prompt 需 k 次采样，采样成本随 k 上升；整条回答当一个动作，无 token 级信用分配 |
| [GRPO](https://arxiv.org/abs/2402.03300) `主` `✓` | 2402.03300 | 基线 = 组均值，且除以组内 std | LLM 场景下 PPO 的价值网络使显存与训练成本翻倍；同题组内的相对好坏已足够估计优势 | 除以组内 std 与长度归一引入统计偏置（Dr.GRPO 纠正）；每 prompt 需多条采样，全对/全错组优势为零 |
| [Dr.GRPO](https://arxiv.org/abs/2503.20783) `主` `✓` | 2503.20783 | 去掉 std 与长度项，纠统计偏置 | GRPO 的长度归一与 std 归一带系统偏置：鼓励更长的错误回答、按难度错误加权 | 去掉归一后优势尺度随任务奖励分布变化，学习率等超参需重调 |
| [REINFORCE++](https://arxiv.org/abs/2501.03262) `分` `✓` | 2501.03262 | 基线不取组内均值，改在全局 batch 上做优势归一化 | 组大小受显存限制，组内均值方差仍高；全局归一化可利用整个 batch 的统计 | 跨 prompt 归一化引入 prompt 难度耦合，简单题与难题优势不再可比 |
| [LOOP](https://arxiv.org/abs/2502.01600) `分` `✓` | 2502.01600 | 留一均值做基线，但把 PPO 的 clip 保留回来 | 纯 RLOO 无 clip，更新步长不受控；LOOP 认为 clip 是必要的稳定器 | 又回到 token 级重要性比的 off-policy 校正问题，GSPO 后来指出其病态 |
| [NSR](https://arxiv.org/abs/2506.01347) `分` `✓` | 2506.01347 | 只对负样本组做强化，正样本组不更新 | 正样本已能解出，继续强化只增熵；负样本才是能力边界 | 丢掉正样本的梯度，收敛依赖负样本质量与配比 |
| [RLOO on deep research](https://arxiv.org/abs/2510.15862) `尾` `✓` | 2510.15862 | 不改目标，做场景实证并把收益归因到 on-policy 性 | 多轮检索任务上 RLOO 与 GRPO 差异被观察到，需要解释 | 结论是场景相关的，不能外推为普遍优劣 |
| [Shrinkage Baselines](https://arxiv.org/abs/2511.03710) `尾` `✓` | 2511.03710 | 基线用 James-Stein 收缩，在两层（样本内与样本间）各做一次留一 | 样本少时留一均值噪声大，收缩可向全局均值借力 | 收缩强度是新的超参，且需估计组间方差 |
| [Instance-Level Sampling](https://arxiv.org/abs/2511.22177) `尾` `✓` | 2511.22177 | 每个上下文单独调度采样条数与基线，而非全 batch 统一 $G$ | 不同 prompt 的奖励方差差很多，统一 $G$ 在易题上浪费、难题上不足 | 需要在线估计每个 prompt 的方差，调度本身引入开销 |

### F3 critic·2025 年之后：critic 为什么回来（5 条）

去 critic 在短链任务上成立，长链推理上优势的方差重新变大。这一族记录的是 2025 年的回摆：被舍弃的部件以更高代价回来了。
VinePPO 用蒙特卡洛回报诊断 value net 估得不准，VC-PPO 加价值校准并把 GAE 的 critic λ 与 policy λ 解耦，VAPO 把长度自适应 GAE 与自适应 KL 固定成范式。读到这一族时要注意：它不是「critic 更好」，而是「critic 是否值得」随任务长度改变。

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [VinePPO](https://arxiv.org/abs/2410.01679) `分` `✓` | 2410.01679 | 蒙特卡洛回报替代 value net | 价值网络在长推理链上估不准优势，信用分配错位；用蒙特卡洛回报诊断并替代 | 每个中间状态要多次 rollout，采样成本成倍增加 |
| [VC-PPO](https://arxiv.org/abs/2503.01491) `分` `✓` | 2503.01491 | 加价值校准（value pretraining + calibration）并把 GAE 的 critic/policy λ 解耦 | 长序列上 critic 输出与真实回报尺度不一致，校准后才敢用它当基线 | 校准依赖额外价值预训练数据，且解耦 λ 是两组超参 |
| [VAPO](https://arxiv.org/abs/2504.05118) `分` `✓` | 2504.05118 | 长度自适应 GAE + 自适应 KL | 去 critic 路线在长链上遇到方差瓶颈；把价值校准、长度自适应 GAE 与稳定 KL 系统修复，证明 value-based 路线的上限 | 重新引入价值网络与校准成本，显存与管线复杂度高于去 critic 路线 |
| [PF-PPO](https://arxiv.org/abs/2409.06957) `分` `✓` | 2409.06957 | 在 PPO 更新前按 RM 置信度过滤样本 | RM 在分布外样本上噪声大，错标样本进梯度会带偏策略 | 过滤阈值决定有效样本量，过严会让训练停滞 |
| PSGPO `尾` `◆` | — | 把过程监督的步级信号接入策略梯度的优势项 | 结果奖励太稀疏，步级监督能提供更密的信用分配 | 过程标注成本高，且步级信号与终局奖励可能冲突 |

### F4 轨迹与裁剪·长序列上，token 级比率撑不住了（17 条）

GRPO 去了 critic，却把 PPO 的 token 级重要性比留在原地。序列一长，比率的方差按长度累积，硬 clip 在两个方向上都开始出错：该裁的没裁，不该裁的被裁。
DAPO 的四件套（非对称 clip、动态采样、token 级损失、超长整形）是在不改框架的前提下打补丁；GSPO 换了层级，把重要性比提到序列级；2026 年一族开始用软信任域替代硬 clip。这一族是全书条目最多的一族，因为 clip 是 PPO 留下的唯一一个「看起来不用改」的常量。

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [DAPO](https://arxiv.org/abs/2503.14476) `主` `✓` | 2503.14476 | 非对称 clip + 动态采样 + token 级损失 + 超长整形 | GRPO 放大到大规模训练时出现熵坍缩、零梯度样本与超长回答奖励噪声，需要在不改框架的前提下工程修复 | 四件套引入多组耦合超参（clip 阈值、过滤比例、超长缓冲），调参成本上升 |
| [GSPO](https://arxiv.org/abs/2507.18071) `主` `✓` | 2507.18071 | 序列级重要性比替代 token 级 | token 级重要性比在长序列与 MoE 上方差失控，硬 clip 误杀学习信号；奖励是序列级的，比率也应在序列级 | 序列级比率损失 token 级信用分辨率；clip 范围需按序列口径重调 |
| [CISPO](https://arxiv.org/abs/2506.13585) `主` `✓` | 2506.13585 | 只夹重要性权重本身，不对梯度做 min 截断 | 硬 clip 让越界 token 梯度归零，长推理里丢失大量学习信号 | 权重仍被截，等价于给离策略 token 降权而非丢弃，收敛速率依赖阈值 |
| [GMPO](https://arxiv.org/abs/2507.20673) `分` `✓` | 2507.20673 | token 级比率取几何均值再进目标，替代算术均值 | 算术均值被少数离群 token 主导，长序列上方差大且易崩 | 几何均值对极端小值敏感，需防下溢 |
| [SAPO（soft gating）](https://arxiv.org/abs/2511.20347) `分` `✓` | 2511.20347 | 用 sigmoid 软门控替代硬 clip | 硬 clip 在边界处梯度不连续，软门控让越界样本仍有降权梯度 | 门控温度成为新超参，过软等于不裁剪 |
| [LUFFY](https://arxiv.org/abs/2504.14945) `分` `✓` | 2504.14945 | 在 on-policy 采样里混入外部强模型的 off-policy 轨迹，加重要性校正 | 纯 on-policy 在难题上永远采不到成功样本，学不动 | off-policy 轨迹分布与当前策略偏离，校正方差大 |
| [TreePO](https://arxiv.org/abs/2508.17445) `分` `✓` | 2508.17445 | rollout 改成树搜索，多个分支共享前缀 | 长链推理前缀重复计算浪费算力 | 树结构使样本不再独立同分布，advantage 需按分支重算 |
| [ProRL](https://arxiv.org/abs/2505.24864) `分` `✓` | 2505.24864 | 周期性重置参考策略，延长训练轮数 | 固定参考策略在长训练后把策略拉回旧分布，探索被抑制 | 重置节奏是新超参，过频等于放弃 KL 约束 |
| [SAPO（single-rollout）](https://arxiv.org/abs/2608.19842) `尾` `✓` | 2608.19842 | 每 prompt 只采一条，用 token 级门控在单条内部做加权 | agent 多轮场景下每 prompt 多采样成本过高 | 单条无组内对比，advantage 只能来自 token 级信号 |
| [GRESO](https://arxiv.org/abs/2506.02177) `尾` `◆` | 2506.02177 | rollout 前先用估计的 pass rate 过滤 prompt，只对"可学"的题采样 | 全对/全错的题贡献零梯度，采样预算被浪费 | pass rate 估计本身要采样，冷启动阶段不准 |
| [DARS](https://arxiv.org/abs/2508.13755) `尾` `◆` | 2508.13755 | 难题分多阶段加采样，按当前成功率动态分配 rollout 预算 | 固定采样数在难题上不足、易题上冗余 | 阶段划分与预算规则是新超参 |
| [Pass@k Training](https://arxiv.org/abs/2508.10751) `尾` `◆` | 2508.10751 | 直接用 pass@k 的估计当奖励，替代 0/1 规则奖励 | 0/1 奖励在难题上几乎恒为 0，无梯度；pass@k 提供连续信号 | pass@k 估计需多次采样，且与"单次正确"目标不完全一致 |
| [GPPO](https://arxiv.org/abs/2610.13015) `尾` `✓` | 2610.13015 | 把裁剪位置与裁剪粒度当二维设计空间，统一各家变体 | 各变体只在某一维上改动，缺少统一坐标系 | 框架本身不产生新算法，只做归类 |
| [iGRPO](https://arxiv.org/abs/2602.09000) `尾` `✓` | 2602.09000 | 用上一轮的 best-of-n 结果构造新一组再采样，迭代组内对比 | 单轮组内样本质量差，难题组内全错 | 迭代增加轮数，且自我反馈可能自我强化错误 |
| [CATPO](https://arxiv.org/abs/2606.08346) `尾` `✓` | 2606.08346 | 引入课程式难度调度与树搜索 critique 增强 | 固定难度分布下策略停在平台期 | 课程节奏与 critique 质量耦合，实现复杂 |
| [RGRA](https://arxiv.org/abs/2603.18756) `尾` `✓` | 2603.18756 | 组内奖励按难度重分配，改变 advantage 的分组口径 | 组内全对/全错时标准差退化，重分配可制造对比 | 重分配规则偏向人为设计，可能引入新偏置 |
| [FIPO](https://arxiv.org/abs/2603.19835) `尾` `✓` | 2603.19835 | 用未来 KL 影响给 token 加权，前移信用分配 | 末端奖励对早期 token 的信用分配太弱 | 未来 KL 需额外前向计算，成本随长度上升 |

### F5 奖励与优势·不动采样，只动信号（9 条）

与 F4 的分工是：F4 动采样与信任域，F5 不动采样，只动奖励信号与优势归一化。同一批轨迹，怎么算优势、怎么归一、要不要加长度惩罚或熵奖励，会改变梯度的形状而不改变采样的分布。
族内分歧集中在两处：优势该在组内标准化还是全局标准化（跨 prompt 的难度耦合），以及长度项该进奖励还是进损失——后者直接决定了长回答是被鼓励还是被惩罚。

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [KTAE](https://arxiv.org/abs/2505.16826) `分` `◆` | 2505.16826 | 在组内 advantage 之上叠加 token 级关键度打分（Fisher 精确检验 + TF-IDF 式权重） | — | token 级打分依赖统计构造，超参多且需按任务调 |
| [Bregman PO](https://arxiv.org/abs/2602.04380) `分` `✓` | 2602.04380 | 把 KL 换成一般 Bregman 散度 $D_\phi$，散度由学出来的镜像映射定义 | — | 镜像映射要学（作者自述精度增益仅 +0.3~0.7，主要收益在方差与效率） |
| [ASPO](https://arxiv.org/abs/2508.19201) `尾` `◆` | 2508.19201 | 不改奖励函数，直接把一个受控偏置加进 advantage，并夹在 $\pm k A$ 内 | — | 偏置强度 $\delta$ 与夹取系数 $k$ 是两组新超参，偏置方向需先验 |
| [CHORD](https://arxiv.org/abs/2508.11408) `尾` `◆` | 2508.11408 | 在 GRPO 损失旁挂一项 SFT 辅助损失，权重由全局系数 $\mu$ 与 token 级函数 $\phi$ 动态给 | — | 两套权重函数要调，SFT 数据分布与 RL 采样分布不一致 |
| [PAPO](https://arxiv.org/abs/2507.06448) `尾` `◆` | 2507.06448 | 多模态场景下在目标里加 mask KL 与两项熵正则，奖励含感知对齐项 | — | 感知项需视觉标注或对齐模型，多模态专用 |
| [Posterior-GRPO](https://arxiv.org/abs/2508.05170) `尾` `◆` | 2508.05170 | 用对比式过程奖励模型给推理过程打分，只对成功过程发奖励 | — | 过程奖励模型要单独训，且过程正确性判定本身有噪声 |
| [EDGE-GRPO](https://arxiv.org/abs/2507.21848) `尾` `◆` | 2507.21848 | 用 token 级熵作为额外优势来源，并对错误样本做引导纠错 | — | 熵与正确性可能冲突，纠错分支增加实现复杂度 |
| [GHPO](https://arxiv.org/abs/2507.10628) `尾` `◆` | 2507.10628 | 按 pass rate 判定难度，在难题上插入精修 prompt 做引导式模仿 | — | 精修 prompt 需外部生成，改变了输入分布 |
| [DRPO](https://arxiv.org/abs/2606.09821) `尾` `✓` | 2606.09821 | 用散度正则替代 DPPO 的二值 TV 硬掩码，保留信任域但软化约束 | — | 散度阈值与正则强度需联合调，软化后失去硬保证 |

### F6 结构·单轮假设失效之后（4 条）

前十章默认的训练单元是「一个问题、一条回答、一个终局奖励」。多轮对话、工具调用、代码仓库级任务把这个假设拆开：中间步骤没有标签，终局奖励稀疏，信用分配无处落脚。
SWE-RL 从最终 patch 能否通过测试反推整条轨迹，StarPO 把目标换成轨迹级期望奖励并在多步交互上做 PPO 式更新，GiGPO 把分组结构对齐到 episode 与 step 两层。这一族的方法数量少，但它们是主线一延伸到 agent 场景的入口。

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [StarPO / RAGEN](https://arxiv.org/abs/2504.20073) `分` `✓` | 2504.20073 | 目标从单条轨迹的奖励换成轨迹级 $\mathbb{E}[R(\tau)]$，并在多步交互上做 PPO 式更新 | 单步奖励无法表达"整条任务成功"，多轮里中间步骤没有标签 | 轨迹级奖励稀疏，长轨迹上信用分配困难 |
| [GiGPO](https://arxiv.org/abs/2505.10978) `分` `✓` | 2505.10978 | 在轨迹分组之外再加一层"同状态步"分组，做 episode 级与 step 级两层 advantage | 轨迹级分组在长轨迹上方差大，同状态下不同动作可互比 | 需要判定"状态相同"，前缀哈希或语义匹配都有误差 |
| [ARPO](https://arxiv.org/abs/2507.19849) `分` `✓` | 2507.19849 | 在工具返回后熵增的位置加密采样，并用熵增量做步级优势归因 | 工具调用后模型不确定性骤增，是学习信号最密的位置 | 熵阈值与加密倍数是新超参，采样成本上升 |
| [SWE-RL](https://arxiv.org/abs/2502.18449) `尾` `◆` | 2502.18449 | 软件演化数据 + 补丁相似度奖励 | 真实软件工程缺少大规模可验证奖励数据；开源软件演化史（issue/PR/补丁）是天然可用的监督来源 | 补丁相似度奖励不是执行验证，可能奖励形似而功能不对的补丁 |

## 主线二：离线偏好优化

### F7·DPO 与它的六个自由度（53 条）

DPO 用一步闭式重参数化把整个 RL 循环压成一个分类损失：不需要采样、不需要 RM、不需要 critic。代价是要一个参考模型，且训练数据与当前策略的分布会越走越远。
五十余个变体按「动哪个自由度」分成六群：目标形状（B1）、参考模型（B2）、粒度（B3）、采样回环（B4）、长度（B5）、多目标与安全（B6）。读这一族最快的方式是先看 B4——SPIN 自博弈、OAIF 自奖励、HPO 混合 RL，全都在把 DPO 接回采样循环，等于承认离线假设的尽头是在线。

**根｜离线轴的根：DPO 本体**

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [DPO](https://arxiv.org/abs/2305.18290) `✓` | 2305.18290 | 铰链换成 $\log\sigma$，并用闭式最优策略消掉奖励模型 | 铰链梯度稀疏；且希望保留 KL 约束的形式 | 需参考模型；分布偏移问题后来被反复批 |

**B1｜目标形状**

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [RRHF](https://arxiv.org/abs/2304.05302) `✓` | 2304.05302 | 用 RM 给多条候选打分，以排序铰链损失让概率序对齐分数序，绕开 PPO 采样循环 | RLHF 三段管线复杂且训练不稳，希望像 SFT 一样简单地做对齐 | 需外部 RM 给候选打分；排序信号粗，无 token 级信用分配 |
| [SLiC-HF](https://arxiv.org/abs/2305.10425) `✓` | 2305.10425 | 用铰链损失 + 交叉熵正则替代纯排序损失 | 铰链在排序正确后梯度为零，需交叉熵把概率往参考回答拉 | 正则系数 λ 需调，且与 SFT 目标部分重复 |
| [IPO / ΨPO](https://arxiv.org/abs/2310.12036) `✓` | 2310.12036 | 把 $\log\sigma$ 换成对"对数比之差"的平方损失 | $\sigma$ 形式在偏好数据确定性假设下有偏；平方损失给出一致估计 | 失去概率解释，且对噪声标签更敏感 |
| [CPO（对比）](https://arxiv.org/abs/2401.08417) `✓` | 2401.08417 | 在 NLL 上并联一项对比损失，让被拒回答的概率显式下降 | DPO 只压相对差，不压绝对概率，可能两个都升 | 两项权重需平衡，对比项对负样本质量敏感 |
| [KTO](https://arxiv.org/abs/2402.01306) `✓` | 2402.01306 | 用前景理论的效用函数替代 pairwise 差，只用单条样本的好/坏标签 | 偏好对标注昂贵，点式反馈（好/坏）更易得 | 丢失 pair 内的相对信息，效用函数含损失厌恶参数 |
| [GPO（广义）](https://arxiv.org/abs/2402.05749) `✓` | 2402.05749 | 把 $\sigma$ 与平方损失统一成 f-散度的广义形式 | 各变体看似不同，实为同一族的不同散度选择 | 抽象层高，具体任务仍需选散度 |
| [EXO](https://arxiv.org/abs/2402.00856) `✓` | 2402.00856 | 用噪声对比估计精确优化配分函数，避免 DPO 的近似 | DPO 用 $\pi_{\mathrm{ref}}$ 近似配分函数，理论上不精确 | 需额外负采样，训练成本上升 |
| [ULMA](https://arxiv.org/abs/2312.02554) `✓` | 2312.02554 | 混合 pairwise 偏好损失与点式（演示）损失 | 单一偏好信号覆盖不全，演示数据含额外信息 | 两类数据配比是新超参 |
| [VPO](https://arxiv.org/abs/2405.19320) `✓` | 2405.19320 | 把价值函数引入偏好优化，统一在线与离线 | 离线 DPO 无价值估计，在线化时无法复用 | 需训价值模型，回到 critic 成本 |
| [SimPER](https://arxiv.org/abs/2502.00883) `✓` | 2502.00883 | 用极简损失：只在被选回答上做相对惩罚，去掉超参 | DPO 的超参（β、参考模型）带来调参负担 | 极简形式在分布外泛化上缺少约束 |
| [DPO-Positive](https://arxiv.org/abs/2402.13228) `✓` | 2402.13228 | 在 logit 里加一项，压低被拒回答的绝对概率下界 | 观测到 DPO 会把被选与被拒的概率一起推高（失败模式） | 新项系数需调，过大导致过度惩罚 |

**B2｜参考模型**

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [ORPO](https://arxiv.org/abs/2403.07691) `✓` | 2403.07691 | 在 SFT 损失上加 odds-ratio 惩罚项，一阶段完成偏好对齐，去掉参考模型与独立对齐阶段 | SFT+DPO 两阶段成本高，且 SFT 阶段本身会抬高被拒回答的概率 | 惩罚强度 λ 需调；对齐混入 SFT 后数据配比与目标耦合 |
| [SimPO](https://arxiv.org/abs/2405.14734) `✓` | 2405.14734 | 用长度归一的平均对数似然作隐式奖励，去掉参考模型，并加目标间隔 γ | DPO 的隐式奖励与生成时用的长度归一似然不一致，且参考模型占显存 | 去参考模型失去 KL 锚，更易分布漂移；γ 与 β 需联合调 |
| [TR-DPO](https://arxiv.org/abs/2404.09656) `✓` | 2404.09656 | 保留参考模型，但让它按训练进度更新（动态参考） | 固定参考在长训练后把策略拉回旧分布 | 更新节奏是超参，过快等于放弃 KL 锚 |
| [NPO](https://arxiv.org/abs/2404.05868) `✓` | 2404.05868 | 用负偏好（只有被拒样本）构造损失，且去掉参考模型 | 遗忘（unlearning）场景只有负样本，用 DPO 会崩 | 只有负样本时容易过度惩罚，需早停 |
| [SimNPO](https://arxiv.org/abs/2410.07163) `✓` | 2410.07163 | 在 NPO 上做简化：去掉长度归一与 log-sigmoid 的复杂形式 | NPO 的 $\frac{2}{\beta}\log\sigma$ 形式实现繁琐且对 β 敏感 | 简化后失去部分理论保证 |
| [IRPO](https://arxiv.org/abs/2404.19733) `✓` | 2404.19733 | 迭代式：每轮用当前模型对推理步重新打分再构造偏好对 | 单轮 DPO 在推理任务上很快饱和 | 迭代轮数与重采样成本高 |

**B3｜粒度**

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [TIS-DPO](https://arxiv.org/abs/2410.04350) `✓` | 2410.04350 | 在 token 级做重要性采样，把序列级比率拆成 token 连乘并截断 | 序列级比率的方差随长度指数增长 | 逐 token 截断改变目标，偏差不可控 |
| [SparsePO](https://arxiv.org/abs/2410.05102) `✓` | 2410.05102 | 用稀疏 mask $m(y_{<t})\in[\epsilon,1]$ 只对被判定关键的 token 施加偏好 | 整句施压会把无关 token 一起推，噪声大 | mask 判定依赖启发式，漏判会丢信号 |
| [mDPO](https://arxiv.org/abs/2406.11839) `✓` | 2406.11839 | 在多模态场景下加条件偏好项，让视觉 token 与文本偏好解耦 | 多模态回答的错误常出在视觉 grounding，而非文本 | 需视觉标注或对齐模型 |
| [M-DPO](https://arxiv.org/abs/2409.02392) `✓` | 2409.02392 | 粒度定在"多轮交互"，用 PRM 式步级奖励构造多轮偏好 | 单轮偏好无法表达多轮中的错误累积 | 需过程奖励模型，标注成本高 |
| [SDPO（段级）](https://arxiv.org/abs/2501.01821) `✓` | 2501.01821 | 粒度定在"段"（episode 内的一段对话），适合 social agent | 多轮对话里整段偏好不适用，需要段级 | 段边界定义依赖任务结构 |
| [Step-DPO](https://arxiv.org/abs/2406.18629) `◆` | 2406.18629 | 把偏好对下沉到单个推理步，逐步构造 pair | 长链推理里错在中间一步时，整句偏好无法定位 | 步级 pair 需人工或半自动构造 |
| [CPO（链式）](https://arxiv.org/abs/2406.09136) `✓` | 2406.09136 | 用 CoT 的每个中间步与参考步构成偏好对 | 同上，且强调 CoT 结构 | 依赖 CoT 质量，链断则样本无效 |
| [MCTS-DPO](https://arxiv.org/abs/2405.00451) `✓` | 2405.00451 | 用 MCTS 采样构造步级偏好数据，按访问计数加权 | 步级数据人工标注贵，树搜索可自动生成 | 树搜索成本高，且价值估计依赖 rollout 数 |
| [MAPO](https://arxiv.org/abs/2401.06838) `✓` | 2401.06838 | 用翻译一致性构造偏好：非主导语言回答向主导语言对齐，一致性作为偏好信号进 DPO/PPO | 多语言训练数据不均衡，非主导语言推理能力显著落后 | 依赖现成翻译模型的质量；翻译一致性不保证推理过程正确 |
| [SPO（序贯）](https://arxiv.org/abs/2405.12739) `✓` | 2405.12739 | 把多维偏好拆成序贯对齐：逐维微调，闭式最优策略保证不丢已对齐维度，无需显式 RM | 单一偏好标量无法表达 helpful/harmless 等多维要求，多 RM 管理复杂 | 序贯轮数使训练成本成倍；维度顺序影响最终均衡 |
| [LiPO](https://arxiv.org/abs/2402.01878) `✓` | 2402.01878 | 把偏好对齐写成 learning-to-rank，用 listwise 排序损失（DCG/LambdaLoss 族）替代 pairwise | pairwise 只用两条的相对序，listwise 排序信息更丰富，且有成熟损失族可借 | 需要列表级排序标注，数据成本高于 pairwise |
| [LIRE](https://arxiv.org/abs/2405.13516) `✓` | 2405.13516 | 不改损失，改奖励：用 listwise 排序奖励替代 pairwise 隐式奖励 | 列表内相对顺序信息比单对更丰富 | 需训练排序奖励模型或规则 |
| [EPO](https://arxiv.org/abs/2408.16090) `✓` | 2408.16090 | 把偏好优化搬到环境交互（agent 任务）里，用环境偏好对 | 具身/agent 任务的"好"由环境反馈定义，不是人类文风偏好 | 需环境模拟器与任务成功判定 |

**B4｜采样回环**

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [IOPO](https://arxiv.org/abs/2411.06208) `✓` | 2411.06208 | 粒度定在"输入-输出"对，学复杂指令跟随 | 指令遵循错误发生在指令与输出的映射上，不在文风 | 需构造指令级对比数据 |
| [SPIN](https://arxiv.org/abs/2401.01335) `✓` | 2401.01335 | 自博弈：当前模型生成当被拒、SFT 真值当被选，迭代 DPO 式训练，无需额外偏好标注 | 偏好标注昂贵；只有 SFT 数据时仍想榨出对齐收益 | 上限受 SFT 数据质量约束；迭代后期自生成负样本趋近正样本，信号消失 |
| [D2PO](https://arxiv.org/abs/2405.01511) `✓` | 2405.01511 | 加一个判别器筛选用哪些在线样本进训练 | 在线样本噪声大，全用会带偏 | 判别器要单独训，且与策略同步困难 |
| [SRPO](https://arxiv.org/abs/2406.01660) `✓` | 2406.01660 | 用 minimax 形式把"偏好不确定性"显式建模 | SPIN 假设偏好确定，实际有噪声 | minimax 求解需交替优化，收敛慢 |
| [OAIF](https://arxiv.org/abs/2402.04792) `◆` | 2402.04792 | 把"人类标注"替换成"AI 标注"（LLM 裁判），在在线采样后即时判偏好 | 人工标注是瓶颈；在线采样能跟上当前分布 | AI 裁判有系统性偏好（长度、格式），会引入偏差 |
| [Online DPO（快慢）](https://arxiv.org/abs/2406.05534) `◆` | 2406.05534 | 快慢双策略：快策略高频更新，慢策略低频，用两者竞争 | 单一策略在线更新易震荡 | 双策略显存与调度成本翻倍 |
| [HPO](https://arxiv.org/abs/2412.10616) `✓` | 2412.10616 | 混合离线 DPO 与在线 RL，理论上给出更快收敛率 | 纯离线数据利用率低，纯在线方差大 | 混合比例是超参，理论条件在实际中难满足 |
| [Self-Rewarding](https://arxiv.org/abs/2401.10020) `✓` | 2401.10020 | 让模型自己生成偏好判断（LLM-as-judge），迭代自训 | 无外部标注时如何持续获得信号 | 自我判断会自我强化偏差，需防退化 |

**B5｜长度**

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [R-DPO（长度）](https://arxiv.org/abs/2403.19159) `✓` | 2403.19159 | 在 DPO 目标里加长度正则项，显式抵消长度利用 | DPO 会被长度钻空子：偏好更长而非更好的回答 | 正则系数是新超参，过强会误伤确实需要长回答的样本 |
| [LD-DPO](https://arxiv.org/abs/2409.06411) `✓` | 2409.06411 | 不惩罚长度本身，而是在似然里做长度去敏（对长度做归一/分解） | 线性惩罚会误伤"确实需要长回答"的样本 | 去敏操作改变似然尺度，需重新校准 β |
| [SamPO](https://arxiv.org/abs/2406.10957) `✓` | 2406.10957 | 用下采样/重加权让长短样本在训练中占比均衡 | 数据层面直接控制长度分布，比改目标更简单 | 重加权改变有效样本量，可能丢信息 |

**B6｜多目标与安全**

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [β-DPO](https://arxiv.org/abs/2407.08639) `✓` | 2407.08639 | 让 $\beta$ 随训练动态变化，而非固定 | 固定 β 在训练早期过强、后期过弱 | 动态调度规则需设计 |
| [cDPO（关键 token）](https://arxiv.org/abs/2411.19943) `✓` | 2411.19943 | 用"关键 token"的对比估计定义 token 级得分 $\log s_t$ | 推理题里少数关键 token 决定对错，序列级奖励太粗 | 关键 token 需定位，定位错误则信号反向 |
| [D2O](https://arxiv.org/abs/2403.03419) `✓` | 2403.03419 | 只用负样本，用分布判别把"负"与"非负"分开 | 正样本标注稀缺，负样本易得 | 无正样本时校准困难 |
| [BMC](https://arxiv.org/abs/2408.07471) `✓` | 2408.07471 | 在 pairwise 数据上显式建模回答间的相关性，而非假设独立 | 同一 prompt 的多个回答相关，独立假设损失信息 | 相关性建模增加计算 |
| [BCO](https://arxiv.org/abs/2404.04656) `✓` | 2404.04656 | 把 pairwise 目标改成二分类目标（单样本二分类校准） | 偏好对数据在分布外时 DPO 校准变差 | 需校准集，且二分类丢失 pair 内相对性 |
| [rDPO（鲁棒）](https://arxiv.org/abs/2403.00409) `✓` | 2403.00409 | 把 DPO 的 BCE 换成对噪声标签鲁棒的形式，给出可证明的界 | 偏好标注有翻转噪声，DPO 会被带偏 | 鲁棒损失在干净数据上略逊 |
| [DPO-RK（平局）](https://arxiv.org/abs/2409.17431) `✓` | 2409.17431 | 允许"平局"，把偏好三分类（胜/负/平） | 真实标注里常有无法分出胜负的对 | 平局类的概率建模需额外参数 |
| [SafeDPO](https://arxiv.org/abs/2505.20065) `✓` | 2505.20065 | 在 DPO 目标上加安全约束项，保证策略满足安全边界 | 纯偏好对齐不保证无害性 | 约束需安全分类器或规则，且会牺牲部分有用性 |
| [POWER-DL](https://arxiv.org/abs/2412.09544) `✓` | 2412.09544 | 用鲁棒奖励 + 动态标签对抗奖励黑客 | RM 会被策略钻空子，标签也随之失真 | 动态标签需重标注循环 |
| [MODPO](https://arxiv.org/abs/2310.03708) `✓` | 2310.03708 | 多目标拆成语言边际奖励建模 + DPO 式微调，每个目标组合训一个模型，全程无 RL | 单一偏好无法拟合互相冲突的多目标，MORLHF 又贵又不稳 | 每个目标需单独的边际奖励模型；目标权重在训练时固定 |
| [Cal-DPO](https://arxiv.org/abs/2412.14516) `✓` | 2412.14516 | 在 DPO 目标上加校准项，使偏好概率与真实胜率对齐 | DPO 输出的偏好概率系统性偏离真实胜率 | 校准需额外标注或估计器 |

## 主线三：拒绝采样与专家迭代

主线三在形式上最不像强化学习：它不改梯度机制，只改训练数据的来源。判据也最干脆——奖励只进筛选环节，不进梯度。这条线成立的前提是一个不对称局面：训练数据稀缺，而验证器廉价。模型自己生成大量推理，验证器筛掉错的，对的当训练数据，梯度只来自最大似然。

它比主线一、二短，结构却更单纯，可以概括成三件套：验证器、自举、最大似然。STaR 确立循环形态（答错时给答案让它反推过程，把难题也变成可用样本），RFT 确立多样性原则，ReST 给出 EM 理论坐标并把「每轮重新初始化」改成「接着上轮继续训」，ReST^EM 用二值反馈划出适用边界：验证必须廉价、任务必须近似可验证、初值不能太弱。

主线三与主线一在 2024 年撞上同一堵墙——离线数据与当前策略的分布偏移，由此确认两线是互补而非替代：推理任务上常串行使用，主线三冷启动，主线一放量。树搜索格把 Grow 步从「并行独立轨迹」扩展为「共享前缀的树」，与主线三合流于 ReST-MCTS\*。

| 方法 | 编号 | 环节 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|---|
| [STaR](https://arxiv.org/abs/2203.14465) `主` `✓` | 2203.14465 | 自举循环的开山 | 答错给答案再编推理（rationalization），把难题也变成可用样本 | 推理数据稀缺而验证器廉价；只留对的会让难题永远没有样本 | 验证器只核答案不核过程，反推的推理可能是事后合理化 |
| [RFT / RAFT](https://arxiv.org/abs/2308.01825) `主` `✓` | 2308.01825 | 同循环，规模化 | 不做 rationalization，改为保留同题多条不同的正确解 | 单条正确路径会让模型过拟合一种解法，多样性提供更平滑的经验分布 | 错误推理配正确答案的样本随轮次上升 |
| [ReST（锚点）](https://arxiv.org/abs/2308.08998) `主` `✓` | 2308.08998 | Grow + Improve 交替 | 评分器替代验证器，写成 EM：Grow 采样打分，Improve 用高分样本微调并复用策略 | 翻译类任务不能直接验证，只能靠学好的评分器 | 多轮后训练集由自身输出构成，多样性收缩；评分器误差比进梯度更难察觉 |
| [ReST^EM](https://arxiv.org/abs/2312.06585) `主` `✓` | 2312.06585 | 二值反馈 | 标量分数换二值硬筛，收益随模型规模增长 | 可验证任务只需对/错，硬筛比加权噪声更小 | 适用三条件：验证廉价、任务近似可验证、初值不能太弱 |
| [ReST-MCTS\*](https://arxiv.org/abs/2406.03816) `分` `✓` | 2406.03816 | 树搜索版 Grow | MCTS 用当前 PRM 引导采样，轨迹同时更新 PRM 与策略 | 线性 rollout 覆盖不到分支，树可共享前缀摊薄成本 | 两个目标共用一个自举循环，会互相带偏 |
| [LATS（树格锚点）](https://arxiv.org/abs/2310.04406) `尾` `✓` | 2310.04406 | 推理期 MCTS | 以推理步为动作、自评为奖励，UCT 平衡探索与利用，回溯更新 | 真实决策天然分支，线性思维链无法回退 | 部署时的额外搜索开销；依赖可靠的步级打分 |
| [TreeRL](https://arxiv.org/abs/2506.11902) `尾` `✓` | 2506.11902 | on-policy 的树 | 树的分支结构提供步级对比，免训练 PRM | 单独训 PRM 成本高，同前缀不同分支的终局成败本身就是标签 | 树内样本非独立同分布，优势需按分支结构重算 |
| [TreePO](https://arxiv.org/abs/2508.17445) `尾` `✓` | 2508.17445 | on-policy 的树，前缀摊薄 | 与 TreeRL 同思路，主打共享前缀的成本摊薄 | 树的分支重复计算前缀，成本随宽度上升 | 同 TreeRL，且宽度换覆盖率的权衡需调 |
| [Tree-GRPO](https://arxiv.org/abs/2509.21240) `尾` `✓` | 2509.21240 | agent 场景的树 | 多次尝试共享前缀成树，优势分树内与树外两层 | 多轮 agent 的成功要归因到某一步而非整条 | 两层优势结构与任务层级绑定，换任务要重设 |
| [rStar-Math](https://arxiv.org/abs/2501.04519) `尾` `✓` | 2501.04519 | 树搜索合成数据 | MCTS 自举过程偏好模型，代码执行做验证 | 步级标签难得，树统计可自动生成 | 树搜索成本高；PPM 与策略共同演化会自我强化 |

树搜索格从推理期走到训练期，五站各解决一个具体问题：LATS 把树构件（分支统计、回溯更新）在推理期立起来，rStar-Math 用它合成数据，TreeRL 与 TreePO 把它搬进 on-policy 训练循环，Tree-GRPO 把它带进多轮 agent。共同的代价也一致：树内样本非独立同分布，优势必须按分支结构重算。

## 横切面：奖励从哪来（5 条）

前七族回答「怎么优化」，这一族回答「奖励从哪来」。同一个目标函数，奖励来源换一次，整条谱系的形态就变一次：人类偏好标注（RLHF）→ AI 反馈（RLAIF）→ 过程奖励（PRM）→ 可验证规则（RLVR）。
RLVR 不是新算法族，而是奖励范式的替换：验证器从「训练一个模型」变成「写一条规则」，成本结构一变，主线三（拒绝采样）随之变得便宜。这也是谱系图把横切面画成一条线而不是一族的原因。

| 方法 | 编号 | 改了什么 | 为什么 | 代价 |
|---|---|---|---|---|
| [Constitutional AI（RLAIF）](https://arxiv.org/abs/2212.08073) `✓` | 2212.08073 | 把人类无害性标注换成 AI 依宪法原则自我批评与修订，偏好标签由 AI 生成（RLAIF） | 人工标注贵、难扩展，且标注者暴露于有害内容 | 宪法条文与裁判模型的系统性偏好进入奖励，偏差比人工标注更难察觉 |
| [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) `✓` | 2305.20050 | 把末端奖励换成步级过程奖励（PRM），奖励密度提高 | 只看最终答案对错，中间错误无法定位 | 步级标注成本高，且 PRM 会奖励"看起来对"的步骤 |
| [MATH-SHEPHERD](https://arxiv.org/abs/2312.08935) `✓` | 2312.08935 | 用蒙特卡洛 rollout 自动构造步级标签，替代人工步级标注 | 人工步级标注不可扩展 | 自动标签依赖 rollout 质量，正负判定有噪声 |
| [Tulu 3（RLVR 命名出处）](https://arxiv.org/abs/2411.15124) `✓` | 2411.15124 | 奖励换成可验证的规则判定（答案匹配），并把该范式命名为 RLVR | 规则奖励无噪声、无需 RM，且可无限生成 | 只适用于有确定答案的任务，开放任务无法验证 |
| [DeepSeek-R1](https://arxiv.org/abs/2501.12948) `✓` | 2501.12948 | 不改奖励类型，把 RLVR 的规模与训练步数放大到工业级 | 小规模验证不足以证明范式上限 | 训练成本极高，且可复现性依赖未公开细节 |

## 三次回摆

沿这条线索回溯，历史三次出现结构相似的反转。它们不是巧合，而是同一结构在不同条件下的重复显现：每当某个部件被认为可以删除，任务分布一旦变化，它的功能便以更高的代价重新被需要。

**2024 · DPO 绕回 PPO**

DPO 用闭式推导消去了整个 RL 循环，一年后被受控实验（2404.10719）证明在同等预算下不如 PPO。离线方法的尽头是在线方法：B4 群（8 条）全在把 DPO 接回采样循环，是这次回摆的群级证据。

**2025 · critic 回归**

业界用一年时间废弃价值网络，长链推理兴起后优势方差重新变大，VinePPO 的诊断、VC-PPO 的校准、VAPO 的范式把 critic 请了回来。结论不是「critic 更好」，而是「去 critic 是任务条件依赖的结论，不是算法进步」。

**2026 · 硬 clip 软化**

PPO 的 clip 被当成不可动摇的默认，一整个变体族开始用软信任域替换它。三次回摆的结构相同：某个部件被认为可以删除，任务分布一变，它的功能便以更高的代价重新被需要。

## 论文库（110 篇精读）

以下论文按 arXiv 官方 HTML 通读全文，笔记留了 ABS（官方摘要）/ EQ（目标函数式）/ PROSE（方法节节选）三段；笔记原文含第三方摘要与正文节选，**不随仓库分发**，按编号回 abs 页即可定位。

<details><summary>展开 110 篇</summary>

| # | 编号 | 标题 |
|---|---|---|
| 1 | [1502.05477](https://arxiv.org/abs/1502.05477) | Trust Region Policy Optimization |
| 2 | [1506.02438](https://arxiv.org/abs/1506.02438) | High-Dimensional Continuous Control Using Generalized Advantage Estimation |
| 3 | [1707.06347](https://arxiv.org/abs/1707.06347) | Proximal Policy Optimization Algorithms |
| 4 | [1909.08593](https://arxiv.org/abs/1909.08593) | Fine-Tuning Language Models from Human Preferences |
| 5 | [2009.01325](https://arxiv.org/abs/2009.01325) | Learning to summarize from human feedback |
| 6 | [2112.09332](https://arxiv.org/abs/2112.09332) | WebGPT: Browser-assisted question-answering with human feedback |
| 7 | [2203.02155](https://arxiv.org/abs/2203.02155) | Training language models to follow instructions with human feedback |
| 8 | [2204.05862](https://arxiv.org/abs/2204.05862) | Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback |
| 9 | [2212.08073](https://arxiv.org/abs/2212.08073) | Constitutional AI: Harmlessness from AI Feedback |
| 10 | [2304.05302](https://arxiv.org/abs/2304.05302) | RRHF: Rank Responses to Align Language Models with Human Feedback without tears |
| 11 | [2305.10425](https://arxiv.org/abs/2305.10425) | SLiC-HF: Sequence Likelihood Calibration with Human Feedback |
| 12 | [2305.18290](https://arxiv.org/abs/2305.18290) | Direct Preference Optimization: Your Language Model is Secretly a Reward Model |
| 13 | [2305.20050](https://arxiv.org/abs/2305.20050) | Let&#39;s Verify Step by Step |
| 14 | [2310.03708](https://arxiv.org/abs/2310.03708) | Beyond One-Preference-Fits-All Alignment: Multi-Objective Direct Preference Optimization |
| 15 | [2310.10505](https://arxiv.org/abs/2310.10505) | ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models |
| 16 | [2310.12036](https://arxiv.org/abs/2310.12036) | A General Theoretical Paradigm to Understand Learning from Human Preferences |
| 17 | [2312.02554](https://arxiv.org/abs/2312.02554) | ULMA: Unified Language Model Alignment with Human Demonstration and Point-wise Preference |
| 18 | [2312.08935](https://arxiv.org/abs/2312.08935) | Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations |
| 19 | [2401.01335](https://arxiv.org/abs/2401.01335) | Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models |
| 20 | [2401.06838](https://arxiv.org/abs/2401.06838) | MAPO: Advancing Multilingual Reasoning through Multilingual Alignment-as-Preference Optimization |
| 21 | [2401.08417](https://arxiv.org/abs/2401.08417) | Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation |
| 22 | [2401.10020](https://arxiv.org/abs/2401.10020) | Self-Rewarding Language Models |
| 23 | [2402.00856](https://arxiv.org/abs/2402.00856) | Towards Efficient Exact Optimization of Language Model Alignment |
| 24 | [2402.01306](https://arxiv.org/abs/2402.01306) | KTO: Model Alignment as Prospect Theoretic Optimization |
| 25 | [2402.01878](https://arxiv.org/abs/2402.01878) | LiPO: Listwise Preference Optimization through Learning-to-Rank |
| 26 | [2402.03300](https://arxiv.org/abs/2402.03300) | DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models |
| 27 | [2402.04792](https://arxiv.org/abs/2402.04792) | Direct Language Model Alignment from Online AI Feedback |
| 28 | [2402.05749](https://arxiv.org/abs/2402.05749) | Generalized Preference Optimization: A Unified Approach to Offline Alignment |
| 29 | [2402.13228](https://arxiv.org/abs/2402.13228) | Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive |
| 30 | [2402.14740](https://arxiv.org/abs/2402.14740) | Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs |
| 31 | [2403.00409](https://arxiv.org/abs/2403.00409) | Provably Robust DPO: Aligning Language Models with Noisy Feedback |
| 32 | [2403.03419](https://arxiv.org/abs/2403.03419) | Negating Negatives: Alignment with Human Negative Samples via Distributional Dispreference Optimization |
| 33 | [2403.07691](https://arxiv.org/abs/2403.07691) | ORPO: Monolithic Preference Optimization without Reference Model |
| 34 | [2403.19159](https://arxiv.org/abs/2403.19159) | Disentangling Length from Quality in Direct Preference Optimization |
| 35 | [2404.04656](https://arxiv.org/abs/2404.04656) | Binary Classifier Optimization for Large Language Model Alignment |
| 36 | [2404.05868](https://arxiv.org/abs/2404.05868) | Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning |
| 37 | [2404.09656](https://arxiv.org/abs/2404.09656) | Learn Your Reference Model for Real Good Alignment |
| 38 | [2404.19733](https://arxiv.org/abs/2404.19733) | Iterative Reasoning Preference Optimization |
| 39 | [2405.00451](https://arxiv.org/abs/2405.00451) | Monte Carlo Tree Search Boosts Reasoning via Iterative Preference Learning |
| 40 | [2405.01511](https://arxiv.org/abs/2405.01511) | D2PO: Discriminator-Guided DPO with Response Evaluation Models |
| 41 | [2405.12739](https://arxiv.org/abs/2405.12739) | SPO: Multi-Dimensional Preference Sequential Alignment With Implicit Reward Modeling |
| 42 | [2405.13516](https://arxiv.org/abs/2405.13516) | LIRE: listwise reward enhancement for preference alignment |
| 43 | [2405.14734](https://arxiv.org/abs/2405.14734) | SimPO: Simple Preference Optimization with a Reference-Free Reward |
| 44 | [2405.19320](https://arxiv.org/abs/2405.19320) | Value-Incentivized Preference Optimization: A Unified Approach to Online and Offline RLHF |
| 45 | [2406.01660](https://arxiv.org/abs/2406.01660) | Self-Improving Robust Preference Optimization |
| 46 | [2406.05534](https://arxiv.org/abs/2406.05534) | Online DPO: Online Direct Preference Optimization with Fast-Slow Chasing |
| 47 | [2406.09136](https://arxiv.org/abs/2406.09136) | Chain of Preference Optimization: Improving Chain-of-Thought Reasoning in LLMs |
| 48 | [2406.10957](https://arxiv.org/abs/2406.10957) | Eliminating Biased Length Reliance of Direct Preference Optimization via Down-Sampled KL Divergence |
| 49 | [2406.11839](https://arxiv.org/abs/2406.11839) | mDPO: Conditional Preference Optimization for Multimodal Large Language Models |
| 50 | [2406.18629](https://arxiv.org/abs/2406.18629) | Step-DPO: Step-wise Preference Optimization for Long-chain Reasoning of LLMs |
| 51 | [2407.08639](https://arxiv.org/abs/2407.08639) | $β$-DPO: Direct Preference Optimization with Dynamic $β$ |
| 52 | [2408.07471](https://arxiv.org/abs/2408.07471) | Bridging and Modeling Correlations in Pairwise Data for Direct Preference Optimization |
| 53 | [2408.16090](https://arxiv.org/abs/2408.16090) | EPO: Hierarchical LLM Agents with Environment Preference Optimization |
| 54 | [2409.02392](https://arxiv.org/abs/2409.02392) | Building Math Agents with Multi-Turn Iterative Preference Learning |
| 55 | [2409.06411](https://arxiv.org/abs/2409.06411) | Length Desensitization in Direct Preference Optimization |
| 56 | [2409.06957](https://arxiv.org/abs/2409.06957) | Policy Filtration for RLHF to Mitigate Noise in Reward Models |
| 57 | [2409.17431](https://arxiv.org/abs/2409.17431) | On Extending Direct Preference Optimization to Accommodate Ties |
| 58 | [2410.01679](https://arxiv.org/abs/2410.01679) | VinePPO: Refining Credit Assignment in RL Training of LLMs |
| 59 | [2410.04350](https://arxiv.org/abs/2410.04350) | TIS-DPO: Token-level Importance Sampling for Direct Preference Optimization With Estimated Weights |
| 60 | [2410.05102](https://arxiv.org/abs/2410.05102) | SparsePO: Controlling Preference Alignment of LLMs via Sparse Token Masks |
| 61 | [2410.07163](https://arxiv.org/abs/2410.07163) | Simplicity Prevails: Rethinking Negative Preference Optimization for LLM Unlearning |
| 62 | [2411.06208](https://arxiv.org/abs/2411.06208) | IOPO: Empowering LLMs with Complex Instruction Following via Input-Output Preference Optimization |
| 63 | [2411.15124](https://arxiv.org/abs/2411.15124) | Tulu 3: Pushing Frontiers in Open Language Model Post-Training |
| 64 | [2411.19943](https://arxiv.org/abs/2411.19943) | Critical Tokens Matter: Token-Level Contrastive Estimation Enhances LLM&#39;s Reasoning Capability |
| 65 | [2412.09544](https://arxiv.org/abs/2412.09544) | Sail into the Headwind: Alignment via Robust Rewards and Dynamic Labels against Reward Hacking |
| 66 | [2412.10616](https://arxiv.org/abs/2412.10616) | Hybrid Preference Optimization for Alignment: Provably Faster Convergence Rates by Combining Offline Preferences with Online Exploration |
| 67 | [2412.14516](https://arxiv.org/abs/2412.14516) | Cal-DPO: Calibrated Direct Preference Optimization for Language Model Alignment |
| 68 | [2501.01821](https://arxiv.org/abs/2501.01821) | SDPO: Segment-Level Direct Preference Optimization for Social Agents |
| 69 | [2501.03262](https://arxiv.org/abs/2501.03262) | REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization |
| 70 | [2501.12948](https://arxiv.org/abs/2501.12948) | DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning |
| 71 | [2502.00883](https://arxiv.org/abs/2502.00883) | SimPER: A Minimalist Approach to Preference Alignment without Hyperparameters |
| 72 | [2502.01600](https://arxiv.org/abs/2502.01600) | Reinforcement Learning for Long-Horizon Interactive LLM Agents |
| 73 | [2502.18449](https://arxiv.org/abs/2502.18449) | SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution |
| 74 | [2503.01491](https://arxiv.org/abs/2503.01491) | What&#39;s Behind PPO&#39;s Collapse in Long-CoT? Value Optimization Holds the Secret |
| 75 | [2503.14476](https://arxiv.org/abs/2503.14476) | DAPO: An Open-Source LLM Reinforcement Learning System at Scale |
| 76 | [2503.20783](https://arxiv.org/abs/2503.20783) | Understanding R1-Zero-Like Training: A Critical Perspective |
| 77 | [2504.05118](https://arxiv.org/abs/2504.05118) | VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks |
| 78 | [2504.14945](https://arxiv.org/abs/2504.14945) | Learning to Reason under Off-Policy Guidance |
| 79 | [2504.20073](https://arxiv.org/abs/2504.20073) | RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning |
| 80 | [2505.10978](https://arxiv.org/abs/2505.10978) | Group-in-Group Policy Optimization for LLM Agent Training |
| 81 | [2505.16826](https://arxiv.org/abs/2505.16826) | KTAE: A Model-Free Algorithm to Key-Tokens Advantage Estimation in Mathematical Reasoning |
| 82 | [2505.20065](https://arxiv.org/abs/2505.20065) | SafeDPO: A Simple Approach to Direct Preference Optimization with Enhanced Safety |
| 83 | [2505.24864](https://arxiv.org/abs/2505.24864) | ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models |
| 84 | [2506.01347](https://arxiv.org/abs/2506.01347) | The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning |
| 85 | [2506.02177](https://arxiv.org/abs/2506.02177) | Act Only When It Pays: Efficient Reinforcement Learning for LLM Reasoning via Selective Rollouts |
| 86 | [2506.13585](https://arxiv.org/abs/2506.13585) | MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention |
| 87 | [2507.06448](https://arxiv.org/abs/2507.06448) | Perception-Aware Policy Optimization for Multimodal Reasoning |
| 88 | [2507.10628](https://arxiv.org/abs/2507.10628) | GHPO: Adaptive Guidance for Stable and Efficient LLM Reinforcement Learning |
| 89 | [2507.18071](https://arxiv.org/abs/2507.18071) | Group Sequence Policy Optimization |
| 90 | [2507.19849](https://arxiv.org/abs/2507.19849) | Agentic Reinforced Policy Optimization |
| 91 | [2507.20673](https://arxiv.org/abs/2507.20673) | Geometric-Mean Policy Optimization |
| 92 | [2507.21848](https://arxiv.org/abs/2507.21848) | EDGE-GRPO: Entropy-Driven GRPO with Guided Error Correction for Advantage Diversity |
| 93 | [2508.05170](https://arxiv.org/abs/2508.05170) | ReCode: Reinforcing Code Generation with Reasoning-Process Rewards |
| 94 | [2508.10751](https://arxiv.org/abs/2508.10751) | Pass@k Training for Adaptively Balancing Exploration and Exploitation of Large Reasoning Models |
| 95 | [2508.11408](https://arxiv.org/abs/2508.11408) | On-Policy RL Meets Off-Policy Experts: Harmonizing Supervised Fine-Tuning and Reinforcement Learning via Dynamic Weighting |
| 96 | [2508.13755](https://arxiv.org/abs/2508.13755) | Depth-Breadth Synergy in RLVR: Unlocking LLM Reasoning Gains with Adaptive Exploration |
| 97 | [2508.17445](https://arxiv.org/abs/2508.17445) | TreePO: Bridging the Gap of Policy Optimization and Efficacy and Inference Efficiency with Heuristic Tree-based Modeling |
| 98 | [2508.19201](https://arxiv.org/abs/2508.19201) | Understanding Tool-Integrated Reasoning |
| 99 | [2510.15862](https://arxiv.org/abs/2510.15862) | Rethinking the Design of Reinforcement Learning-Based Deep Research Agents |
| 100 | [2511.03710](https://arxiv.org/abs/2511.03710) | Shrinking the Variance: Shrinkage Baselines for Reinforcement Learning with Verifiable Rewards |
| 101 | [2511.20347](https://arxiv.org/abs/2511.20347) | Soft Adaptive Policy Optimization |
| 102 | [2511.22177](https://arxiv.org/abs/2511.22177) | Designing Instance-Level Sampling Schedules via REINFORCE with James-Stein Shrinkage |
| 103 | [2602.04380](https://arxiv.org/abs/2602.04380) | Beyond KL Divergence: Policy Optimization with Flexible Bregman Divergences for LLM Reasoning |
| 104 | [2602.09000](https://arxiv.org/abs/2602.09000) | iGRPO: Self-Feedback-Driven LLM Reasoning |
| 105 | [2603.18756](https://arxiv.org/abs/2603.18756) | Are complicated loss functions necessary for teaching LLMs to reason? |
| 106 | [2603.19835](https://arxiv.org/abs/2603.19835) | FIPO: Eliciting Deep Reasoning with Future-KL Influenced Policy Optimization |
| 107 | [2606.08346](https://arxiv.org/abs/2606.08346) | CATPO: Critique-Augmented Tree Policy Optimization |
| 108 | [2606.09821](https://arxiv.org/abs/2606.09821) | Rethinking the Divergence Regularization in LLM RL |
| 109 | [2608.19842](https://arxiv.org/abs/2608.19842) | SAPO: Single-Rollout Autoregressive Policy Optimization for Agentic Reinforcement Learning |
| 110 | [2610.13015](https://arxiv.org/abs/2610.13015) | Generalized Proximal Policy Optimization: Unifying LLM RL Algorithms from the Perspective of Divergence |

</details>

## 已有榜单与综述：能用什么，不能用什么

这一节是本仓库和普通 awesome 列表最大的区别：既有资源已经逐个试过，写下它们能解决什么、在哪儿会把你带错。

| 资源 | 形态 | 能用什么 | 不能用什么 |
|---|---|---|---|
| `0xadvait/awesome-post-training` | GitHub 榜单（2026-07 版） | 7 条 taxonomy 车道 + 2017-2026 十年时间线图 + 13 章可视化手册 | 自述 "0 release-accepted claims"，是 build 不是 census；仅 44 篇 |
| `opendilab/awesome-RLHF` | GitHub 榜单 | 早期 RLHF 论文与框架索引 | 无谱系结构，只按关键词打标 |
| `opendilab/awesome-RLVR` | GitHub 榜单 | RLVR 论文全集（2026-05 一次补 135 篇） | 按会议分栏，不按谱系；RLVR 内部无父子关系标注 |
| `HHHHHejia/Awesome-AgenticLLM-RL-Papers` | 综述 2509.02547 的官方 repo（TMLR 2026，Survey Certification） | 有一张 PPO/DPO/GRPO 三族的方法对照表（Clip / KL / 机制 / 信号） | **表格把 GRPO 的链接指向 2501.12948（R1），而 GRPO 提出于 2402.03300（DeepSeekMath）；照抄会把出处写错** |
| `liushunyu/awesome-direct-preference-optimization` | 综述 2503.11701 的配套 repo | DPO 变体的四维 taxonomy（数据/框架/约束/模型属性） | 只覆盖离线轴，且表格只印标题与 venue，不印编号 |
| `Jiaaqiliu/Awesome-RL-Reasoning-LMs` | GitHub 榜单 | GRPO 变体索引较全，带编号 | 编号质量参差，需逐篇复核 |
| `zhanglpg` gist《The Lineage of RL Optimization Algorithms for LLMs》 | 个人 gist（2026-07-19） | 唯一一份现成的"族谱"写法，结构与本文接近 | 个人整理、无同行评议，节点少，不能当引用源 |
| **2606.16733**《A First-Principles Derivation of LLM Policy Optimization》 | arXiv 综述（2026-06） | **本文双轴框架的正式出处**：轨迹侧 $p_\theta(\tau)$ + 奖励侧 $R(\tau)$；Figure 1 已画出从 J(θ) 到 GRPO 再到 post-GRPO 的扇面 | 明确把 DPO 列为"边界情形"，不做展开；Agentic 与 OPD 只给结构不给清单 |
| 2407.16216 v4 | 综述（v1 2024-07 原名不同，v4 2026-05） | PPO/GRPO 算法级七维对照表（IS / Clip / Reward / Baseline / Adv Norm / Length Norm / KL / Entropy） | 变体覆盖偏旧，2026 年新增节点基本没有 |
| 2507.04136 | PPO/GRPO 变体综述（ACM TIST 2026 接收） | 变体分类学与实验对照 | 同样停在 2025 年中 |
| 2410.15595 v4 | DPO 综述（TPAMI 2026 接收） | 六个 RQ 分组 + 目标函数对照表；参考文献表**印 arXiv 编号** | 只覆盖离线轴 |
| 2503.11701 | DPO 综述（仅 v1） | 四维 taxonomy | 参考文献表只印标题与 venue；无 venue、仅 v1 |
| 代码库 | verl / OpenRLHF / AReaL / open-r1 / TinyZero | 实现侧的真实算法开关，可核对"论文里的公式是否真被实现" | 不是文献 |

结论：目前不存在一张以「REINFORCE → PPO → GRPO → 2026 变体群」为主轴、且横跨 DPO 与 RLVR 的权威谱系图。2606.16733 是最近的一篇，但它刻意把 DPO 排除在外；本仓库的图是在它之上补了离线轴、主线三与奖励横切面。

## 引用陷阱

- **榜单链接不可直接采信。** `HHHHHejia/Awesome-AgenticLLM-RL-Papers` 把 GRPO 指向 `2501.12948`（R1，扩散节点）；提出论文是 `2402.03300`（DeepSeekMath）。
- **综述必须按最新版本日期引用。** `2407.16216` 的 v1 与 v4 是两个不同题目，引 v1 等于引错文献。
- **仓库与个人 gist 只能作为发现渠道。** 它们不是学术出处；`zhanglpg` 的 gist 是唯一一份现成的族谱写法，但无同行评议、节点少。

## 贡献与许可

收录标准见 [`CONTRIBUTING.md`](CONTRIBUTING.md)：编号、族归属与锚点、delta 一句话、代价，四项缺一不进表。中文版 `README.zh.md` 由 `scripts/gen_readme.py` 从 `data/*.csv` 生成（英文主版 `README.md` 由 `gen_readme_en.py` 生成），不要手改表格；数据抽取脚本为 `scripts/build_data.py`，其源文档按约定不随仓库发布。

文档与图 CC BY 4.0，脚本与数据 MIT。

```bibtex
@misc{llm_post_training_rl_atlas,
  title  = {Awesome LLM Post-Training RL: One Objective, Three Lines},
  author = {Zhang, Zhuo},
  year   = {2026},
  url    = {https://github.com/ZZKeepCurious/llm-post-training-rl-atlas}
}
```

