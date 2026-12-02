# 数据字典

## methods.csv

| 字段 | 类型 | 取值 | 说明 |
|---|---|---|---|
| `family` | 枚举 | `spine` `onpolicy` `critic` `trajectory` `reward` `structure` `offline` `horizontal` | 八个机制族 |
| `family_label` | 字符串 | F1–F8 | 显示名 |
| `role` | 枚举 | `node` `delta` | `node` 出自 §3 登记表；`delta` 只在机制层出现 |
| `name` | 字符串 | — | 方法名，与论文标题的常用简称一致 |
| `arxiv` | 字符串 | `2402.03300` 或多个以 `; ` 分隔 | 空值表示无 arXiv 版 |
| `change` | 字符串 | — | 登记表"改动的部件"原文 |
| `tier` | 枚举 | `主` `分` `尾` | 主=改变主轴；分=分支；尾=长尾实证 |
| `evidence` | 枚举 | `✓` `◆` `无` | 全部条目均标证据级；横切面条目在精读库内，标 `✓` |
| `group` | 枚举 | B1–B6 或空 | 离线轴内的群归属 |
| `delta` | 字符串 | — | 相对锚点改了哪个因子 |
| `motive` | 字符串 | — | 为解决什么失败 |
| `cost` | 字符串 | — | 付出的代价 |

## papers.csv

| 字段 | 说明 |
|---|---|
| `arxiv` | 编号 |
| `title` | abs 页标题，逐篇核过 |
| `year` | 取编号前两位还原 |
| `read` | `full-text` 表示官方 HTML 通读 |
| `note` | 本地精读笔记的相对路径（`notes/<id>.md`，含 ABS/EQ/PROSE 三段）。笔记原文不随仓库分发 |

## surveys.csv

| 字段 | 说明 |
|---|---|
| `resource` | 榜单、综述或代码库 |
| `type` | 形态：GitHub 榜单 / arXiv 综述 / 个人 gist / 代码库 |
| `usable` | 能用它做什么 |
| `not_usable` | 为什么不能直接当谱系或出处 |

## 关于重复编号

`methods.csv` 允许同一 arXiv 编号出现在两行（当前数据里不重复，但生成器不禁止）：同一篇论文在 §3 登记表与 §4 机制表中各有位置，或同一论文的两种 delta 说法分别归入两个群。`scripts/check_ids.py` 输出 `DUP` 仅供人工确认，不视为错误；同一族内同名重复才是需要合并的错误。

## methods_line3.csv

主线三（拒绝采样与专家迭代）与树搜索格的节点单列一张表，字段与 `methods.csv` 相同，`family` 固定为 `line3`。
它与主表分开，因为判据不同：主线一、二改的是 $J$ 的因子，主线三不改因子、只改样本来源。两张表合计 122 行。
