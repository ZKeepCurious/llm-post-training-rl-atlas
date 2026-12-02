# Awesome LLM Post-Training RL

[中文](README.zh.md) | **English**

> One objective, three lines, 122 deltas: a genealogy from REINFORCE to the 2026 GRPO variant swarm.

After GRPO appeared in February 2024, by 2026-10 there were more than forty variants with a G in the name; DPO's variants outnumber it tenfold. The first question anyone entering the field faces is not 'which paper matters most' but 'how do these papers relate to one another' — why so many G's after GRPO, why the critic abandoned in 2025 was reintroduced in 2026.
This list's answer: fold them back into the same objective $J(\theta)=\mathbb{E}_{\tau\sim p_\theta}[R(\tau)]$, then ask only one question — which factor of $J$ did it change, why, and at what cost.

> **Companion tutorial coming soon**: chapter numbers in the text and figures ('Chapter 1'...'Chapter 4') refer to a companion tutorial to be published under `docs/`; for now read by the family structure of this README. Cross-links will be added once the tutorial ships.

> **Data cutoff**: literature covered through 2026-10 (latest id 2610.13015); data snapshot 2026-12-02.

All 119 arXiv ids in the tables can be checked at `arxiv.org/abs/<id>`; `✓` marks 104 entries spot-verified paper by paper, `◆` marks 17 title-only entries, `none` marks 1 entry predating the arXiv convention.

## Contents

- [Genealogy figure](#genealogy-figure)
- [How the three lines split](#how-the-three-lines-split)
- [How to read the tables](#how-to-read-the-tables)
- [Line 1: Online policy gradient](#line-1-online-policy-gradient)
- [Line 2: Offline preference optimization](#line-2-offline-preference-optimization)
- [Line 3: Rejection sampling and expert iteration](#line-3-rejection-sampling-and-expert-iteration)
- [Cross-cut: where reward comes from](#cross-cut-where-reward-comes-from-5-entries)
- [Three swing-backs](#three-swing-backs)
- [Paper library (110 close reads)](#paper-library-110-close-reads)
- [Existing lists and surveys: what works, what does not](#existing-lists-and-surveys-what-works-what-does-not)
- [Citation traps](#citation-traps)
- [Contributing and license](#contributing-and-license)

## Genealogy figure

![Genealogy](figures/fig1.svg)

The three lines are drawn on one figure: Line 1 (online policy gradient, REINFORCE -> PPO -> GRPO), Line 2 (offline preference optimization, DPO and six groups), Line 3 (rejection sampling and expert iteration, changing only the data source not the gradient); the cross-cut is the reward-source switch from human annotation to RLVR. The genealogy is drawn up to GRPO; post-GRPO improvement faces unfold in Figure 4 and the F2-F6 tables. The other five figures each handle one theme: Figure 2 seven-stage evolution and three swing-backs, Figure 3 anchor + delta notation, Figure 4 five improvement faces after GRPO, Figure 5 the four cases of clip, Figure 6 what DPO omits — all in [`figures/`](figures/), in SVG, PNG, draw.io. Figures are currently in Chinese; English versions will replace them. Chapter numbers in figures refer to the companion tutorial coming soon.

## How the three lines split

The criterion is single: **does reward enter the gradient**. Entering (even only the baseline) is Line 1; entering the loss with the sampling loop eliminated is Line 2; deciding only which samples enter the next round of supervised training, never estimating $\nabla_\theta J$, is Line 3.

| Line | Criterion | Coverage in this repo |
|---|---|---|
| Line 1 Online policy gradient | reward enters baseline or advantage, estimates $\nabla_\theta J$ | F1-F6, 54 entries |
| Line 2 Offline preference optimization | reward enters loss, sampling loop eliminated | F7, 53 entries |
| Line 3 Rejection sampling and expert iteration | reward only decides sample keep/drop, gradient is pure supervised | 10 entries, incl. tree-search lattice |
| Cross-cut | does not answer 'how to optimize', answers 'where reward comes from' | F8, 5 entries |

Three crossover points are marked separately: SPIN belongs to both F7's B4 group and Line 3 (self-sample self-filter), TreePO appears in both F4 and Line 3's tree-search lattice, ReST-MCTS\* belongs to both Line 3 and the tree-search lattice. The genealogy allows double registration, provided each place states its attribution reason and does not double-count.

## How to read the tables

| Mark | Meaning |
|---|---|
| `core` `branch` `tail` | changes the main axis / branches off / long-tail empirical |
| `✓` | read the paper's method section, formula matches description (104 entries) |
| `◆` | only the abs-page title verified, mechanism description relayed from other verified sources (17 entries) |
| `none` | no arXiv version, or conference/journal version only (1 entry) |
| a column `—` | that dimension lacks reliable evidence for now, better blank than fabricated (currently concentrated in the F5 long-tail motive column); contributions welcome per CONTRIBUTING |

`✓` and 'close read' are two different criteria: `✓` only requires spot-verifying the method section, formula matching description; the 'paper library' is the list read in full via official HTML. The two sets do not coincide: Line 3 has 9 papers (STaR, RFT, ReST, ReST^EM, ReST-MCTS\*, LATS, TreeRL, Tree-GRPO, rStar-Math) whose method sections were spot-verified but which are not in the full-read library.

## Line 1: Online policy gradient

This line answers how $p_\theta(\tau)$ enters the gradient. Its history splits in two: the first is variance and stability engineering (F1), the second starts from GRPO in 2024, re-examining each remaining PPO component one by one (F2-F6). Tables below are ordered by family proposal time; each family first gives a paragraph on 'why this family exists', then the list.

### F1 Spine · From policy gradient to entering language models (9 entries)

This line starts from REINFORCE: reward is given by the environment or rules, non-differentiable in the parameters; the log-derivative trick demotes it to a weight, at the cost of the whole-trajectory return entering the gradient unchanged — variance grows with sequence length. All subsequent work handles the variance and stability of this one equation.
Subtracting a constant baseline leaves the expectation unchanged (Chapter 1); TRPO trades a trust region for monotonic improvement but needs second-order information each step (Chapter 2); PPO first-order-izes the trust region into clip. Chapter 3 has no new algorithm: once reward shifts from an environment constant to human preference, an RM is learned, a KL term added, and the three-stage pipeline fixed; the arrow from PPO to InstructGPT in the genealogy is labeled 'migration', not 'improvement'.

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| REINFORCE `core` `none` | — | Log-derivative trick, no baseline | Reward is non-differentiable in the parameters, so backprop is impossible; need an unbiased gradient estimator built purely from samples | The full-trajectory return enters the gradient unchanged; variance grows with sequence length and sample efficiency is low |
| [TRPO](https://arxiv.org/abs/1502.05477) `core` `✓` | 1502.05477 | Constrains the step with a KL trust region; PPO's clip is a first-order approximation of it | Fixed step sizes are unstable for policy updates | Solves a constrained optimization each step; second-order information is expensive |
| [GAE](https://arxiv.org/abs/1506.02438) `core` `✓` | 1506.02438 | Advantage estimation with a bias-variance trade-off | One-step TD is biased and Monte Carlo is high-variance; need a tunable bias-variance trade-off | Introduces the lambda hyperparameter; relies on value estimates, so critic error propagates into the advantage |
| [PPO](https://arxiv.org/abs/1707.06347) `core` `✓` | 1707.06347 | Clipped ratio replaces the KL constraint | TRPO's constrained optimization needs second-order information and is costly to implement; need an approximation trainable with standard first-order optimizers | Clip is a heuristic constraint with no monotonic-improvement guarantee; token-level ratio variance accumulates over long sequences (the object F4 re-examines) |
| [Ziegler RLHF](https://arxiv.org/abs/1909.08593) `core` `✓` | 1909.08593 | Reward replaced by a learned RM, with an explicit KL penalty in the objective | Human preferences cannot serve directly as a scalar reward, so an RM must be trained first; KL keeps the policy from drifting off the SFT distribution | Requires the three-stage pipeline (SFT->RM->RL); RM error enters the gradient directly |
| [Stiennon summarization](https://arxiv.org/abs/2009.01325) `core` `◆` | 2009.01325 | Folds the KL coefficient into a per-token penalty, scaling preference training | In long-form generation the RM gives only a terminal scalar; per-token KL stabilizes long sequences | The KL coefficient is length-sensitive and must be tuned by token count |
| [InstructGPT](https://arxiv.org/abs/2203.02155) `core` `✓` | 2203.02155 | Adds PPO-ptx: mixes pretraining log-likelihood into the RL objective | Pure RL degrades the model on non-target tasks | The mixing ratio becomes a new hyperparameter, and pretraining data must be retained |
| [Anthropic HH](https://arxiv.org/abs/2204.05862) `core` `✓` | 2204.05862 | Iterative online: each round resamples preference data with the current policy and retrains the RM | An offline RM drifts from the current policy's distribution, invalidating the preference signal | Human annotation is needed every round; cost grows linearly with rounds |
| [WebGPT](https://arxiv.org/abs/2112.09332) `branch` `◆` | 2112.09332 | Uses rejection sampling instead of policy-gradient updates in an interactive environment | Tool-use action spaces are discrete and require external execution, making gradient methods awkward | Only best-of-n style filtering; low sample efficiency |

### F2 Baseline · Dropping the critic: baselines from sampling statistics (10 entries)

The 2024 motivation was cost: the value network doubles memory and resident models. Since policy gradient only needs the relative quality of actions under the same state, a learned network for the baseline may be unnecessary. ReMax uses the reward of a single greedy sample, RLOO the leave-one-out mean of k samples, GRPO the group mean divided by within-group std.
GRPO keeps PPO's clip and drops the critic, so it is a child of PPO, not of DPO — this is also its boundary with the offline axis. The forty-plus G-named variants that follow mostly change where this division and normalization sit: divide by std or by length, within-group or global, whole group or negatives only.

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [ReMax](https://arxiv.org/abs/2310.10505) `core` `✓` | 2310.10505 | Baseline = reward of a single greedy sample | The value network doubles memory and resident models; want to drop the critic at minimal cost | Needs an extra greedy decode each step; a single-sample baseline is noisier than a multi-sample mean |
| [RLOO](https://arxiv.org/abs/2402.14740) `core` `✓` | 2402.14740 | Baseline = leave-one-out mean over k samples | The critic is costly and unstable to train; want an unbiased baseline without learning a network | Needs k samples per prompt, so sampling cost rises with k; treats the whole response as one action, with no token-level credit assignment |
| [GRPO](https://arxiv.org/abs/2402.03300) `core` `✓` | 2402.03300 | Baseline = group mean, divided by within-group std | In LLMs, PPO's value network doubles memory and training cost; relative quality within a same-prompt group suffices to estimate advantage | Dividing by within-group std and length normalization introduces statistical bias (corrected by Dr.GRPO); needs multiple samples per prompt, and all-correct/all-wrong groups give zero advantage |
| [Dr.GRPO](https://arxiv.org/abs/2503.20783) `core` `✓` | 2503.20783 | Removes the std and length terms to correct statistical bias | GRPO's length and std normalization carry systematic bias: they encourage longer wrong answers and weight by difficulty incorrectly | Without normalization the advantage scale varies with the task's reward distribution, so learning rate and other hyperparameters need retuning |
| [REINFORCE++](https://arxiv.org/abs/2501.03262) `branch` `✓` | 2501.03262 | Baseline is not the group mean; advantage is normalized over the global batch | Group size is memory-bound and the group mean is still high-variance; global normalization exploits whole-batch statistics | Cross-prompt normalization couples prompt difficulty; advantages on easy and hard prompts are no longer comparable |
| [LOOP](https://arxiv.org/abs/2502.01600) `branch` `✓` | 2502.01600 | Leave-one-out mean baseline, but keeps PPO's clip | Plain RLOO has no clip, so update steps are uncontrolled; LOOP treats clip as a necessary stabilizer | Returns to the off-policy correction problem of token-level importance ratios, whose pathology GSPO later identifies |
| [NSR](https://arxiv.org/abs/2506.01347) `branch` `✓` | 2506.01347 | Reinforces only negative-sample groups; no update on positive groups | Positive samples are already solved, so reinforcing them only adds entropy; negatives mark the capability boundary | Discards positive-sample gradients; convergence depends on negative quality and mixing ratio |
| [RLOO on deep research](https://arxiv.org/abs/2510.15862) `tail` `✓` | 2510.15862 | Keeps the objective; provides task-level evidence and attributes gains to on-policy-ness | Differences between RLOO and GRPO are observed on multi-turn retrieval tasks and need explanation | Conclusions are task-specific and cannot be extrapolated to general superiority |
| [Shrinkage Baselines](https://arxiv.org/abs/2511.03710) `tail` `✓` | 2511.03710 | Baseline uses James-Stein shrinkage, with leave-one-out at two levels (within- and across-sample) | With few samples the leave-one-out mean is noisy; shrinkage borrows strength from the global mean | Shrinkage strength is a new hyperparameter, and between-group variance must be estimated |
| [Instance-Level Sampling](https://arxiv.org/abs/2511.22177) `tail` `✓` | 2511.22177 | Schedules sample count and baseline per context instead of a uniform $G$ across the batch | Reward variance differs widely across prompts; a uniform $G$ wastes budget on easy prompts and starves hard ones | Requires online per-prompt variance estimation; the scheduling itself adds overhead |

### F3 Critic · After 2025: why the critic came back (5 entries)

Dropping the critic holds on short-chain tasks; on long-chain reasoning the advantage variance grows again. This family records the 2025 swing-back: the abandoned component returns at higher cost.
VinePPO uses Monte Carlo returns to diagnose the value net's inaccuracy, VC-PPO adds value calibration and decouples GAE's critic lambda from policy lambda, VAPO fixes length-adaptive GAE and adaptive KL into a paradigm. Reading this family, note: it is not 'the critic is better' but 'whether the critic is worth it' changes with task length.

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [VinePPO](https://arxiv.org/abs/2410.01679) `branch` `✓` | 2410.01679 | Monte Carlo returns replace the value net | The value net estimates advantage poorly on long reasoning chains, misassigning credit; Monte Carlo returns diagnose and replace it | Each intermediate state needs multiple rollouts, multiplying sampling cost |
| [VC-PPO](https://arxiv.org/abs/2503.01491) `branch` `✓` | 2503.01491 | Adds value calibration (value pretraining + calibration) and decouples critic/policy lambda in GAE | On long sequences the critic's output scale mismatches true returns; only after calibration is it safe to use as a baseline | Calibration needs extra value-pretraining data, and decoupled lambda means two hyperparameter sets |
| [VAPO](https://arxiv.org/abs/2504.05118) `branch` `✓` | 2504.05118 | Length-adaptive GAE + adaptive KL | The critic-free route hits a variance bottleneck on long chains; systematically fixes value calibration, length-adaptive GAE and stable KL to demonstrate the ceiling of the value-based route | Reintroduces the value network and calibration cost; memory and pipeline complexity exceed the critic-free route |
| [PF-PPO](https://arxiv.org/abs/2409.06957) `branch` `✓` | 2409.06957 | Filters samples by RM confidence before the PPO update | The RM is noisy on out-of-distribution samples; mislabeled samples in the gradient bias the policy | The filter threshold sets the effective sample size; too strict stalls training |
| PSGPO `tail` `◆` | — | Feeds step-level process-supervision signals into the policy-gradient advantage | Outcome reward is too sparse; step-level supervision gives denser credit assignment | Process annotation is costly, and step-level signals may conflict with the terminal reward |

### F4 Trajectory and clip · On long sequences, token-level ratios break down (17 entries)

GRPO dropped the critic but left PPO's token-level importance ratio in place. As sequences grow, ratio variance accumulates with length, and hard clip starts erring in both directions: what should be clipped is not, what should not be clipped is.
DAPO's four pieces (asymmetric clip, dynamic sampling, token-level loss, overlong shaping) patch without changing the framework; GSPO changes the level, lifting the importance ratio to sequence level; a 2026 family begins replacing hard clip with soft trust regions. This is the largest family in the book, because clip is the one constant PPO left that 'looks like it need not change'.

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [DAPO](https://arxiv.org/abs/2503.14476) `core` `✓` | 2503.14476 | Asymmetric clip + dynamic sampling + token-level loss + overlong shaping | Scaling GRPO brings entropy collapse, zero-gradient samples and overlong-response reward noise; needs engineering fixes without changing the framework | The four pieces introduce coupled hyperparameters (clip thresholds, filter ratio, overlong buffer), raising tuning cost |
| [GSPO](https://arxiv.org/abs/2507.18071) `core` `✓` | 2507.18071 | Sequence-level importance ratio replaces token-level | Token-level ratio variance runs out of control on long sequences and MoE, and hard clip kills learning signal; reward is sequence-level, so the ratio should be too | Sequence-level ratios lose token-level credit resolution; the clip range must be retuned at sequence scale |
| [CISPO](https://arxiv.org/abs/2506.13585) `core` `✓` | 2506.13585 | Clips the importance weight itself, without min-truncating the gradient | Hard clip zeroes the gradient of out-of-bound tokens, losing much learning signal in long reasoning | Weights are still clipped, equivalent to down-weighting rather than dropping off-policy tokens; convergence rate depends on the threshold |
| [GMPO](https://arxiv.org/abs/2507.20673) `branch` `✓` | 2507.20673 | Geometric mean of token-level ratios enters the objective, replacing the arithmetic mean | The arithmetic mean is dominated by a few outlier tokens; high variance and collapse on long sequences | The geometric mean is sensitive to extreme small values; underflow must be guarded |
| [SAPO (soft gating)](https://arxiv.org/abs/2511.20347) `branch` `✓` | 2511.20347 | Sigmoid soft gating replaces hard clip | Hard clip has discontinuous gradients at the boundary; soft gating keeps a down-weighted gradient for out-of-bound samples | Gating temperature becomes a new hyperparameter; too soft equals no clipping |
| [LUFFY](https://arxiv.org/abs/2504.14945) `branch` `✓` | 2504.14945 | Mixes off-policy traces from a stronger external model into on-policy sampling, with importance correction | Pure on-policy never samples a success on hard problems, so learning stalls | Off-policy traces deviate from the current policy, so correction variance is large |
| [TreePO](https://arxiv.org/abs/2508.17445) `branch` `✓` | 2508.17445 | Rollouts become tree search, with branches sharing prefixes | Recomputing prefixes in long-chain reasoning wastes compute | Tree structure breaks i.i.d. samples; advantage must be recomputed per branch |
| [ProRL](https://arxiv.org/abs/2505.24864) `branch` `✓` | 2505.24864 | Periodically resets the reference policy to extend training | A fixed reference pulls the policy back to the old distribution after long training, suppressing exploration | Reset cadence is a new hyperparameter; too frequent equals abandoning the KL constraint |
| [SAPO (single-rollout)](https://arxiv.org/abs/2608.19842) `tail` `✓` | 2608.19842 | One sample per prompt; token-level gating weights within the single trace | Multi-sampling per prompt is too costly in multi-turn agent settings | A single trace has no within-group contrast; advantage can only come from token-level signals |
| [GRESO](https://arxiv.org/abs/2506.02177) `tail` `◆` | 2506.02177 | Filters prompts by estimated pass rate before rollout, sampling only "learnable" problems | All-correct/all-wrong problems contribute zero gradient, wasting the sampling budget | Estimating pass rate itself requires sampling and is inaccurate at cold start |
| [DARS](https://arxiv.org/abs/2508.13755) `tail` `◆` | 2508.13755 | Stages extra sampling on hard problems, allocating rollout budget by current success rate | A fixed sample count is insufficient on hard problems and redundant on easy ones | Stage boundaries and budget rules are new hyperparameters |
| [Pass@k Training](https://arxiv.org/abs/2508.10751) `tail` `◆` | 2508.10751 | Uses the pass@k estimate directly as reward, replacing 0/1 rule reward | 0/1 reward is almost always 0 on hard problems, giving no gradient; pass@k provides a continuous signal | Estimating pass@k needs multiple samples and is not fully aligned with the single-attempt-correct objective |
| [GPPO](https://arxiv.org/abs/2610.13015) `tail` `✓` | 2610.13015 | Treats clip location and clip granularity as a 2-D design space, unifying the variants | Each variant changes only one dimension, lacking a common coordinate system | The framework produces no new algorithm, only taxonomy |
| [iGRPO](https://arxiv.org/abs/2602.09000) `tail` `✓` | 2602.09000 | Builds a new group from the previous round's best-of-n and resamples, iterating within-group contrast | Single-round group quality is poor; hard groups are all wrong | Iteration adds rounds, and self-feedback may reinforce errors |
| [CATPO](https://arxiv.org/abs/2606.08346) `tail` `✓` | 2606.08346 | Adds curriculum difficulty scheduling and tree-search critique augmentation | Under a fixed difficulty distribution the policy plateaus | Curriculum cadence couples with critique quality; implementation is complex |
| [RGRA](https://arxiv.org/abs/2603.18756) `tail` `✓` | 2603.18756 | Redistributes within-group reward by difficulty, changing the grouping basis of advantage | Std degenerates when a group is all-correct/all-wrong; redistribution creates contrast | Redistribution rules are hand-designed and may introduce new bias |
| [FIPO](https://arxiv.org/abs/2603.19835) `tail` `✓` | 2603.19835 | Weights tokens by future-KL influence, moving credit assignment earlier | Terminal reward assigns too little credit to early tokens | Future KL needs extra forward passes; cost rises with length |

### F5 Reward and advantage · Leave sampling alone, change only the signal (9 entries)

The division of labor with F4: F4 changes sampling and the trust region, F5 leaves sampling alone and changes only the reward signal and advantage normalization. On the same batch of traces, how advantage is computed, normalized, whether to add length penalty or entropy reward, changes the gradient's shape without changing the sampling distribution.
Internal disagreement concentrates in two places: whether advantage should be standardized within-group or globally (cross-prompt difficulty coupling), and whether the length term enters reward or loss — the latter directly decides whether long answers are encouraged or penalized.

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [KTAE](https://arxiv.org/abs/2505.16826) `branch` `◆` | 2505.16826 | Adds token-level criticality scoring (Fisher exact test + TF-IDF-style weights) on top of group advantage | — | Token-level scoring relies on statistical constructs; many hyperparameters, tuned per task |
| [Bregman PO](https://arxiv.org/abs/2602.04380) `branch` `✓` | 2602.04380 | Replaces KL with a general Bregman divergence $D_\phi$ defined by a learned mirror map | — | The mirror map must be learned (authors report only +0.3-0.7 accuracy gain; main benefits are variance and efficiency) |
| [ASPO](https://arxiv.org/abs/2508.19201) `tail` `◆` | 2508.19201 | Keeps the reward function; adds a controlled bias to advantage, clamped within $\pm k A$ | — | Bias strength $\delta$ and clamp coefficient $k$ are two new hyperparameters; bias direction needs a prior |
| [CHORD](https://arxiv.org/abs/2508.11408) `tail` `◆` | 2508.11408 | Adds an SFT auxiliary loss beside the GRPO loss, weighted dynamically by a global coefficient $\mu$ and token-level function $\phi$ | — | Two weight functions to tune; SFT data distribution differs from the RL sampling distribution |
| [PAPO](https://arxiv.org/abs/2507.06448) `tail` `◆` | 2507.06448 | In multimodal settings, adds mask KL and two entropy regularizers to the objective; reward includes a perception-alignment term | — | The perception term needs visual annotation or an alignment model; multimodal-only |
| [Posterior-GRPO](https://arxiv.org/abs/2508.05170) `tail` `◆` | 2508.05170 | Scores reasoning with a contrastive process reward model, rewarding only successful processes | — | The process reward model must be trained separately, and process-correctness judgment is itself noisy |
| [EDGE-GRPO](https://arxiv.org/abs/2507.21848) `tail` `◆` | 2507.21848 | Uses token-level entropy as an extra advantage source and applies guided error correction to wrong samples | — | Entropy may conflict with correctness; the correction branch adds implementation complexity |
| [GHPO](https://arxiv.org/abs/2507.10628) `tail` `◆` | 2507.10628 | Judges difficulty by pass rate and inserts refined prompts on hard problems for guided imitation | — | Refined prompts must be generated externally, changing the input distribution |
| [DRPO](https://arxiv.org/abs/2606.09821) `tail` `✓` | 2606.09821 | Replaces DPPO's binary TV hard mask with divergence regularization, keeping the trust region but softening the constraint | — | Divergence threshold and regularization strength must be tuned jointly; softening loses the hard guarantee |

### F6 Structure · After the single-turn assumption fails (4 entries)

The first ten chapters assume the training unit is 'one question, one answer, one terminal reward'. Multi-turn dialogue, tool use, and repo-level code tasks break this assumption: intermediate steps have no labels, terminal reward is sparse, credit assignment has nowhere to land.
SWE-RL back-infers the whole trace from whether the final patch passes tests, StarPO shifts the objective to trajectory-level expected reward with PPO-style updates over multi-step interaction, GiGPO aligns the grouping structure to episode and step levels. This family has few methods, but they are the entry point of Line 1 into agent settings.

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [StarPO / RAGEN](https://arxiv.org/abs/2504.20073) `branch` `✓` | 2504.20073 | Objective shifts from single-trace reward to trajectory-level $\mathbb{E}[R(\tau)]$, with PPO-style updates over multi-step interaction | Single-step reward cannot express whole-task success; intermediate steps in multi-turn have no labels | Trajectory-level reward is sparse; credit assignment is hard on long traces |
| [GiGPO](https://arxiv.org/abs/2505.10978) `branch` `✓` | 2505.10978 | Adds a same-state-step grouping beyond trajectory grouping, giving episode- and step-level advantage | Trajectory grouping is high-variance on long traces; actions under the same state are comparable | Requires judging state equality; prefix hashing or semantic matching both have error |
| [ARPO](https://arxiv.org/abs/2507.19849) `branch` `✓` | 2507.19849 | Densifies sampling where entropy rises after tool returns, using entropy increments for step-level advantage attribution | Model uncertainty spikes after tool calls - the densest learning signal | Entropy threshold and densification factor are new hyperparameters; sampling cost rises |
| [SWE-RL](https://arxiv.org/abs/2502.18449) `tail` `◆` | 2502.18449 | Software-evolution data + patch-similarity reward | Real-world software engineering lacks large-scale verifiable-reward data; open-source evolution history (issues/PRs/patches) is a naturally available supervision source | Patch-similarity reward is not execution verification; it may reward patches that look similar but are functionally wrong |

## Line 2: Offline preference optimization

### F7 Offline axis · DPO and its six degrees of freedom (53 entries)

DPO compresses the entire RL loop into a classification loss via one closed-form reparameterization: no sampling, no RM, no critic. The cost is a reference model, and the training data drifts ever further from the current policy.
The fifty-plus variants split into six groups by 'which degree of freedom they move': objective shape (B1), reference model (B2), granularity (B3), sampling loop (B4), length (B5), multi-objective and safety (B6). The fastest way to read this family is to start with B4 — SPIN self-play, OAIF self-reward, HPO hybrid RL all reconnect DPO to the sampling loop, admitting that the end of the offline assumption is online.

**Root | The root of the offline axis: DPO itself**

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [DPO](https://arxiv.org/abs/2305.18290) `✓` | 2305.18290 | Replaces the hinge with $\log\sigma$ and eliminates the reward model via the closed-form optimal policy | Hinge gradients are sparse; and the KL-constrained form is worth keeping | Needs a reference model; the distribution-shift problem was repeatedly criticized later |

**B1 | Objective shape**

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [RRHF](https://arxiv.org/abs/2304.05302) `✓` | 2304.05302 | Scores multiple candidates with an RM and aligns probability order to score order via a ranking hinge loss, bypassing the PPO sampling loop | The three-stage RLHF pipeline is complex and unstable; want alignment as simple as SFT | Needs an external RM to score candidates; ranking signal is coarse, with no token-level credit |
| [SLiC-HF](https://arxiv.org/abs/2305.10425) `✓` | 2305.10425 | Hinge loss + cross-entropy regularizer replaces a pure ranking loss | The hinge gives zero gradient once ranking is correct; cross-entropy pulls probability toward the reference response | Regularizer lambda needs tuning and partly duplicates the SFT objective |
| [IPO / ΨPO](https://arxiv.org/abs/2310.12036) `✓` | 2310.12036 | Replaces $\log\sigma$ with a squared loss on the difference of log-ratios | The $\sigma$ form is biased under deterministic preference assumptions; squared loss gives a consistent estimator | Loses the probabilistic interpretation and is more sensitive to noisy labels |
| [CPO (contrastive)](https://arxiv.org/abs/2401.08417) `✓` | 2401.08417 | Adds a contrastive loss alongside NLL so rejected-response probability explicitly decreases | DPO only pushes the relative gap, not absolute probability; both may rise | The two weights must be balanced; the contrastive term is sensitive to negative quality |
| [KTO](https://arxiv.org/abs/2402.01306) `✓` | 2402.01306 | Prospect-theory utility replaces the pairwise difference, using only per-sample good/bad labels | Preference pairs are expensive to annotate; pointwise feedback (good/bad) is easier to obtain | Loses within-pair relative information; the utility function carries a loss-aversion parameter |
| [GPO (generalized)](https://arxiv.org/abs/2402.05749) `✓` | 2402.05749 | Unifies $\sigma$ and squared loss into a general f-divergence form | Variants look different but are the same family with different divergence choices | High abstraction; concrete tasks still require choosing a divergence |
| [EXO](https://arxiv.org/abs/2402.00856) `✓` | 2402.00856 | Optimizes the partition function exactly via noise-contrastive estimation, avoiding DPO's approximation | DPO approximates the partition function with $\pi_{\mathrm{ref}}$, which is theoretically inexact | Needs extra negative sampling; training cost rises |
| [ULMA](https://arxiv.org/abs/2312.02554) `✓` | 2312.02554 | Mixes pairwise preference loss with pointwise (demonstration) loss | A single preference signal is incomplete; demonstration data carries extra information | The mixing ratio of the two data types is a new hyperparameter |
| [VPO](https://arxiv.org/abs/2405.19320) `✓` | 2405.19320 | Introduces a value function into preference optimization, unifying online and offline | Offline DPO has no value estimate, so it cannot be reused when going online | Requires training a value model, returning to critic cost |
| [SimPER](https://arxiv.org/abs/2502.00883) `✓` | 2502.00883 | Minimalist loss: relative penalty on the chosen response only, removing hyperparameters | DPO's hyperparameters (beta, reference model) create a tuning burden | The minimalist form lacks constraints for out-of-distribution generalization |
| [DPO-Positive](https://arxiv.org/abs/2402.13228) `✓` | 2402.13228 | Adds a term in the logit to push down the absolute-probability floor of rejected responses | Observed failure mode: DPO pushes up both chosen and rejected probabilities | The new coefficient needs tuning; too large causes over-penalization |

**B2 | Reference model**

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [ORPO](https://arxiv.org/abs/2403.07691) `✓` | 2403.07691 | Adds an odds-ratio penalty to the SFT loss, completing preference alignment in one stage without a reference model or separate alignment stage | The two-stage SFT+DPO is costly, and SFT itself raises rejected-response probability | Penalty strength lambda needs tuning; mixing alignment into SFT couples data ratio and objective |
| [SimPO](https://arxiv.org/abs/2405.14734) `✓` | 2405.14734 | Uses length-normalized average log-likelihood as implicit reward, drops the reference model, and adds a target margin gamma | DPO's implicit reward mismatches the length-normalized likelihood used at generation, and the reference model consumes memory | Dropping the reference loses the KL anchor, easing distribution drift; gamma and beta must be tuned jointly |
| [TR-DPO](https://arxiv.org/abs/2404.09656) `✓` | 2404.09656 | Keeps the reference model but updates it with training progress (dynamic reference) | A fixed reference pulls the policy back to the old distribution after long training | Update cadence is a hyperparameter; too fast equals abandoning the KL anchor |
| [NPO](https://arxiv.org/abs/2404.05868) `✓` | 2404.05868 | Builds the loss from negative preferences (rejected samples only) and drops the reference model | Unlearning settings have only negatives; DPO collapses there | With only negatives, over-penalization is easy; early stopping is needed |
| [SimNPO](https://arxiv.org/abs/2410.07163) `✓` | 2410.07163 | Simplifies NPO: removes length normalization and the complex log-sigmoid form | NPO's $\frac{2}{\beta}\log\sigma$ form is cumbersome to implement and beta-sensitive | Simplification loses some theoretical guarantees |
| [IRPO](https://arxiv.org/abs/2404.19733) `✓` | 2404.19733 | Iterative: each round rescores reasoning steps with the current model and rebuilds preference pairs | Single-round DPO saturates quickly on reasoning tasks | Iteration rounds and resampling are costly |

**B3 | Granularity**

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [TIS-DPO](https://arxiv.org/abs/2410.04350) `✓` | 2410.04350 | Token-level importance sampling: decomposes the sequence ratio into a truncated token product | Sequence-ratio variance grows exponentially with length | Per-token truncation changes the objective; bias is uncontrolled |
| [SparsePO](https://arxiv.org/abs/2410.05102) `✓` | 2410.05102 | Sparse mask $m(y_{<t})\in[\epsilon,1]$ applies preference only to tokens judged critical | Whole-sentence pressure pushes irrelevant tokens too, adding noise | Mask judgment relies on heuristics; misses lose signal |
| [mDPO](https://arxiv.org/abs/2406.11839) `✓` | 2406.11839 | Adds a conditional preference term in multimodal settings, decoupling visual tokens from text preference | Multimodal errors often lie in visual grounding, not text | Needs visual annotation or an alignment model |
| [M-DPO](https://arxiv.org/abs/2409.02392) `✓` | 2409.02392 | Granularity set to multi-turn interaction; builds multi-turn preferences with PRM-style step rewards | Single-turn preference cannot express error accumulation across turns | Needs a process reward model; annotation is costly |
| [SDPO (segment-level)](https://arxiv.org/abs/2501.01821) `✓` | 2501.01821 | Granularity set to segments (a dialogue span within an episode), suited to social agents | Whole-episode preference does not fit multi-turn dialogue; segment level is needed | Segment boundaries depend on task structure |
| [Step-DPO](https://arxiv.org/abs/2406.18629) `◆` | 2406.18629 | Pushes preference pairs down to single reasoning steps, building pairs step by step | When a long chain errs at one middle step, whole-response preference cannot localize it | Step-level pairs need manual or semi-automatic construction |
| [CPO (chain)](https://arxiv.org/abs/2406.09136) `✓` | 2406.09136 | Forms preference pairs from each CoT intermediate step against a reference step | Same as above, with emphasis on CoT structure | Depends on CoT quality; a broken chain invalidates the sample |
| [MCTS-DPO](https://arxiv.org/abs/2405.00451) `✓` | 2405.00451 | Builds step-level preference data via MCTS sampling, weighted by visit counts | Step-level annotation is expensive; tree search can generate it automatically | Tree search is costly, and value estimates depend on rollout count |
| [MAPO](https://arxiv.org/abs/2401.06838) `✓` | 2401.06838 | Builds preferences from translation consistency: non-dominant-language answers align to the dominant language, with consistency as the preference signal into DPO/PPO | Multilingual training data is imbalanced; non-dominant-language reasoning lags significantly | Depends on off-the-shelf translation quality; translation consistency does not guarantee correct reasoning |
| [SPO (sequential)](https://arxiv.org/abs/2405.12739) `✓` | 2405.12739 | Decomposes multi-dimensional preference into sequential alignment: fine-tunes dimension by dimension, with a closed-form optimal policy preserving already-aligned dimensions, no explicit RM | A single preference scalar cannot express multi-dimensional requirements (helpful/harmless); managing multiple RMs is complex | Sequential rounds multiply training cost; dimension order affects the final balance |
| [LiPO](https://arxiv.org/abs/2402.01878) `✓` | 2402.01878 | Casts preference alignment as learning-to-rank, replacing pairwise with listwise ranking losses (DCG/LambdaLoss family) | Pairwise uses only the relative order of two; listwise carries richer ranking information and borrows a mature loss family | Needs list-level ranking annotation; data cost exceeds pairwise |
| [LIRE](https://arxiv.org/abs/2405.13516) `✓` | 2405.13516 | Keeps the loss, changes the reward: listwise ranking reward replaces pairwise implicit reward | Within-list relative order is richer than a single pair | Needs a trained ranking reward model or rules |
| [EPO](https://arxiv.org/abs/2408.16090) `✓` | 2408.16090 | Moves preference optimization into environment interaction (agent tasks), using environment preference pairs | In embodied/agent tasks, "good" is defined by environment feedback, not human stylistic preference | Needs an environment simulator and task-success judgment |

**B4 | Sampling loop**

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [IOPO](https://arxiv.org/abs/2411.06208) `✓` | 2411.06208 | Granularity set to input-output pairs, learning complex instruction following | Instruction-following errors lie in the instruction-output mapping, not style | Needs instruction-level contrastive data |
| [SPIN](https://arxiv.org/abs/2401.01335) `✓` | 2401.01335 | Self-play: current-model generations as rejected, SFT ground truth as chosen, iterating DPO-style training without extra preference annotation | Preference annotation is expensive; want alignment gains even with only SFT data | Ceiling bounded by SFT data quality; late in iteration self-generated negatives approach positives and the signal vanishes |
| [D2PO](https://arxiv.org/abs/2405.01511) `✓` | 2405.01511 | Adds a discriminator to select which online samples enter training | Online samples are noisy; using all biases training | The discriminator must be trained separately and is hard to keep in sync with the policy |
| [SRPO](https://arxiv.org/abs/2406.01660) `✓` | 2406.01660 | Explicitly models preference uncertainty via a minimax formulation | SPIN assumes deterministic preferences; real ones are noisy | Minimax requires alternating optimization; slow convergence |
| [OAIF](https://arxiv.org/abs/2402.04792) `◆` | 2402.04792 | Replaces human annotation with AI annotation (LLM judge), judging preferences immediately after online sampling | Human annotation is the bottleneck; online sampling tracks the current distribution | AI judges have systematic biases (length, format), introducing bias |
| [Online DPO (fast-slow)](https://arxiv.org/abs/2406.05534) `◆` | 2406.05534 | Fast-slow dual policies: fast updates frequently, slow infrequently, competing with each other | Single-policy online updates tend to oscillate | Dual policies double memory and scheduling cost |
| [HPO](https://arxiv.org/abs/2412.10616) `✓` | 2412.10616 | Mixes offline DPO with online RL, with a provably faster convergence rate | Pure offline underuses data; pure online is high-variance | Mixing ratio is a hyperparameter; theoretical conditions are hard to meet in practice |
| [Self-Rewarding](https://arxiv.org/abs/2401.10020) `✓` | 2401.10020 | The model generates its own preference judgments (LLM-as-judge) and self-trains iteratively | How to keep obtaining signal without external annotation | Self-judgment reinforces its own bias; degradation must be guarded |

**B5 | Length**

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [R-DPO (length)](https://arxiv.org/abs/2403.19159) `✓` | 2403.19159 | Adds a length regularizer to the DPO objective to explicitly counter length exploitation | DPO is exploited by length: preferring longer rather than better responses | The regularizer coefficient is a new hyperparameter; too strong hurts samples that genuinely need long answers |
| [LD-DPO](https://arxiv.org/abs/2409.06411) `✓` | 2409.06411 | Does not penalize length itself; desensitizes length in the likelihood (normalization/decomposition) | Linear penalties hurt samples that genuinely need long answers | Desensitization changes the likelihood scale; beta must be recalibrated |
| [SamPO](https://arxiv.org/abs/2406.10957) `✓` | 2406.10957 | Down-sampling/reweighting balances long and short samples in training | Controlling length distribution at the data level is simpler than changing the objective | Reweighting changes the effective sample size and may lose information |

**B6 | Multi-objective and safety**

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [β-DPO](https://arxiv.org/abs/2407.08639) `✓` | 2407.08639 | Makes $\beta$ vary dynamically with training instead of fixed | Fixed beta is too strong early and too weak late in training | The dynamic schedule must be designed |
| [cDPO (critical tokens)](https://arxiv.org/abs/2411.19943) `✓` | 2411.19943 | Defines token-level score $\log s_t$ via contrastive estimation of critical tokens | A few critical tokens decide correctness in reasoning; sequence-level reward is too coarse | Critical tokens must be localized; mislocalization reverses the signal |
| [D2O](https://arxiv.org/abs/2403.03419) `✓` | 2403.03419 | Negatives only; distributional discrimination separates negative from non-negative | Positive annotation is scarce; negatives are easy to obtain | Calibration is hard without positives |
| [BMC](https://arxiv.org/abs/2408.07471) `✓` | 2408.07471 | Explicitly models correlation between responses in pairwise data instead of assuming independence | Responses to the same prompt are correlated; the independence assumption loses information | Correlation modeling adds computation |
| [BCO](https://arxiv.org/abs/2404.04656) `✓` | 2404.04656 | Turns the pairwise objective into binary classification (per-sample calibrated) | DPO calibration degrades when preference pairs are out of distribution | Needs a calibration set; binary classification loses within-pair relativity |
| [rDPO (robust)](https://arxiv.org/abs/2403.00409) `✓` | 2403.00409 | Replaces DPO's BCE with a noise-robust form, with provable bounds | Preference labels have flip noise; DPO gets biased | The robust loss is slightly worse on clean data |
| [DPO-RK (ties)](https://arxiv.org/abs/2409.17431) `✓` | 2409.17431 | Allows ties: three-way preference classification (win/lose/tie) | Real annotation often contains pairs that cannot be separated | Probabilistic modeling of the tie class needs extra parameters |
| [SafeDPO](https://arxiv.org/abs/2505.20065) `✓` | 2505.20065 | Adds a safety constraint to the DPO objective so the policy satisfies safety boundaries | Pure preference alignment does not guarantee harmlessness | The constraint needs a safety classifier or rules, and sacrifices some helpfulness |
| [POWER-DL](https://arxiv.org/abs/2412.09544) `✓` | 2412.09544 | Robust reward + dynamic labels to counter reward hacking | The policy exploits the RM, and labels distort accordingly | Dynamic labels require a re-annotation loop |
| [MODPO](https://arxiv.org/abs/2310.03708) `✓` | 2310.03708 | Decomposes multi-objective into language-margin reward modeling + DPO-style fine-tuning, one model per objective combination, no RL throughout | A single preference cannot fit conflicting objectives; MORLHF is costly and unstable | Each objective needs a separate margin reward model; objective weights are fixed at training time |
| [Cal-DPO](https://arxiv.org/abs/2412.14516) `✓` | 2412.14516 | Adds a calibration term to the DPO objective so preference probabilities align with true win rates | DPO's preference probabilities systematically deviate from true win rates | Calibration needs extra annotation or an estimator |

## Line 3: Rejection sampling and expert iteration

Line 3 looks least like reinforcement learning in form: it does not change the gradient mechanism, only the source of training data. The criterion is cleanest — reward enters only the filtering stage, not the gradient. This line rests on an asymmetry: training data is scarce while verifiers are cheap. The model generates large amounts of reasoning, the verifier filters out the wrong, the correct becomes training data, and the gradient comes only from maximum likelihood.

It is shorter than Lines 1 and 2 but simpler in structure, summarizable as three pieces: verifier, bootstrap, maximum likelihood. STaR establishes the loop form (on wrong answers, give the answer and let it back-generate reasoning, turning hard problems into usable samples), RFT establishes the diversity principle, ReST gives the EM theoretical coordinate and changes 'reinitialize each round' to 'continue from the last round', ReST^EM uses binary feedback to mark the applicability boundary: verification must be cheap, the task approximately verifiable, the initialization not too weak.

Line 3 and Line 1 hit the same wall in 2024 — distribution shift between offline data and the current policy — confirming the two lines are complementary, not substitutes: on reasoning tasks they are often used in series, Line 3 cold-starts, Line 1 scales up. The tree-search lattice extends the Grow step from 'parallel independent traces' to 'a tree sharing prefixes', merging with Line 3 at ReST-MCTS\*.

| Method | id | Stage | What changed | Why | Cost |
|---|---|---|---|---|---|
| [STaR](https://arxiv.org/abs/2203.14465) `core` `✓` | 2203.14465 | Founding bootstrap loop | On wrong answers, gives the answer and generates reasoning (rationalization), turning hard problems into usable samples | Reasoning data is scarce while verifiers are cheap; keeping only correct ones leaves hard problems without samples forever | The verifier checks answers not process; back-generated reasoning may be post-hoc rationalization |
| [RFT / RAFT](https://arxiv.org/abs/2308.01825) `core` `✓` | 2308.01825 | Same loop, scaled | No rationalization; keeps multiple distinct correct solutions per problem | A single correct path overfits one solution; diversity gives a smoother empirical distribution | Samples with wrong reasoning but correct answers increase over rounds |
| [ReST (anchor)](https://arxiv.org/abs/2308.08998) `core` `✓` | 2308.08998 | Alternating Grow + Improve | Scorer replaces verifier, cast as EM: Grow samples and scores, Improve fine-tunes on high-score samples and reuses the policy | Translation-type tasks cannot be directly verified; must rely on a learned scorer | After rounds the training set consists of self-outputs, shrinking diversity; scorer error is harder to detect than gradient error |
| [ReST^EM](https://arxiv.org/abs/2312.06585) `core` `✓` | 2312.06585 | Binary feedback | Scalar scores replaced by binary hard filtering; gains grow with model scale | Verifiable tasks need only right/wrong; hard filtering is less noisy than weighting | Three applicability conditions: cheap verification, approximately verifiable task, not-too-weak initialization |
| [ReST-MCTS\*](https://arxiv.org/abs/2406.03816) `branch` `✓` | 2406.03816 | Tree-search Grow | MCTS guides sampling with the current PRM; traces update both PRM and policy | Linear rollouts miss branches; trees share prefixes to amortize cost | Two objectives share one bootstrap loop and can bias each other |
| [LATS (tree-lattice anchor)](https://arxiv.org/abs/2310.04406) `tail` `✓` | 2310.04406 | Inference-time MCTS | Reasoning steps as actions, self-evaluation as reward; UCT balances exploration/exploitation with backpropagated updates | Real decisions branch naturally; linear chain-of-thought cannot backtrack | Extra search overhead at deployment; relies on reliable step-level scoring |
| [TreeRL](https://arxiv.org/abs/2506.11902) `tail` `✓` | 2506.11902 | On-policy tree | Tree branch structure provides step-level contrast, no trained PRM needed | Training a separate PRM is costly; terminal success/failure of branches sharing a prefix is itself a label | Within-tree samples are not i.i.d.; advantage must be recomputed by branch structure |
| [TreePO](https://arxiv.org/abs/2508.17445) `tail` `✓` | 2508.17445 | On-policy tree, prefix amortization | Same idea as TreeRL, focused on cost amortization via shared prefixes | Tree branches recompute prefixes; cost rises with width | Same as TreeRL; the width-vs-coverage trade-off needs tuning |
| [Tree-GRPO](https://arxiv.org/abs/2509.21240) `tail` `✓` | 2509.21240 | Tree for agent settings | Multiple attempts share prefixes into a tree; advantage split into within-tree and across-tree levels | Multi-turn agent success must be attributed to a step, not the whole trace | The two-level advantage structure is tied to task hierarchy; changing tasks requires redesign |
| [rStar-Math](https://arxiv.org/abs/2501.04519) `tail` `✓` | 2501.04519 | Tree-search data synthesis | MCTS bootstraps a process preference model; code execution serves as verification | Step-level labels are hard to obtain; tree statistics generate them automatically | Tree search is costly; PPM and policy co-evolve and self-reinforce |

The tree-search lattice moves from inference-time to training-time, five stops each solving a concrete problem: LATS erects the tree components (branch statistics, backpropagated updates) at inference time, rStar-Math uses them to synthesize data, TreeRL and TreePO move them into the on-policy training loop, Tree-GRPO brings them into multi-turn agents. The shared cost is also consistent: within-tree samples are not i.i.d., and advantage must be recomputed by branch structure.

## Cross-cut: where reward comes from (5 entries)

The first seven families answer 'how to optimize'; this one answers 'where reward comes from'. With the same objective, each switch of reward source reshapes the whole genealogy: human preference annotation (RLHF) -> AI feedback (RLAIF) -> process reward (PRM) -> verifiable rules (RLVR).
RLVR is not a new algorithm family but a replacement of the reward paradigm: the verifier shifts from 'train a model' to 'write a rule'; once the cost structure changes, Line 3 (rejection sampling) becomes cheap. This is why the genealogy draws the cross-cut as a line, not a family.

| Method | id | What changed | Why | Cost |
|---|---|---|---|---|
| [Constitutional AI (RLAIF)](https://arxiv.org/abs/2212.08073) `✓` | 2212.08073 | Replaces human harmlessness annotation with AI self-critique and revision under constitutional principles; preference labels generated by AI (RLAIF) | Human annotation is costly, hard to scale, and exposes annotators to harmful content | Constitutional clauses and the judge model's systematic biases enter the reward; bias is harder to detect than with human annotation |
| [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) `✓` | 2305.20050 | Replaces terminal reward with step-level process reward (PRM), increasing reward density | Judging only the final answer cannot localize intermediate errors | Step-level annotation is costly, and PRM rewards steps that merely look correct |
| [MATH-SHEPHERD](https://arxiv.org/abs/2312.08935) `✓` | 2312.08935 | Automatically builds step-level labels via Monte Carlo rollouts, replacing manual step annotation | Manual step-level annotation does not scale | Automatic labels depend on rollout quality; positive/negative judgment is noisy |
| [Tulu 3 (RLVR naming source)](https://arxiv.org/abs/2411.15124) `✓` | 2411.15124 | Reward replaced by verifiable rule judgment (answer matching), naming the paradigm RLVR | Rule reward is noise-free, needs no RM, and can be generated infinitely | Only applies to tasks with definite answers; open tasks cannot be verified |
| [DeepSeek-R1](https://arxiv.org/abs/2501.12948) `✓` | 2501.12948 | Keeps the reward type; scales RLVR's scale and training steps to industrial level | Small-scale validation cannot demonstrate the paradigm's ceiling | Training cost is extremely high, and reproducibility depends on undisclosed details |

## Three swing-backs

Tracing this thread back, history shows three structurally similar reversals. They are not coincidence but the same structure recurring under different conditions: whenever a component is deemed removable, once the task distribution shifts, its function is needed again at higher cost.

**2024 · DPO loops back to PPO**

DPO eliminated the entire RL loop via closed-form derivation; a year later controlled experiments (2404.10719) showed it underperforms PPO at equal budget. The end of offline methods is online methods: the B4 group (8 entries) all reconnect DPO to the sampling loop — group-level evidence of this swing-back.

**2025 · Critic returns**

The field spent a year abandoning the value network; after long-chain reasoning rose, advantage variance grew again, and VinePPO's diagnosis, VC-PPO's calibration, VAPO's paradigm brought the critic back. The conclusion is not 'the critic is better' but 'dropping the critic is a task-condition-dependent conclusion, not algorithmic progress'.

**2026 · Hard clip softens**

PPO's clip was treated as an unshakeable default; a whole variant family begins replacing it with soft trust regions. The three swing-backs share a structure: a component deemed removable, once the task distribution shifts, has its function needed again at higher cost.

## Paper library (110 close reads)

The following papers were read in full via the official arXiv HTML; notes keep three sections ABS (official abstract) / EQ (objective equation) / PROSE (method-section excerpt). The notes contain third-party abstracts and body excerpts and are **not distributed with the repo**; locate them by id on the abs page.

<details><summary>Expand 110 papers</summary>

| # | id | Title |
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

## Existing lists and surveys: what works, what does not

This section is the biggest difference between this repo and an ordinary awesome list: existing resources have been tried one by one, writing down what they solve and where they mislead you.

| Resource | Form | What works | What does not |
|---|---|---|---|
| `0xadvait/awesome-post-training` | GitHub list (2026-07 edition) | 7 taxonomy lanes + a 2017-2026 decade timeline + a 13-chapter visual handbook | Self-described "0 release-accepted claims"; a build, not a census; only 44 papers |
| `opendilab/awesome-RLHF` | GitHub list | Index of early RLHF papers and frameworks | No genealogy structure; keyword tags only |
| `opendilab/awesome-RLVR` | GitHub list | Near-complete RLVR paper collection (135 added in one 2026-05 batch) | Organized by venue, not genealogy; no parent-child relations within RLVR |
| `HHHHHejia/Awesome-AgenticLLM-RL-Papers` | Official repo of survey 2509.02547 (TMLR 2026, Survey Certification) | A PPO/DPO/GRPO three-family method comparison table (Clip / KL / mechanism / signal) | **The table links GRPO to 2501.12948 (R1), but GRPO was proposed in 2402.03300 (DeepSeekMath); copying it misattributes the source** |
| `liushunyu/awesome-direct-preference-optimization` | Companion repo of survey 2503.11701 | Four-dimensional taxonomy of DPO variants (data / framework / constraints / model properties) | Covers only the offline axis; tables print titles and venues, not arXiv ids |
| `Jiaaqiliu/Awesome-RL-Reasoning-LMs` | GitHub list | Fairly complete GRPO-variant index with ids | Id quality is uneven; needs per-paper rechecking |
| `zhanglpg` gist "The Lineage of RL Optimization Algorithms for LLMs" | Personal gist (2026-07-19) | The only ready-made "family tree" write-up, structurally close to this atlas | Personal compilation, no peer review, few nodes; not a citable source |
| **2606.16733** "A First-Principles Derivation of LLM Policy Optimization" | arXiv survey (2026-06) | **The formal source of this atlas's two-axis framework**: trajectory side $p_\theta(\tau)$ + reward side $R(\tau)$; its Figure 1 already draws the fan from J(theta) to GRPO to post-GRPO | Explicitly treats DPO as a boundary case without expansion; Agentic and OPD get structure but no lists |
| 2407.16216 v4 | Survey (v1 2024-07 under a different title, v4 2026-05) | Algorithm-level PPO/GRPO comparison across seven dimensions (IS / Clip / Reward / Baseline / Adv Norm / Length Norm / KL / Entropy) | Variant coverage is dated; almost no 2026 nodes |
| 2507.04136 | PPO/GRPO variant survey (accepted to ACM TIST 2026) | Variant taxonomy and experimental comparison | Also stops at mid-2025 |
| 2410.15595 v4 | DPO survey (accepted to TPAMI 2026) | Six RQ groups + objective-function comparison table; the reference list **prints arXiv ids** | Covers only the offline axis |
| 2503.11701 | DPO survey (v1 only) | Four-dimensional taxonomy | Reference list prints only titles and venues; no venue, v1 only |
| Codebases | verl / OpenRLHF / AReaL / open-r1 / TinyZero | Real algorithm switches on the implementation side; can check whether the paper's formula is actually implemented | Not literature |

Conclusion: there is currently no authoritative genealogy with 'REINFORCE -> PPO -> GRPO -> 2026 variant swarm' as its main axis spanning DPO and RLVR. 2606.16733 is the closest, but it deliberately excludes DPO; this repo's figure adds the offline axis, Line 3, and the reward cross-cut on top of it.

## Citation traps

- **List links cannot be trusted directly.** `HHHHHejia/Awesome-AgenticLLM-RL-Papers` points GRPO to `2501.12948` (R1, a diffusion node); the proposing paper is `2402.03300` (DeepSeekMath).
- **Surveys must be cited by their latest version date.** `2407.16216`'s v1 and v4 are two different titles; citing v1 equals citing the wrong reference.
- **Repos and personal gists are discovery channels only.** They are not academic sources; `zhanglpg`'s gist is the only ready-made family-tree write-up, but has no peer review and few nodes.

## Contributing and license

Admission criteria in [`CONTRIBUTING.md`](CONTRIBUTING.md): id, family attribution and anchor, one-line delta, cost — missing any one keeps it out of the table. This README (English, main) is generated by `scripts/gen_readme_en.py` from `data/*.en.csv`; the Chinese version `README.zh.md` by `scripts/gen_readme.py` from `data/*.csv`. Do not hand-edit the tables. The data-extraction script is `scripts/build_data.py`, whose source document is not shipped with the repo by agreement.

Documents and figures CC BY 4.0; scripts and data MIT.

```bibtex
@misc{llm_post_training_rl_atlas,
  title  = {Awesome LLM Post-Training RL: One Objective, Three Lines},
  author = {Zhang, Zhuo},
  year   = {2026},
  url    = {https://github.com/ZZKeepCurious/llm-post-training-rl-atlas}
}
```

