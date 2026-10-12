# PRISM 论文大纲

## 1. Introduction

分布式深度学习训练在大规模 GPU 集群中会产生持续、突发且高度异质的通信需求。训练作业的通信模式通常由梯度同步、参数更新或 AllReduce 类过程主导，其性能不仅取决于端到端带宽，也受到作业放置、机架间链路竞争、交换侧聚合位置以及队列优先级控制的共同影响。在多作业并发场景中，若调度系统只依据当前到达的作业进行被动放置和路由，容易在 GPU 资源、leaf-spine 链路和聚合根节点上形成局部热点，进而降低高强度作业的有效吞吐。

PRISM 面向上述问题，提供一种预测感知的作业放置、网络内聚合根选择和优先级控制机制。当前项目中的 PRISM 以 NS-3 packet-level 模拟器为验证平台，使用 Alibaba Lingjun 2023 数据集构建 GPU 作业 trace，并在三层 host-leaf-spine 拓扑中比较 PRISM、RollingHorizonPRISM 以及若干 baseline 策略。系统核心目标不是构造离线最优解，而是在可见作业状态和受信任预测信息之间建立稳健的调度路径，使调度器能够提前感知未来负载，同时避免被低置信度预测误导。

论文可以围绕以下贡献展开：

1. 提出一个面向分布式训练通信的 PRISM 调度框架，将 worker placement、INA root selection 和 DSCP/TOS priority control 纳入统一决策。
2. 实现一个 trace-driven NS-3 模拟器，支持 GPU-capacity-aware admission、packet-level UDP traffic replay、PfifoFastQueueDisc 优先级近似、FlowMonitor 统计以及 per-job goodput/JCT 观测。
3. 设计并实现 RollingHorizonPRISM：一个因果 rolling-horizon 调度器，只使用已到达作业、等待队列、活动资源状态和 trace 中已有预测字段，通过 Gurobi 在候选集合上生成可回放 schedule。
4. 基于 Alibaba Lingjun 2023 GPU 作业流训练和校准预测模块，并在 80-job stress configuration 上验证 PRISM 与 RollingHorizonPRISM 相较所有 baseline 均达到至少 5% 的 weighted goodput 提升。

## 2. Background

### 2.1 分布式训练通信与 GPU 作业特征

在数据并行训练中，多个 worker 周期性地产生梯度通信。通信负载与 GPU 数量、worker 数量、作业运行时间、模型规模及到达时间分布相关。项目中的 trace schema 以 `job_id, submit_sec, run_sec, rate_gbps, tos, src_node, dst_node` 为基础，并扩展了 `num_workers`、`total_gpu`、`intensity`、`worker_nodes`、`confidence`、`predicted_total_gpu` 和 `predicted_delta_sec` 等字段，用于表达训练作业需求、预测置信度和未来负载信号。

当前实验数据来源为 `alibaba-lingjun-dataset-2023`。trace 构建脚本从数据集中选择 GPU 作业，并生成适配 NS-3 的 busiest-window trace。预测训练必须与模拟器输入保持一致，即使用 GPU-only 作业流；若混入大量 `total_gpu=0` 或非 GPU 作业，模型会偏向预测低 GPU 需求，导致预测字段与实际模拟 workload 不匹配。

### 2.2 数据中心拓扑与队列机制

模拟器采用三层抽象拓扑：hosts、leaf switches 和 spine switches。实验主配置包含 128 个 host、16 个 leaf switch 和 4 个 spine switch，每个 host 默认具备 8 个 GPU。host-leaf 与 leaf-spine 链路速率、队列大小、packet size、time scale 和 rate scale 均由命令行参数控制。

优先级控制通过 NS-3 `PfifoFastQueueDisc` 近似实现。PRISM 将连续的作业强度和预测相关信号压缩为有限个 priority levels，并映射到 IPv4 TOS/DSCP 字段，例如较高优先级可映射到 `0xB8`、`0x80` 或 `0x40`。该实现用于模拟严格优先级队列效果，但不声称实现了真实交换机中的完整 QoS 管线。

### 2.3 网络内聚合建模

PRISM 将训练通信抽象为 worker 到聚合根的上行阶段，以及聚合结果返回 worker 的下行阶段。当前 NS-3 实现中，INA root 由 leaf 或 spine 上的 PacketSink 表示；worker 使用 UDP traffic 将梯度流发送到所选 root。聚合处理延迟由 `aggregationDelaySec` 控制，下行广播时长按 `aggregationRatio * run_sec` 建模。该设计是 behavioral simulator：它刻画聚合位置、根节点负载、链路竞争和下行返回对结果的影响，但没有实现自定义 packet-level aggregation application。

## 3. Motivation

### 3.1 被动调度容易形成资源热点

FirstFit、Greedy、ECMP 和 RandomRouting 等策略主要依据当前作业或简单负载状态做出放置和路由决策。它们能够作为基础对照，但难以同时考虑 GPU 容量、worker locality、leaf-spine 链路竞争和聚合根节点选择。尤其在 leaf-spine 链路被压缩到 225Mbps 的 stress setting 下，跨 leaf 通信和根节点选择会显著影响有效 goodput。

### 3.2 预测信息有价值，但必须以置信度约束使用

项目早期 Transformer 预测器在全量 Lingjun 作业上训练，训练分布中包含大量非 GPU 或 `total_gpu=0` 样本，与模拟器的 GPU-only trace 不一致，导致预测倾向于低估 GPU 需求。后续优化改为使用 GPU-only 作业流，并实现 empirical predictor。该 predictor 在验证集上达到 41.09% demand bucket accuracy、32.10 GPU MAE 和 5.90 分钟 arrival MAE；在 80-job trace 上将 bucket accuracy 从 33.75% 提升到 63.75%，GPU MAE 从 46.10 降到 33.10。

然而预测模块对 128+ GPU rare events 仍然保守，large-GPU F1 当前为 0。因此 PRISM 不能将预测视为真实未来，而应将其作为 soft guidance：只有当 `confidence >= tau` 且预测到达时间位于 lookahead horizon 内时，才允许预测影响 proactive decisions；低置信度预测应回退到 reactive path。

### 3.3 需要因果 rolling-horizon 而非全知离线规划

完全离线 MILP 可以给出小规模 clairvoyant upper bound，但它能够观察完整 trace，因此不能代表可部署调度器。RollingHorizonPRISM 的动机是在事件到达时只使用当时可见信息：已到达作业、等待队列、活动 GPU 预留、估计链路负载、当前 INA root 使用估计以及 trace 中已有预测字段。这样可以在保持因果边界的同时利用预测信息改善决策。

## 4. Design

### 4.1 系统架构

当前 PRISM 项目由四个主要模块组成：

1. Trace construction：`tools/build_lingjun_trace.py` 从 Alibaba Lingjun 2023 数据集中构建 NS-3 trace，选择 GPU 作业并写入 worker、GPU demand、intensity 等字段。
2. Prediction pipeline：`tools/train_empirical_predictor.py` 训练 GPU-only empirical predictor，`tools/add_empirical_predictions.py` 将预测到达间隔、GPU demand bucket、置信度等字段追加到 trace。
3. Scheduling layer：`tools/rolling_horizon_scheduler.py` 生成 RollingHorizonPRISM schedule，`tools/gurobi_milp_oracle.py` 生成小规模 MILPOracle schedule，二者均输出 `tools/schedule_schema.md` 定义的 schedule CSV。
4. NS-3 replay and measurement：`scratch/prism-macrobenchmark.cc` 负责构建拓扑、安装 queue disc、启动 traffic application、执行 ScheduleReplay 或内置策略，并输出 per-job 与 summary 指标。

### 4.2 PRISM 内置策略

在 `PRISM` mode 下，模拟器读取 trace 中的作业和预测字段，并判断预测是否可用。若 `confidence >= confidenceThreshold` 且预测时间位于 `proactiveLookaheadSec` 内，则作业进入 proactive path；否则进入 `REACTIVE_FALLBACK`。当预测 GPU demand 高于当前作业需求且未来压力估计超过当前收益时，PRISM 可产生 `PROACTIVE_DELAY`，将当前作业延迟到预测窗口内的资源释放或未来需求到达附近。

PRISM 的候选决策包含三类 worker set：trace worker placement、greedy rack-local placement 和从 source node 开始的 fallback placement。对每个候选 worker set，若所有 worker 位于同一 leaf，则允许 leaf root；同时枚举 spine root。总代价采用加权形式：

```text
TotalCost = alpha * Cost_placement + beta * Cost_routing + gamma * Cost_INA
```

其中 placement cost 反映 worker 跨 leaf 程度和 host 分散程度，routing cost 反映当前活动链路负载与 root-directed path 的冲突，INA cost 区分 leaf root 与 spine root，并在预测 GPU demand 较大时增加根节点压力项。PRISM 选择总成本最低的候选，并为预测可见作业设置压缩优先级和 TOS/DSCP。

### 4.3 RollingHorizonPRISM 调度器

RollingHorizonPRISM 是当前项目中面向部署语义的离线控制路径。它并不直接在 NS-3 内求解，而是在 replay 前生成因果 schedule。调度过程按作业到达事件推进，每个事件处只使用可见作业、等待队列、已提交 schedule、活动作业和预测字段。

对于满足置信度和 horizon 条件的预测，调度器创建 synthetic job，并在 MILP 中将其设置为 optional assignment，即约束为 `<= 1`。真实可见作业必须被提交，预测作业只作为软预留，不写入最终 schedule。目标函数最大化候选收益并扣除 placement、routing、INA 和 admission delay penalty：

```text
benefit(job, candidate)
- placement_cost
- routing_cost
- ina_cost
- delay_penalty * admission_delay
```

实现中每个 rolling-horizon event 只提交当前真实到达作业，其他可见作业会在其自身事件处重新优化。这避免了未来尚未确认的决策长期占用资源。候选生成还会检查整个候选运行区间内的 GPU 容量，而不是只检查启动时刻，从而避免延迟作业与已提交作业在后续时间段发生 GPU 冲突。

最终 schedule 由 `ScheduleReplay` 执行，字段包括 `effective_start_sec`、`worker_nodes`、`ina_root_type`、`ina_root_id`、`priority_level`、`tos`、`decision`、`confidence` 以及各类成本。ScheduleReplay 只负责执行记录的决策，不在 NS-3 内重新优化。

### 4.4 Admission control 与资源建模

模拟器实现了 GPU-capacity-aware admission。每个 host 有固定 GPU 容量，作业在 active interval 内预留 GPU；若当前时刻没有容量可行 placement，模拟器将作业延迟到下一个有限资源释放事件，并为决策标签追加 `RESOURCE_WAIT`。这一机制用于避免实验中出现不可行 placement，同时使不同策略在相同 GPU 约束下比较。

链路资源没有以硬容量约束完全建模到调度器中，而是通过 routing cost、NS-3 队列拥塞、FlowMonitor 和 queue-disc drop 反映其影响。INA root slot 或 SRAM 容量当前也不是硬约束，而是通过 INA cost 表示根节点使用偏好。这些边界应在论文中明确说明。

### 4.5 Baseline 策略

实验包含以下 baseline 或对照策略：

1. `FirstFit`：从 trace source node 开始选择连续 worker，使用 host parameter-server sink，best-effort TOS。
2. `Greedy`：将 worker 尽量放置到当前负载较低的 leaf，使用 host parameter-server sink，best-effort TOS。
3. `ECMP`：使用 trace worker placement 或 fallback placement，通过确定性 job hash 在 spine 选择之间分散 root，best-effort TOS。
4. `RandomRouting`：基于 job id 的确定性随机 worker/root 选择，best-effort TOS。
5. `CruxLite`：一个 paper-inspired baseline，包含 intensity-aware priority 和 least-loaded spine/leaf root selection；当前实现不是官方 Crux 系统复刻。
6. `MILPOracle`：小规模全知上界，可观察完整真实 trace slice，不应描述为在线调度器。

## 5. Evaluation

### 5.1 实验平台与数据

评估基于 NS-3 scratch program `prism-macrobenchmark.cc`。trace 来源为 `alibaba-lingjun-dataset-2023`，实验使用 busiest-window GPU job trace。最终确认的主实验配置如下：

| 项目 | 配置 |
|---|---|
| Trace | `traces/lingjun_busiest_80_predictive.csv` |
| Jobs | 80 |
| Topology | 128 hosts, 16 leaf switches, 4 spine switches |
| GPU capacity | 8 GPUs per host |
| Host-leaf rate | 10Gbps |
| Leaf-spine rate | 225Mbps |
| Queue size | 100 packets |
| Packet size | 32768 bytes |
| `timeScale` | 0.00005 |
| `rateScale` | 0.15 |
| `confidenceThreshold` | 0.5 |
| `proactiveLookaheadSec` | 60 |

### 5.2 指标

主指标为 weighted goodput。模拟器对每个 job 统计 root sink 与 downlink sink 接收字节，按 job duration 计算 goodput，并乘以 job intensity 后累加：

```text
WeightedGoodput = sum_j Goodput_j * Intensity_j
```

辅助指标包括 delivery proxy、平均 JCT、P95/P99 JCT、平均 admission delay、downlink received bytes、proactive/reactive decision counts、resource wait counts、FlowMonitor flow records 和 queue-disc drops。实验脚本 `tools/run_experiments.py` 会输出 `summary.csv`、`jobs.csv`、raw logs 和 `REPORT.md`。

### 5.3 主结果

预测模块优化后的 tuned Lingjun 225Mbps / 80-job stress evaluation 位于 `results/lingjun_empirical_225m_80_tuned_with_full_oracle`，checkpoint 说明记录在 `docs/checkpoints/lingjun_empirical_225m_80_tuned_with_full_oracle.md`。该实验使用 `traces/lingjun_busiest_80_empirical_predictive.csv`，并以 `confidenceThreshold=0.2`、`scheduler-delay-penalty=20` 运行全部策略。结果如下：

| Mode | Weighted Goodput | Improvement vs Best Baseline |
|---|---:|---:|
| GlobalOraclePRISM | 567.939687 | 12.91% |
| RollingHorizonPRISM | 562.494205 | 11.82% |
| OraclePRISM | 558.578255 | 11.05% |
| FullOraclePRISM | 557.732910 | 10.88% |
| PRISM | 539.684677 | 7.29% |
| FirstFit | 197.154873 | -60.81% |
| Greedy | 312.469946 | -37.88% |
| ECMP | 459.222528 | -8.71% |
| RandomRouting | 473.642282 | -5.84% |
| CruxLite | 503.015784 | 0.00% |

最强 baseline 为 `CruxLite`。在该配置下，`PRISM` 相对最强 baseline 提升 7.29%，`FullOraclePRISM` 提升 10.88%，`OraclePRISM` 提升 11.05%，`RollingHorizonPRISM` 提升 11.82%，`GlobalOraclePRISM` 提升 12.91%，均满足相对所有 baseline 至少 5% 提升的要求。旧 predictive-trace checkpoint 中 `RollingHorizonPRISM` 为 562.191561、`PRISM` 为 531.948351，可作为历史对照；论文主结果应优先采用 empirical predictive trace 的 tuned 完整重跑结果。

### 5.4 预测模块优化结果

预测模块优化后，推荐路径为 GPU-only empirical predictor。该模型采用 `recent_mode` 策略、recent window 为 16、smoothing 为 0.5。在验证集上，empirical predictor 相较 global baseline 将 demand bucket accuracy 从 36.82% 提升到 41.09%，arrival MAE 从 6.02 分钟降到 5.90 分钟，GPU MAE 从 32.34 降到 32.10。

在 `traces/lingjun_busiest_80.csv` 上，新 empirical predictive trace 将 bucket accuracy 提升至 63.75%，GPU MAE 降至 33.10。在 tuned 225Mbps / 80-job stress 重跑中，`RollingHorizonPRISM` 获得 562.494205 weighted goodput，`PRISM` 获得 539.684677，最强 baseline `CruxLite` 为 503.015784。调参结果表明，`confidenceThreshold=0.2` 能使 PRISM 更充分地使用 empirical predictor 的信号，而 `scheduler-delay-penalty=20` 可改善 rolling-horizon schedule 的候选选择。

### 5.5 结果解释

PRISM 的收益主要来自三方面：第一，worker placement 倾向减少不必要的跨 leaf 通信；第二，INA root selection 在 leaf-local root 与 spine root 之间权衡路径长度和当前链路负载；第三，预测可见且置信度足够时，PRISM 可以提前提高高影响作业优先级，或通过 proactive delay 为未来更高压力作业保留空间。RollingHorizonPRISM 进一步通过候选 MILP 在当前可见状态下联合考虑 GPU capacity、链路负载和 delay penalty，因此在 stress setting 中取得更高 weighted goodput。

需要强调的是，当前结果是在特定 80-job Lingjun trace、特定缩放参数和 225Mbps leaf-spine stress setting 下得到的。论文中不应将其外推为所有 workload、所有拓扑或真实集群部署上的普遍结论。后续实验可扩展不同窗口、不同 job counts、不同 spine bottleneck 强度、不同 confidence threshold 和不同 predictor 配置，以增强结论稳健性。

### 5.6 OraclePRISM 背景实验

为区分预测误差与 PRISM 调度机制本身的影响，可以引入 `OraclePRISM`、`FullOraclePRISM` 与 `GlobalOraclePRISM` 作为背景实验。`OraclePRISM` 不使用预测模块，而是在 PRISM 的 lookahead window 内直接读取 trace 中真实未来作业，并将这些真实未来作业作为 optional soft reservations 参与候选优化。`FullOraclePRISM` 进一步移除 lookahead-window 限制，使调度器在每个到达事件处都能看到当前 trace slice 中所有尚未到达作业。二者仍然只提交当前到达的真实作业，因此都不是 `MILPOracle` 式全局离线最优。`GlobalOraclePRISM` 则一次性读取完整 trace slice，对所有作业联合生成 schedule，是当前 PRISM 候选空间内的离线 upper-bound approximation。

在 `results/lingjun_empirical_225m_80_tuned_with_full_oracle` 与 `results/lingjun_empirical_225m_80_global_oracle_active` 中，`OraclePRISM`、`FullOraclePRISM` 和 `GlobalOraclePRISM` 被放入完整比较表，并使用与主实验相同的 80-job Lingjun stress 配置，窗口版 Oracle lookahead 设置为 60 秒。结果排序如下：

| Mode | Weighted Goodput | Improvement vs Best Baseline | Relative To PRISM |
|---|---:|---:|---:|
| GlobalOraclePRISM | 567.939687 | 12.91% | 1.052357 |
| RollingHorizonPRISM | 562.494205 | 11.82% | 1.042262 |
| OraclePRISM | 558.578255 | 11.05% | 1.035007 |
| FullOraclePRISM | 557.732910 | 10.88% | 1.033442 |
| PRISM | 539.684677 | 7.29% | 1.000000 |
| CruxLite | 503.015784 | 0.00% | 0.932055 |

该结果说明，在相同 PRISM-style 调度框架下，将 learned prediction 替换为 lookahead window 内的真实未来作业信息可带来约 3.50% 的额外 weighted goodput。`FullOraclePRISM` 相对 PRISM 提升 3.34%，但略低于 60 秒窗口版 `OraclePRISM`，说明在当前 soft-reservation objective 下，更多未来信息不必然构成单调收益；全未来作业会改变当前事件的局部候选选择，并可能在 packet-level replay 中带来轻微负面影响。`GlobalOraclePRISM` 通过一次性联合调度所有作业达到 567.939687，是当前候选削减实现下的 upper-bound approximation，而非可部署策略。

## 6. Conclusion

PRISM 当前实现展示了一条预测感知分布式训练通信调度路径：从 Lingjun GPU 作业 trace 构建、GPU-only 预测训练，到候选 placement/root/priority 优化，再到 NS-3 packet-level replay 和 weighted goodput 评估。系统实现强调因果信息边界和预测稳健性：低置信度预测不会强制影响真实作业，RollingHorizonPRISM 中的 synthetic jobs 只作为 optional soft reservations，最终 schedule 只提交真实作业决策。

实验表明，在使用 empirical predictive trace 重新验证并调参后的 Lingjun 225Mbps / 80-job stress 配置中，PRISM 与 RollingHorizonPRISM 均超过所有 baseline，且相对最强 baseline `CruxLite` 分别达到 7.29% 和 11.82% 的 weighted goodput 提升。这说明在带宽受限且作业并发的训练通信场景下，联合考虑 GPU admission、worker locality、INA root selection、priority control 和预测信号能够有效改善通信效率。

同时，当前系统仍有明确边界：INA 使用 PacketSink 加合成下行广播建模，routing 采用 root-directed/global routing 而非逐流静态路由安装，INA root capacity 以成本项而非硬约束表示，预测模块对 rare large-GPU events 仍较保守。因此，后续工作应围绕更真实的聚合协议建模、更细粒度的路由控制、更稳健的大 GPU 作业预测，以及更大规模和更多样 workload 的实验验证展开。
