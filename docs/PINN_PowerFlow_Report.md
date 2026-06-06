# PINN 潮流预测项目完整技术报告

## 1. 项目概述

本项目实现了一个基于 **Physics-Informed Neural Network (PINN)** 的交流潮流预测系统。给定有功/无功注入 (P, Q)，预测各母线电压幅值 (Vm) 与相角 (θ)。支持 IEEE 14/118/300 等母线系统，以及任意 pandapower 网络（含 IEEE 123 via pickle）。

**三代演化**：`models/`（纯 GNN）→ `models_pinn/`（GNN + 基础物理）→ `models_pinn_2/`（当前主线，Ybus 辨识 + 物理消息传递）

导纳矩阵 (Ybus) 支持三种设定：**已知 (known)**、**完全未知 (unknown)**、**部分未知 (partial)**。

---

## 2. 输入与输出

### 2.1 数据生成（Pandapower 时序潮流）

- **输入**：pandapower 网络（内置标准网络或外部 pickle）、负荷时序曲线（日变化 + 噪声）
- **输出**：
  - `graph_info.pkl`：图结构与导纳
    - `edge_index` [2, n_edges]：边连接（单向，加载时自动双向化）
    - `edge_attr` [n_edges, 4]：边特征 (r, x, max_i, length)
    - `Ybus_G`, `Ybus_B` [n_buses, n_buses]：导纳矩阵实部/虚部
    - `base_mva`, `n_buses`
    - `mask_G`, `mask_B`（仅 partial 模式）
  - `samples/*.npz`：每个样本
    - `x` [n_buses, 5]：节点特征
    - `vm_pu`, `va_degree`：标签（电压幅值、相角）
    - `y_pf`（可选）：支路有功/无功潮流，用于 branch loss

### 2.2 节点特征 x 的构造

| 列索引 | 含义 | 说明 |
|--------|------|------|
| 0 | P (MW) | 有功注入 |
| 1 | Q (Mvar) | 无功注入 |
| 2 | vn_kv 归一化 | 母线基准电压 |
| 3 | slack 标识 | 1=平衡母线，0=非平衡 |
| 4 | 非 slack 标识 | 1=PQ/PV，0=平衡 |

### 2.3 训练阶段输入输出

**模型输入（每个 batch）**：
- `x` [n_nodes, 5]：节点特征（标准化）
- `edge_index` [2, n_edges × 2]：双向边（dataset.py 加载时自动扩展）
- `edge_attr` [n_edges × 2, 4]
- `slack_mask` [n_nodes]：平衡母线 mask
- `va_ref_norm`：slack 母线参考相角（标准化后，从数据自动检测而非硬编码为 0）

**模型输出**：
- `y_vm` [n_nodes]：电压幅值预测（标准化域）
- `y_va` [n_nodes]：电压相角预测（弧度，标准化域）

---

## 3. 模型结构

项目提供两种可选模型，由 `--model_type` 控制。

### 3.1 GAT 模型 (GNNPowerFlow)，`--model_type gat`（默认）

采用 **GAT (Graph Attention Network)** 进行消息传递：

```
输入 x [n, 5] → GATConv(5→hidden) → LayerNorm → ReLU → Dropout
             → GATConv(hidden→hidden) → LayerNorm → ReLU → Dropout  (× num_layers)
             → hidden [n, hidden]

y_vm = MLP_vm(hidden)  → [n]
y_va = MLP_va(hidden) + va_skip(x[:, :2])  → [n]
```

- **GATConv**：图注意力，支持边特征 `edge_dim=4`
- **va_skip**：用 P、Q 做 skip connection，辅助相角预测
- **slack 约束**：对 `slack_mask=True` 的节点，将 `y_va` 强制设为 `va_ref_norm`

### 3.2 物理消息传递模型 (PhysicsGNN)，`--model_type physics`

基于导纳矩阵的迭代物理推断，类似可学习的 Newton-Raphson 迭代（`--n_iters` 控制迭代次数，默认 4）：

```
h = MLP_enc(x)

for k in 1..n_iters:
    (Vr_i, Vi_i) = MLP_volt(h_i)           # 解码当前电压估计
    m_ij^P = G_ij*(Vr_i*Vr_j + Vi_i*Vi_j) + B_ij*(Vi_i*Vr_j - Vr_i*Vi_j)
    m_ij^Q = G_ij*(Vi_i*Vr_j - Vr_i*Vi_j) - B_ij*(Vr_i*Vr_j + Vi_i*Vi_j)
    dP_i = P_inj_i - scatter_add(m_ij^P)   # 功率失配（物理残差）
    dQ_i = Q_inj_i - scatter_add(m_ij^Q)
    h_i ← h_i + MLP_update(h_i, dP_i, dQ_i)   # 学习的电压修正

y_vm, y_va = MLP_out(h)
```

与 GAT 的关键区别：消息编码**真实功率贡献**（Ybus 物理），而非学习注意力权重；每次迭代等价于一步学习的 Newton-Raphson 修正，少量样本时物理归纳偏置更强。

**PhysicsGNN 支持 unknown Ybus 模式**，对 G、B 施加正确物理约束：
- 非对角 B_ij（感性线路）：softplus 约束保持正值
- 对角 B_ii（含并联电纳 shunt）：无约束

### 3.3 导纳参数化 (YbusParameterizer)

| 模式 | 可学习参数 | 约束 |
|------|------------|------|
| **known** | 无 | 固定 G, B |
| **unknown** | G_edge, B_edge [n_edges] + G_shunt, B_shunt [n_buses] | 对角 = 边行和 + shunt 修正；`--constrain_B` 可开启 softplus |
| **partial** | G_param, B_param [n, n] | 仅 mask 区域可学；强制对称 `(W + W^T)/2` |

unknown 模式下 Ybus 组装（含并联 shunt 修正，修复了早期 KCL 对角线错误）：
- 非对角：`G[i,j] = G[j,i] = G_edge[k]`
- 对角（KCL + shunt）：`G[i,i] = -sum_{j≠i} G[i,j] + G_shunt[i]`

---

## 4. 损失函数

### 4.1 总损失形式

$$
\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}} \mathcal{L}_{\text{phys}} + \lambda_{\text{branch}} \mathcal{L}_{\text{branch}} + \lambda_{\text{reg}} \mathcal{L}_{\text{reg}} + \lambda_{\text{sup}} \mathcal{L}_{\text{sup}}
$$

### 4.2 数据损失 (Data Loss)

$$
\mathcal{L}_{\text{data}} = \text{MSE}(y_{\text{vm pred}}, y_{\text{vm true}}) + \lambda_{\text{va}} \cdot \text{MSE}(y_{\text{va pred}}, y_{\text{va true}})
$$

默认 `λ_va = 6.0`。

### 4.3 物理损失 (Physics Loss)

**两种形式，稀疏实现（O(nnz)，预计算非零 Ybus 坐标）：**

#### (1) 极坐标形式 (polar)

$$
P_i = V_i \sum_j V_j (G_{ij}\cos\theta_{ij} + B_{ij}\sin\theta_{ij})
$$
$$
Q_i = V_i \sum_j V_j (G_{ij}\sin\theta_{ij} - B_{ij}\cos\theta_{ij})
$$
$$
\mathcal{L}_{\text{phys}} = \frac{1}{|\text{PQ}|} \sum_{i \in \text{PQ}} \bigl[ (P_i^{\text{inj}} - P_i^{\text{calc}})^2 + (Q_i^{\text{inj}} - Q_i^{\text{calc}})^2 \bigr]
$$

#### (2) BNN 双线性形式 (bnn，默认)

$$
\text{yy} = y_\mu y_\mu^T + y_\omega y_\omega^T,\quad \text{yw} = y_\omega y_\mu^T - y_\mu y_\omega^T
$$
$$
P_{\text{pred}} = \text{sum}(\text{yy} \odot G + \text{yw} \odot B,\,\text{dim}=1) + b_p
$$
$$
Q_{\text{pred}} = \text{sum}(\text{yw} \odot G - \text{yy} \odot B,\,\text{dim}=1) + b_q
$$

- 可选偏置 `bp`, `bq`；`--no_bnn_bias` 时固定为 0
- 两种形式差异 < 1e-14，polar 更易解释，bnn 矩阵化更快

**稀疏加速**：预计算一次非零 `(nz_rows, nz_cols)`，每步 scatter_add 代替 O(n²) 外积。case1354 理论加速 343×；case6470 加速 1710×；每样本内存 case1354 从 7.3 MB → 0.09 MB。

### 4.4 支路损失 (Branch Loss)，`--lambda_branch`

$$
\mathcal{L}_{\text{branch}} = \text{MSE}\bigl(P_{\text{loss pred},ij},\; P_{\text{loss true},ij}\bigr)
$$

$$
P_{\text{loss},ij} = g_{ij}\bigl(V_i^2 + V_j^2 - 2V_iV_j\cos(\theta_i-\theta_j)\bigr)
$$

对 G_edge 提供直接梯度，解决 G_ij 量级差异带来的辨识困难。

### 4.5 正则化与监督辅助损失

- `--lambda_ybus_reg`：L2 正则化 G/B 向物理初值拉近（需 `--phys_init`）
- `--lambda_loss_sup`：对 unknown 模式 G_edge 施加软监督（已知部分提供额外梯度）

---

## 5. 梯度传播路径

| 参数 | 梯度来源 |
|------|----------|
| **GNN 权重** | L_data（Vm、Va 预测误差）+ L_phys（功率残差对 V 的依赖） |
| **G_edge, B_edge** (unknown) | L_phys + L_branch（直接对 G 的梯度） |
| **G_shunt, B_shunt** (unknown) | L_phys（对角 shunt 通过 KCL 参与功率计算） |
| **G_param, B_param** (partial) | L_phys |
| **bp, bq** (BNN) | 仅 L_phys |

---

## 6. 数据工具

### 6.1 基础数据生成

```bash
python -m gnn_pinn.data_generation_pinn.generate_pf_dataset_pinn \
  --net case14 \
  --n_timesteps 2000 \
  --output_dir gnn_pinn/data/case14_pinn
```

**负荷扰动范围建议**（`--scale_min` / `--scale_max`）：
- case14/case118：0.3–1.3（默认）
- case300+：0.85–1.15（防止潮流不收敛）
- 大网络加 `--enforce_q_lims False`

### 6.2 数据增广 (augment_dataset.py)

对每个已收敛样本施加 Gaussian 噪声并重新求解潮流，低成本生成附近有效训练点：

```bash
python -m gnn_pinn.models_pinn_2.augment_dataset \
  --data_dir gnn_pinn/data/case300_pinn \
  --net case300 \
  --n_aug 3 --noise_frac 0.02 \
  --output_dir gnn_pinn/data/case300_pinn_aug
```

### 6.3 N-1 预想故障数据集 (generate_n1_dataset.py)

随机断开线路后重新求解潮流，每个样本携带独立的 edge_index 和 Ybus，用于拓扑泛化训练：

```bash
python -m gnn_pinn.models_pinn_2.generate_n1_dataset \
  --base_data_dir gnn_pinn/data/case14_pinn \
  --net case14 \
  --output_dir gnn_pinn/data/case14_pinn_n1 \
  --n_contingencies 2 \
  --max_lines_out 1
```

---

## 7. 优化与训练配置

- **优化器**：Adam
- **学习率调度**：ReduceLROnPlateau（验证损失不降则缩小 lr）
- **早停**：`--early_stop_patience 80`（连续 N 个 epoch 无改善则停止）
- **数据划分**：70% 训练，15% 验证，15% 测试
- **训练噪声**：`--train_noise`，仅对训练集节点特征加噪，提升鲁棒性

---

## 8. 输出与可视化

训练结束后自动生成：

| 文件 | 内容 |
|------|------|
| `pred_vs_true_sample0.png` | 单个样本 Vm/Va 真值 vs 预测（拓扑图） |
| `scatter_pred_vs_true.png` | 全测试集 Vm/Va 散点图 |
| `03_Ybus_learned_vs_true.png` | 学到的 G/B vs 真实 G/B 热力图 |
| `05_ybus_error_curve.png` | Ybus Frobenius 误差随 epoch 变化 |
| `06_ybus_init_final_delta.png` | G/B 初始、最终、变化量热力图 |
| `07_loss_curves.png` | 总损失、数据损失、物理损失、Vm/Va MAE 随 epoch 变化 |
| `test_results.csv` | 测试集指标（loss, Vm_MAE, Va_MAE） |
| `ybus_history/epoch*.npz` | 每隔 `--ybus_history_every` 轮保存 G/B 快照 |

---

## 9. 运行方式

```bash
# 一键训练 known/unknown/partial 三种模式（case14）
./gnn_pinn/run_all_pinn2.sh
./gnn_pinn/run_all_pinn2.sh --quick   # 快速烟测（5 epoch）

# 单模式示例：GAT + unknown Ybus + 稀疏物理损失
python -m gnn_pinn.models_pinn_2.train \
  --ybus_mode unknown \
  --physics_form bnn \
  --no_bnn_bias \
  --epochs 200

# PhysicsGNN 模型（4 次物理消息传递迭代）
python -m gnn_pinn.models_pinn_2.train \
  --model_type physics \
  --n_iters 4 \
  --ybus_mode known \
  --epochs 200

# 大网络（case118/case300）示例
python -m gnn_pinn.models_pinn_2.train \
  --data_dir gnn_pinn/data/case118_pinn \
  --hidden 128 --num_layers 4 \
  --ybus_mode known \
  --epochs 300
```

### 9.1 完整参数说明

| 参数 | 默认 | 说明 |
|------|------|------|
| `--model_type` | `gat` | `gat`：GAT 注意力；`physics`：PhysicsGNN |
| `--n_iters` | 4 | PhysicsGNN 迭代次数 |
| `--ybus_mode` | `known` | `known` / `unknown` / `partial` |
| `--physics_form` | `bnn` | `polar` 或 `bnn` |
| `--no_bnn_bias` | False | 关闭 BNN 偏置 bp/bq |
| `--hidden` | 64 | 隐层维度 |
| `--num_layers` | 3 | GNN 层数 |
| `--lambda_va` | 6.0 | Va 损失权重 |
| `--lambda_physics` | 0.1 | 物理损失权重 |
| `--lambda_branch` | 0.5 | 支路损失权重（需样本含 y_pf） |
| `--lambda_ybus_reg` | 0.0 | Ybus 向物理初值正则化强度 |
| `--lambda_loss_sup` | 0.0 | G_edge 软监督权重 |
| `--phys_init` | False | unknown 模式用边特征初始化 Ybus |
| `--constrain_B` | False | unknown 模式 softplus 约束 B_edge |
| `--train_noise` | 0.0 | 训练集节点特征高斯噪声标准差 |
| `--early_stop_patience` | 80 | 早停等待轮数 |
| `--ybus_history_every` | 50 | Ybus 快照保存间隔（epoch） |

---

## 10. 已修复的物理建模 Bug

以下四个 bug 于 2026-06-03 修复，修复前模型仍能拟合数据（损失下降），但物理含义不正确。

| Bug | 位置 | 问题 | 修复 |
|-----|------|------|------|
| 单向边 | `dataset.py` | `edge_index` 仅正向 20/186 条边，GAT 消息只能单向流 | 加载时 `cat([ei, ei.flip(0)])`，edge_attr 同步翻倍 |
| partial 非对称 | `ybus_param.py` | G_param 无约束，可学出非对称 Ybus（违背无源网络物理） | 强制 `(G_param + G_param.T)/2` |
| unknown 缺 shunt | `ybus_param.py` | KCL 行和构造对角线，缺少线路充电 shunt，case14 B 矩阵偏差 max=0.29 p.u. | 新增可学习 `G_shunt, B_shunt [n_buses]` 作为对角修正 |
| va_ref 硬编码 | `dataset.py` | `va_ref_norm` 写死 0.0，case118 松弛节点参考角为 30°=0.5236 rad | `_compute_scaler` 中自动从数据检测 slack bus 实际角度 |

---

## 11. 性能参考

| 网络 | 节点数 | 模型配置 | Vm MAE | Va MAE |
|------|--------|----------|--------|--------|
| case14 | 14 | GAT, hidden=64, 3层 | 0.07% pu | 0.11° |
| case118 | 118 | GAT, hidden=128, 4层 | 0.17% pu | 2.0° |
| case300 | 300 | 需 scale 0.85–1.15 + enforce_q_lims=False | — | — |
| case1354+ | 1354+ | 需稀疏物理损失 | 理论可行，未实测 | — |

---

## 12. 小结

本项目将 GAT/PhysicsGNN 与潮流物理约束相结合，通过：

1. **数据损失**：监督电压预测
2. **物理损失（稀疏）**：约束功率平衡（polar 或 BNN 形式，O(nnz) 实现支持大网络）
3. **支路损失**：对 G_edge 提供直接梯度，改善导纳辨识
4. **可学习 Ybus**：known/unknown/partial 三种模式，unknown/partial 下仅通过物理与数据无监督学习
5. **数据增广与 N-1 预想故障**：扩充训练集，提升拓扑泛化能力

实现了端到端可微的 PINN 潮流预测与无监督导纳学习框架，可扩展至 case1354 以上的大规模电网。
