# IEEE123 测试示例（models_pinn_2）

本仓库自带的 `pandapower` 版本（vendored）**不包含** IEEE123 的内置网络对象，因此这里采用一种通用方式：**先把 IEEE123 的 pandapower `net` 对象 pickle 保存下来**，再用仓库里的数据生成脚本读取该 pickle 生成 PINN 数据集，最后跑 `models_pinn_2` 的训练/测试流程（训练脚本结束时会自动在 test split 上评估并出图）。

## 1) 准备 IEEE123 的 `net` pickle

你需要在自己的环境里先构造一个 pandapower 的 IEEE123 `net`（来源可以是你已有的建模脚本/第三方转换器/手工建模）。

保存方式示例：

```python
import pickle

# 假设你已经有一个 pandapower net 变量: net
with open("ieee123_net.pkl", "wb") as f:
    pickle.dump(net, f)
```

## 2) 一键生成数据 + 训练/测试（推荐）

在项目根目录执行：

```bash
export IEEE123_NET_PKL=/abs/path/to/ieee123_net.pkl
./gnn_pinn/run_ieee123_pinn2.sh
```

快速烟测（少量 epoch + 少量时序样本）：

```bash
export IEEE123_NET_PKL=/abs/path/to/ieee123_net.pkl
./gnn_pinn/run_ieee123_pinn2.sh --quick
```

## 3) 输出位置

- checkpoints：`gnn_pinn/checkpoints/pf_ieee123_pinn2_*.pt`
- figures：`gnn_pinn/checkpoints/figures/pf_ieee123_pinn2_*/`
- results CSV：`gnn_pinn/results/test_results.csv`

## 4) 单独生成数据（可选）

```bash
python -m gnn_pinn.data_generation_pinn.generate_pf_dataset_pinn \
  --net ieee123 \
  --net_pickle /abs/path/to/ieee123_net.pkl \
  --n_timesteps 800 \
  --output_dir gnn_pinn/data/ieee123_pinn
```

