# 用 AReno 训练模型玩 Bash Game

Bash Game（巴什博弈）是一种取石子游戏。桌上有 `n` 颗石子，两人轮流取，每次可以取 `1` 到 `m` 颗，拿走最后一颗的人获胜。本例在 Apple Silicon Mac 上使用 MLX 和 `Qwen/Qwen3-4B` 跑 400 步 GSPO 训练，让模型判断当前局面该取几颗，或者是否该认输。

按 [Apple Silicon 和 MLX 安装说明](../docs/getting-started/mlx.rst#requirements-and-installation) 安装 AReno。从仓库根目录运行下面的命令，可以先用 `areno check` 检查环境。

## 1. 生成训练数据

```bash
python examples/agentic/bash_game/dataset_generator.py \
  --output bash-game-train.jsonl --count 128
```

脚本用固定种子生成 128 个不同的局面。每条样本是一组 `n` 和 `m`，加载器把局面和游戏规则写入提示词，最优答案留给评分函数。

先算 `k = n % (m + 1)`。如果 `k > 0`，取 `k` 颗就能给对手留下 `m + 1` 的倍数。例如有 14 颗、每次最多取 3 颗，应该取 2 颗。若 `k = 0`，当前玩家在对手正确应对时没有必胜走法，训练时的正确答案是认输。模型通过一次 `submit_move` 工具调用提交 `{"take": 2}` 或 `{"resign": true}`。

## 2. 单卡训练

```bash
areno train \
  --ckpt Qwen/Qwen3-4B --model-hub modelscope \
  --dataset-path bash-game-train.jsonl \
  --dataset-loader-fn examples/agentic/bash_game/dataset_loader.py \
  --agent-fn examples/agentic/bash_game/run_agent.py \
  --reward-fn-path examples/agentic/bash_game/reward.py \
  --algo gspo --q4 --lora-rank 16 --lr 1e-4 \
  --batch-size 8 --n-samples 8 --mini-bs 1 \
  --disable-thinking --max-new-tokens 128 \
  --epochs 25 --max-steps 400 --metrics-log-dir bash-game-metrics
```

每步处理 8 个局面，每个局面采样 8 个回答，共生成 64 条轨迹。`--mini-bs 1` 让训练一次处理一条轨迹。`--q4` 用 MLX 在线量化基础模型，训练只更新秩为 16 的 LoRA 参数，初始学习率为 `1e-4`。128 个局面每轮跑 16 步，25 轮正好跑 400 步。这个命令只记录指标，关闭 checkpoint 保存。

| 模型的回答 | 奖励 |
| --- | ---: |
| 必胜局面取最优数量，或必败局面认输 | 1.0 |
| 必胜局面取了合法但非最优的数量 | 部分分，越接近最优取法越高 |
| 工具调用无效、取法不合法、必胜局面认输或必败局面仍取石子 | 0.0 |

## 3. 查看奖励曲线

打开 TensorBoard，查看 `rollout/rewards_mean`，它记录每步采样回答的平均奖励。

```bash
tensorboard --logdir bash-game-metrics
```

![Bash Game 训练奖励曲线，step 39 的原始值为 0.9135，平滑值为 0.8697](assets/bash-game-reward.png)

上图是一轮 Bash Game 训练的记录。横轴从 0 开始，step 39 的原始平均奖励为 `0.9135`，平滑值为 `0.8697`。

## 4. 在浏览器里试玩

```bash
python examples/agentic/bash_game/web_ui.py --agent-mode best
```

打开 <http://127.0.0.1:8001>，就可以和按规则走棋的对手试玩。连接已启动的模型服务和测试集评估的命令见 [Bash Game 示例说明](../examples/agentic/bash_game/README.md#evaluate--serve--play)。
