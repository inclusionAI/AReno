# 用 AReno 训练模型下井字棋

用一张 NVIDIA GPU 和 `Qwen/Qwen3-0.6B` 跑通一次 Agentic RL 训练。给模型一个轮到 X 的棋盘，让它调用 `choose_square` 选一个空格。每条训练轨迹只包含一次落子决策，训练结束后可以在浏览器里和模型下完整的一局。

在 Linux CUDA 环境中按 [AReno 安装说明](../README.md#installation) 安装，后续命令都在仓库根目录运行。先用 `areno check` 检查环境。

## 1. 生成棋盘

```bash
python examples/agentic/tictactoe/dataset_generator.py --output tictactoe-boards.jsonl
```

脚本用固定种子生成 128 个不同的局面，每局都未结束且轮到 X。JSONL 每行保存一个棋盘，`.` 表示空格。例如下面的局面，X 选右上角的 3 就能直接获胜。

```text
X | X | 3
O | 5 | 6
O | 8 | 9
```

## 2. 跑 20 步训练

```bash
areno train \
  --ckpt Qwen/Qwen3-0.6B --model-hub modelscope \
  --dataset-path tictactoe-boards.jsonl \
  --dataset-loader-fn examples/agentic/tictactoe/dataset_loader.py \
  --agent-fn examples/agentic/tictactoe/run_agent.py \
  --reward-fn-path examples/agentic/tictactoe/reward.py \
  --algo gspo --world-size 1 --tp-size 1 \
  --batch-size 1 --n-samples 4 --mini-bs 1 \
  --disable-thinking --max-new-tokens 128 \
  --max-steps 20 --save-interval 20 --save-path tictactoe-checkpoints
```

每步从一个棋盘采样四个候选落子，GSPO 根据同一棋盘下的奖励差异更新模型。`--mini-bs 1` 让训练一次处理一条轨迹，学习率沿用默认值。AReno 在训练时启动本地 OpenAI 兼容接口，`run_agent.py` 通过它请求模型调用 `choose_square`，例如 `{"square": 3}`。

评分由 `reward.py` 和 `game.py` 完成，规则如下。

| 模型的选择 | 奖励 |
| --- | ---: |
| 工具调用缺失、参数无效或落子不合法 | -1.0 |
| 落子合法，但并非最优 | 0.0 |
| Minimax 最优落子，且这一步未直接获胜 | 0.8 |
| 这一步直接让 X 获胜 | 1.0 |

日志里的 `reward_mean` 是当步候选落子的平均奖励，`train_stats` 表示该步执行了训练。完成第 20 步后，checkpoint 保存到 `tictactoe-checkpoints/step_000020`。这次短跑用于验证流程，想衡量棋力可以在另一批局面上比较训练前后的平均奖励。

## 3. 在浏览器里对局

训练结束后，启动保存的模型。

```bash
areno serve --model-path ./tictactoe-checkpoints/step_000020 \
  --host 127.0.0.1 --attn-backend native
```

另开一个终端启动游戏页面，然后打开 <http://127.0.0.1:8767>。

```bash
python examples/agentic/tictactoe/web_ui.py --base-url http://127.0.0.1:8000/v1
```

如果只想先试玩，可直接运行 `python examples/agentic/tictactoe/web_ui.py --agent-mode best`，由 minimax 规则负责对手落子。
