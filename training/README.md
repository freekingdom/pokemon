# 批量训练环境

这个目录封装现有 `dist/engine.js`，供强化学习程序调用。无需启动网页、项目服务器、Ollama 或 SQLite；不会读取或修改用户、个人卡组和正式对局记录。第一阶段已接入祭典乐舞／赛富豪的局面编码、合法候选策略网络、PPO和随机／规则对手评测。训练必须手动使用 `--train` 启动，不随项目启动或导入模块自动运行，尚未附带训练完成的权重或竞技水平结论。安装与命令见 [第一阶段 PPO 使用说明](PPO_STAGE1.md)。

## 快速运行

需要项目支持的 Node.js 版本；Python 桥接另需 Python 3，无第三方 Python 依赖。

```sh
npm run train:batch -- --games 100 --parallel 8 --seed 42
npm run train:batch -- --games 20 --parallel 4 --agent fallback --opponent fallback --deck-a preset-gholdengo --deck-b preset-selfdestruct-dragapult
node tools/run-training-batch.mjs --list-decks
```

逐行输出每局胜负、步数、截断原因，末行输出总体统计和执行速度。`--parallel` 是单进程向量环境数量，不是 CPU 工作进程数；多核训练可启动多个 Node/Python 工作进程，并为其分配不同随机种子。`--max-steps` 默认1000，`--max-turns` 默认200，限制的是每局；循环或不推进的随机策略到限后截断，不会伪造胜负。

`fallback` 使用异常回退策略作为离线基线，`random` 随机选择。两个基线不主动认输，回退基线不反复收回准备卡；环境本身仍向学习策略提供全部合法候选，包括认输、准备阶段收回以及合法的取消和返回。基线成绩不能代表千问或训练完成模型的水平。

## JavaScript 接口

```js
import {TrainingEnv} from './training/env.mjs';
import {baselineAgent} from './training/agents.mjs';

const env = new TrainingEnv({maxSteps: 1000, maxTurns: 200});
const agents = [baselineAgent('fallback', 42), baselineAgent('random', 43)];
try {
  let packet = await env.reset({seed: 42,
    decks: ['preset-gholdengo', 'preset-selfdestruct-dragapult']});
  while (packet.decision) {
    const selection = agents[packet.player](packet);
    // 训练程序可在这里保存当前玩家的 observation、selection 和后续 transition。
    packet = await env.step(selection);
  }
  console.log(packet.rewards, packet.terminated, packet.truncated);
} finally {
  await env.close();
}
```

`reset` 接受 `seed`（无符号32位整数）、两个预组卡 ID 或符合现有规则的卡组对象，以及可选 `first`（0/1）。未传 `first` 时按种子奇偶决定先后攻，不包含掷币策略。相同种子、牌表、先后攻、规则版本和选择序列可复现相同局面与随机结果；并行环境各有独立随机数生成器，不修改全局随机数。

`observe()` 取得当前决策副本；`step()` 处理一个引擎动作或一次效果选择。每次返回：

| 字段 | 含义 |
| --- | --- |
| `episode`, `steps` | 本环境局号、已经接受的动作和效果选择次数 |
| `player` | 当前需要决策的一方，可能是被要求补位的对手 |
| `observation.state` | 当前决策玩家的可见局面、完整自有牌表及近期公开日志 |
| `observation.knownDeckTop` | 该玩家通过合法效果已知的牌顶，不是实际牌库顺序 |
| `decision` | 下一次合法动作或效果选择；结束后为 null |
| `rewards` | 双方即时奖励 `[A, B]`，正常步骤为0，真实终局胜者+1、败者-1，平局为0 |
| `terminated`, `truncated` | 真实结束，或环境上限／显式循环诊断停止 |
| `info` | 种子、先攻、胜负、截断原因及当前玩家自己的动作上下文 |

对手手牌、双方牌库与奖赏身份始终遮蔽；准备阶段对手摆放也遮蔽。全牌库检索时只显示规则允许选择的卡，候选按卡牌类型排序并重新编号，不透露原牌库顺序。确实由卡牌效果揭示的顺序保留。不要把数据库原始双边隐藏快照拼进策略输入。

动作阶段 `decision.kind === 'action'`：

```js
await env.step({decisionId: packet.decision.id, actionId: 'a0'});
```

从本次 `candidates` 中选一个编号；`action` 是引擎命令副本，`features` 给出来源卡、招式编号等结构化特征。执行时使用环境保存的命令，不能自行传参数覆盖。正常模型策略不经过回退评分。

效果阶段 `decision.kind === 'choice'`：

```js
await env.step({decisionId: packet.decision.id,
  operation: 'select', ids: ['o0', 'o2']});
```

按 `choice.min/max`、`options` 选择目标、资源或数量；数值选项另有 `value`。撤退支付需满足 `energyCost`，特殊能量的单位见选项 `energyUnits`，不能多弃不必要的能量。`allowedOperations` 包含时才可用 `cancel` / `back`，此时传空 `ids`。编号只对本次决策有效；每个已接受步骤都更新 `decisionId`，旧编号、重复选择、越界编号、错误费用或额外命令字段都会拒绝。

这是回合制多玩家、动态动作与目标集合接口，**不是可直接传给 Gymnasium/PPO 的固定动作空间**。`training/rl` 已实现第一阶段的编码、候选打分、选择掩码及多选子步骤适配，使用独立 PyTorch PPO 训练器；遇到 `player` 切换时调用对应策略，补位不能交给原攻击者。环境不提供战术奖励塑形，也不自动要求铺场、进化、附能或攻击。

`maxSteps` 统计动作和效果子步骤，`maxTurns` 对照规则引擎全局回合号。若在动作尚未完成时触发限制，环境取消回调并回滚整个未完成动作，标记 `info.interruptedAction`；该末步不是成功结算样本，训练时应保留截断标记，不当作胜利或失败示范。`close()` 与重新 `reset()` 同样释放等待中的选择。每个环境操作应串行等待，不要同时对同一环境调用 `step/reset/close`。

`info.lastActionResult` 提供最近结算的引擎动作编号、所属方、类型和 `completed/cancelled/failed/interrupted` 状态，不含卡牌身份。取消不能当作使用成功。`truncate('policy_loop')` 可显式停止持续循环的采样，同样回滚待完成动作，保持游戏奖励0和无胜负；不修改网页对战规则。PPO适配器维护最近12次自身选择和相同可见局面的重复次数，并单独处理循环失败反馈与普通时间截断bootstrap，详情见 [反馈与评测轨迹](PPO_STAGE1.md#4-策略与合法性)。环境本身不执行战术惩罚或替策略选下一步。

v3候选的 `features.ruleFacts` 和目标选项的 `ruleFacts` 提供进化、附着及攻击的纯规则事实。只在自己的手牌和公开场面上做假设比较，不执行抽牌、检索或随机事件；备战伤害以换入为条件。当前玩家自己的 `info.actionContext.selections` 是本事务近期已提交的可见选择，不等同于已结算效果；隐藏奖赏和对手私有选择不写入。PPO按已结算引擎动作分配回报时间，不因多选子步骤或完整取消而额外衰减，说明见 [问题检查](PPO_DIAGNOSTICS.md)。

## 向量与 Python 接口

`TrainingBatch({size, maxSteps, maxTurns})` 提供 `reset({seed,...})`、`step([{envId,selection},...])` 和 `close()`。重置时每个环境使用 `seed + envId`（32位回绕）。每个批次可只推进部分环境，每个环境最多一个命令；返回各环境自己的 transition 或 error，某个选择错误不会阻塞其他环境。结束的环境可单独通过 `batch.envs[id].reset()` 重开。

Python 使用持久 Node 子进程，避免每步启动引擎：

```python
from training.pokemon_env import PokemonEnv

with PokemonEnv(size=8, max_steps=1000, max_turns=200) as env:
    packets = env.batch_reset(seed=42,
        decks=['preset-gholdengo', 'preset-selfdestruct-dragapult'])
    p = packets[0]
    candidate = next(c for c in p['decision']['candidates']
                     if c['action']['type'] == 'play')
    p = env.step({'decisionId': p['decision']['id'],
                  'actionId': candidate['id']}, env_id=0)
```

Python 还提供 `reset/observe/batch_step/catalog/truncate`，按上述同一协议返回字典。桥接是同步接口，单个实例应由一个调用者使用；多进程各自创建实例。局面传输使用 JSONL，RPC错误不当作环境奖励。

其他语言可直接启动 `node tools/training-env.mjs`，通过 stdin/stdout 每行一条 JSON 通信。不要用带启动横幅的 `npm run` 输出作为 RPC流。命令为 `configure`、`catalog`、`reset`、`observe`、`step`、`truncate`、`batch_reset`、`batch_step`、`baseline`、`final_view`、`close`、`shutdown`；请求带 `requestId`，响应回传同一编号以及 `result` 或 `error.message`。配置参数用 `options`，单环境选择用 `envId/selection`，向量选择用 `commands`，`truncate` 只接受诊断原因 `reason: 'policy_loop'`。stdin关闭时自动释放所有环境。

`catalog.rulesFingerprint` 标记当前引擎、卡牌、训练协议和基线规则版本。每个观察的 `fieldFacts` 提供公开场上的实际HP、撤退费用、能量池及招式费用缺口，不包含战术评分。`baseline(kind, env_id)` 只根据该环境当前玩家的同一遮蔽观察返回可提交选择；`kind` 为 `random` 或 `fallback`，同局同方保持独立、可复现的随机流，重开后重置。`final_view(seat, env_id)` 仅在真实终局或截断后提供指定玩家自己的视角，供零和奖励归属和截断价值估计使用，不能在实时对局窥看另一方手牌。`info.engineActionId` 关联一个引擎动作及其效果选择，用于在截断回滚时排除整个未完成动作的训练子步骤。

v5 将按数量弃能的结果放在 `decision.choice.resource.plans`，按手牌净变化计算的预览放在 `resource.attackByDelta`。数量选择由 Python 策略适配器在本地完成，Node 仍接收原始合法卡牌 ID 集合。完成攻击的 `info.lastActionResult.attack` 记录直接扣血和击倒。后续选择可能仍携带上一次结果，统计时按 `lastActionResult.id` 去重。详见 [PPO 行为指标](PPO_STAGE1.md#训练时查看行为)。
