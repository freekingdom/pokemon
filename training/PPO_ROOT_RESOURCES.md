# 根动作资源特征消融

这次实验比较两个相同尺寸、相同初始化的策略网络。`control` 的 32 个新增候选特征为零，`features` 只在根候选中填入公开规则预览。后续目标及资源选择仍使用 V5 的数据和合法性掩码。两组使用默认的原版撤退流程，并共用默认训练配置、奖励、对手和开局种子。历史 V5 checkpoint 仍可以用原命令只读加载。

## 根动作预览

- 抽牌特性、换手或抽牌支援者显示预计抽牌总量、前后手牌张数和基本能量上下界。已公开的牌库顶可用于确定收益，未知卡牌只按可见信息计算边界。
- 大地容器、能量输送 PRO、能量回收、超级能量回收、夜间担架和酿光市等准备动作按各自的条件计算费用、可获得资源和剩余手牌。超级能量回收的上限基于打出前就在弃牌区的牌。
- 手动附能分别评估合法目标，汇总当回合可用招式、费用缺口、对方战斗位的伤害和直接扣血范围。气球等既有规则仍由引擎处理。对按弃能数量计算伤害的招式，另给出最低击倒资源和当前缺口。
- 预览依靠可见局面和公开规则，搜索范围没有公开结果时保留不确定性。上限可以包含模型选到合适目标或抽到合适资源的情形。计算只涉及这个动作之后当前回合可用的直接攻击，未模拟连续准备、反击或下一回合。

## 无训练验证

```sh
.runtime/ppo-venv/bin/python -B -m training.train_ppo --check --root-resource-ablation control
.runtime/ppo-venv/bin/python -B -m training.train_ppo --check --root-resource-ablation features
.runtime/ppo-venv/bin/python -B -m unittest discover -s tests -p 'test_training*.py'
node --test tests/training-root-resources.test.mjs
```

## 自行决定何时启动配对训练

以下命令以默认配置分别建立新目录。默认训练种子为 42，目标均为 300,000 步，保存仍按原有整局收尾规则。两个实验臂的检查点标记不同，恢复时指定原来的 `--root-resource-ablation` 值。

```sh
.runtime/ppo-venv/bin/python -m training.train_ppo --train --root-resource-ablation control \
  --total-steps 300000 --output ../pokemon-training/stage1-root-resources-control
.runtime/ppo-venv/bin/python -m training.train_ppo --train --root-resource-ablation features \
  --total-steps 300000 --output ../pokemon-training/stage1-root-resources-features
```

训练完成后，用相同的独立种子分别评估同一个实验臂的权重。命令保持两组对手配对，并保留 Argmax 和概率采样的独立结果。

```sh
for arm in control features; do
  for seed in 20261214 20261215; do
    run="../pokemon-training/stage1-root-resources-${arm}"
    .runtime/ppo-venv/bin/python -m training.evaluate_ppo --root-resource-ablation "${arm}" \
      --checkpoint "${run}/latest.pt" --seed "${seed}" --games-per-case 10 --both-modes \
      --output "${run}/eval-300k-seed-${seed}.json"
  done
done
```

## 指标口径

- `summary.rootResources.emptyAttackRateWithLegalOption` 统计至少有一个受支持的合法资源动作时，已结算的弃能招式里实际零直接伤害的比例。两套固定卡组里这一类招式是淘金潮。
- `emptyAttackRateWithOption` 使用更窄的分母。至少一个合法资源动作的同回合预览上限要能超过模型所选攻击的当前直接扣血上限。分母为零时，比例在 JSON 中显示为 `null`。
- `resourceOptionShareOfEmptyAttacks` 从所有已结算的零伤害弃能招式出发，报告开打前存在可能提高伤害的资源动作的比例。相关计数和无能量子集一并保留。
- `byOpponent.fallback.winRateAllAttempts` 用全部规则对手对局作分母，包含循环截断。只读检查用于验证数据流，正式胜率需等两臂训练完成后比较。
