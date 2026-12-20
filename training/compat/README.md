# stage6 推理兼容卡池

`stage6-catalog.json` 保留扩展前的完整规则特征与稳定排序，183 张卡加 `<none>` 共 184 项。`ppo_inference.py` 仅在 checkpoint 的 keys 与此快照完全一致时选用它，随后仍执行原有 checkpoint 元数据和网络结构严格检查。训练入口继续使用当前完整卡池。

网页和服务端使用 `dist/ppo-card-pool.js` 检查双方完整卡表。包含扩展卡的对局须使用双人、单人练习、千问或规则策略。不可用新卡替换为未知占位符绕过检查。

新增卡数据与卡图依据 https://github.com/Bingtuu/ptcg-cn-db 所指向的公开 tcg.mik.moe 卡表。简中原始记录保存在 `dist/card-source.json`。商城沿用简中正式卡名，例如遗赠能量、贵重推车、谜拟丘。

验证命令

```sh
npm test
.runtime/ppo-venv/bin/python -B -m unittest discover -s tests -p test_stage6_card_pool.py
.runtime/ppo-venv/bin/python -B -m unittest discover -s tests -p test_training_ppo_inference.py
```
