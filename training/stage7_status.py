"""Read Stage7 progress on a running server without loading Torch or checkpoint files."""
from collections import Counter
import json
from pathlib import Path
import sys


def status(folder):
    manifest = folder/'manifest.json'
    if not manifest.exists():
        raise SystemExit(f'未找到 {manifest}。检查 RUN_DIR 或训练启动日志。')
    cfg = json.loads(manifest.read_text())['config']
    keys = set(cfg['stage7']['new_keys'])
    metrics = folder/'metrics.jsonl'
    cards = {k: Counter() for k in ('inDeck', 'seenInHand', 'used')}
    groups, stats, targets, opponents = Counter(), Counter(), Counter(), Counter()
    guard = Counter()
    latest = None
    if metrics.exists():
        with metrics.open(encoding='utf8') as src:
            for line in src:
                if not line.endswith('\n'):
                    break
                latest = json.loads(line)
                data = latest['stage7']
                groups.update(data['groups'])
                stats.update(data['totals'])
                opponents.update(data['opponents'])
                guard.update(latest.get('cancelGuard', {}))
                targets.update(data['joltikTargets'])
                for k in cards:
                    cards[k].update(data['newCardGames'][k])
    if not latest:
        print('尚未记录第一个 PPO 更新。')
        return
    p = latest['progress']
    print(f"更新 {p['updates']} | 步数 {p['steps']:,} / {cfg['total_steps']:,} | 对局 {p['episodes']:,} | 最近学习率 {latest['learningRate']:.3g}")
    if 'cancelGuard' in latest:
        print(f"重复取消保护触发 {guard['games']} 局、{guard['decisions']} 次，其中涉及撤退 {guard['retreat']} 次，仍因我方循环截断 {guard['policyLoops']} 局")
    print('累计采样', dict(groups))
    print('累计对手', dict(opponents))
    for k, label in zip(cards, ['入组', '上手', '使用']):
        print(f"新卡{label} {len(cards[k])} / {len(keys)} 种")
    print('尚未使用', ' '.join(sorted(keys-set(cards['used']))) or '无')
    print('电电充能目标', dict(targets))
    for i in (1, 2):
        print(f"充能后第 {i} 个己方回合有攻击 {stats[f'afterCharge{i}Attacks']} / {stats[f'afterCharge{i}Turns']}")
    print(f"进化 {stats['evolutions']} 次，连续攻击 {stats['consecutivePairs']} 对，超过击倒所需的弃能 {stats['extraEnergyAboveKO']} 张")
    for label in ('u1300', 'init', 'teacher'):
        files = sorted((folder/'evaluations').glob(f'*-vs-{label}.json'))
        if files:
            result = json.loads(files[-1].read_text())
            ratios = [f"{k} {v['wins']}/{v['games']}" for k,v in result['byPool'].items()]
            extra = ''
            if 'cancelGuard' in result:
                g = result['cancelGuard']
                extra = f" | 保护 {g['decisions']} 次，循环 {g['policyLoops']} 局"
            print(f"最近对 {label} | 更新 {result['updates']} | {'  '.join(ratios)}{extra}")


if __name__ == '__main__':
    status(Path(sys.argv[1]))
