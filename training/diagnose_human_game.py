"""Read-only key-moment diagnostic benchmark on exported human-vs-AI battle JSONL.

Never constructs an optimizer, never modifies any checkpoint, and reuses exact
PPOInferenceService encoding and sequential ChoiceController selection.
"""
import argparse
import json
from pathlib import Path
import subprocess
from .ppo_inference import PPOInferenceService


def load_reconstructed(jsonl_path, seat=1):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / 'tools' / 'reconstruct-battle-packets.mjs'
    proc = subprocess.run(
        ['node', str(script), str(Path(jsonl_path).expanduser().resolve()), str(seat)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    catalog = None
    events = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get('type') == 'catalog':
            catalog = item['catalog']
        elif item.get('type') in ('decision', 'notify'):
            events.append(item)
    if catalog is None:
        raise RuntimeError('Failed to reconstruct training catalog from battle JSONL')
    return catalog, events


def _describe_selection(item, selection):
    if not selection:
        return 'none'
    if 'actionId' in selection:
        return item.get('candidateLabels', {}).get(selection['actionId'], selection['actionId'])
    op = selection.get('operation', 'select')
    if op != 'select':
        return op
    labels = item.get('optionLabels', {})
    ids = selection.get('ids') or []
    return ', '.join(labels.get(i, i) for i in ids) or 'empty'


def _format_top(item, top_candidates):
    out = []
    for entry in (top_candidates or [])[:3]:
        sel = entry.get('selection') or {}
        kind = sel.get('kind')
        if kind == 'action':
            name = sel.get('type')
            if sel.get('cardKey'):
                name = f"{name}:{sel['cardKey']}"
        elif kind == 'option':
            if sel.get('field'):
                f = sel['field']
                name = f"mon:{f.get('cardKey')}({f.get('zone')},dmg={(f.get('state') or {}).get('damage',0)})"
            elif sel.get('cardKey'):
                name = f"card:{sel['cardKey']}"
            elif sel.get('mode'):
                name = f"label:{sel['mode']}"
            elif sel.get('value') is not None:
                name = f"value:{sel['value']}"
            else:
                name = str(sel)
        elif kind == 'amount':
            name = f"amount:{sel.get('count')}"
        else:
            name = kind or '?'
        out.append({'label': name, 'prob': round(float(entry.get('probability', 0.0)), 4)})
    return out


def _detect_key_moment(item):
    """Tag recurring high-signal tactical situations automatically on any battle JSONL."""
    d = item['packet']['decision']
    s = item['packet']['observation']['state']
    seat = item['seat']
    own = s['players'][seat]
    opp = s['players'][1 - seat]
    if d['kind'] == 'choice':
        title = d['choice'].get('title', '')
        opts = d['choice'].get('options', [])
        keys = {(o.get('card') or {}).get('key') for o in opts}
        if '多重抽' in title or '额外抽' in title:
            return ('mulligan_extra_draw', '重抽额外抽牌（应尽量多抽）')
        if '派帕' in title and '物品' in title and 'energypro' in keys:
            return ('arven_energypro', '派帕找物品（牌库有能量传输PRO）')
        if '暗码迷' in title and d['choice'].get('max') == 2:
            return ('cipher_top2', '暗码迷置顶2张关键牌')
        if '附着给哪只宝可梦' in title:
            mons = [o.get('mon') for o in opts if o.get('mon')]
            has_damaged_support = any(m['stack'][-1]['key'] == 'genesect' and m.get('damage', 0) >= 100 for m in mons)
            has_healthy_attacker = any(m['stack'][-1]['key'] == 'gholdengo' and not m.get('energies') for m in mons)
            if has_damaged_support and has_healthy_attacker:
                return ('attach_attacker_vs_damaged', '钢能贴给主攻赛富豪 vs 残血盖诺赛克特')
        if '巢穴球' in title and 'gimmighoul' in keys and 'genesect' in keys:
            has_genesect = any(m and m['stack'][-1]['key'] == 'genesect' for m in [own['active'], *own['bench']])
            if has_genesect:
                return ('nest_bench_target', '巢穴球铺场（已有盖诺赛克特时选索财灵 vs 第二只盖诺赛克特）')
        if '友好宝芬' in title and d['choice'].get('max', 0) >= 2 and len(opts) >= 2:
            return ('poffin_fill_two', '友好宝芬铺场数量（2只 vs 1只）')
        if '淘金潮' in title and opts:
            return ('make_rain_spend', '淘金潮弃能数量')
    else:
        hand_keys = {c.get('key') for c in own.get('hand', [])}
        active = own.get('active')
        bench_keys = {m['stack'][-1]['key'] for m in own.get('bench', []) if m}
        opp_prizes = len(opp.get('prizes', []))
        if (
            active
            and active['stack'][-1]['key'] == 'genesect'
            and active.get('damage', 0) >= 80
            and not active.get('tool')
            and 'balloon' in hand_keys
            and 'superretrieval' in hand_keys
            and 'gholdengo' in bench_keys
            and opp_prizes <= 2
        ):
            return ('keep_balloon_endgame', '生死回合保气球撤退 vs 弃气球锁死')
    return None


def diagnose_checkpoint(checkpoint_path, catalog, events, *, deterministic=True, return_history=False):
    service = PPOInferenceService(checkpoint_path, deterministic=deterministic, threads=1)
    meta = service.init(catalog)
    room_id = 'diag-room'
    service.open_room(room_id)

    rows = []
    key_moments = []
    agreements = 0
    total_scored = 0
    values_all = []
    values_behind = []
    values_even_or_ahead = []
    entropies = []

    for item in events:
        if item.get('type') == 'notify':
            service.notify(room_id, {'info': {'lastActionResult': item['lastActionResult']}})
            continue
        packet = item['packet']
        res = service.decide(room_id, packet, deterministic=deterministic)
        # Keep session synchronized with the actual recorded game trajectory so
        # every later moment is evaluated under the exact real-game history!
        rec_sel = item.get('recordedSelection')
        if rec_sel is not None:
            if res.get('selection') == rec_sel:
                service.commit(room_id, res.get('proposalId'))
            else:
                service.record_external(room_id, packet, rec_sel, proposal_id=res.get('proposalId'))
        else:
            service.rollback(room_id, res.get('proposalId'))

        pred_sel = res.get('selection')
        pred_desc = _describe_selection(item, pred_sel)
        matched = bool(rec_sel is not None and pred_sel == rec_sel)
        if rec_sel is not None:
            total_scored += 1
            if matched:
                agreements += 1

        seat = item['seat']
        own_prizes = item['prizes'][seat]
        opp_prizes = item['prizes'][1 - seat]
        val = res.get('value')
        ent = res.get('entropy')
        if val is not None:
            values_all.append(val)
            if opp_prizes < own_prizes:
                values_behind.append(val)
            else:
                values_even_or_ahead.append(val)
        if ent is not None:
            entropies.append(ent)

        row = {
            'seq': item['seq'],
            'turn': item['turn'],
            'phase': item['phase'],
            'seat': seat,
            'prizesOppVsOwn': [opp_prizes, own_prizes],
            'title': item['title'],
            'recorded': item['recordedSummary'],
            'predicted': pred_desc,
            'matchesRecorded': matched,
            'automatic': bool(res.get('automatic')),
            'loopStop': bool(res.get('loopStop')),
            'chosenProbability': round(float(res['chosenProbability']), 4) if res.get('chosenProbability') is not None else None,
            'value': round(float(val), 4) if val is not None else None,
            'entropy': round(float(ent), 4) if ent is not None else None,
            'modelSteps': res.get('modelSteps', 0),
            'topCandidates': _format_top(item, res.get('topCandidates')),
        }
        rows.append(row)

        tag = _detect_key_moment(item)
        if tag is not None:
            key_moments.append({'tag': tag[0], 'label': tag[1], **row})

    final_history = service.inspect_room(room_id) if return_history else None
    service.close_room(room_id)
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    report = {
        'checkpoint': str(Path(checkpoint_path).expanduser().resolve()),
        'checkpointName': meta['checkpointName'],
        'checkpointSteps': meta['steps'],
        'deterministic': deterministic,
        'note': 'Offline diagnostic replay reconstructed from exported battles-training JSONL (completed verified events only).',
        'summary': {
            'decisions': len(rows),
            'agreementWithRecorded': round(agreements / total_scored, 4) if total_scored else None,
            'meanValueAll': mean(values_all),
            'meanValueEvenOrAhead': mean(values_even_or_ahead),
            'meanValueWhenBehind': mean(values_behind),
            'meanEntropy': mean(entropies),
            'loopStops': sum(1 for r in rows if r['loopStop']),
        },
        'keyMoments': key_moments,
        'decisions': rows,
    }
    if return_history:
        report['finalHistory'] = final_history
    return report


def _print_report(report):
    s = report['summary']
    print(f"=== {report['checkpointName']} (steps={report['checkpointSteps']}, det={report['deterministic']}) ===")
    print(
        f"Decisions: {s['decisions']} | Match recorded: {(s['agreementWithRecorded'] or 0)*100:.1f}% | "
        f"Mean V(all): {s['meanValueAll']:+.3f} | V(even/ahead): {s['meanValueEvenOrAhead']} | "
        f"V(behind): {s['meanValueWhenBehind']} | Mean H: {s['meanEntropy']} | Loops: {s['loopStops']}"
    )
    print("\nKey Moments:")
    for km in report['keyMoments']:
        top_str = ', '.join(f"{t['label']}={t['prob']*100:.1f}%" for t in km['topCandidates'])
        val_str = f"{km['value']:+.3f}" if km['value'] is not None else 'auto'
        prob_str = f"{km['chosenProbability']*100:.1f}%" if km['chosenProbability'] is not None else 'auto'
        print(
            f"  [seq={km['seq']:3d} T{km['turn']:2d} prizes={km['prizesOppVsOwn'][0]}v{km['prizesOppVsOwn'][1]}] "
            f"{km['label']}\n"
            f"      pred={km['predicted']} (p={prob_str}, V={val_str}) | recorded={km['recorded']}\n"
            f"      top3=[{top_str}]"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description='Read-only key-moment PPO diagnostic on exported human-vs-AI battle JSONL')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Primary PPO checkpoint (.pt)')
    parser.add_argument('--compare', type=Path, help='Optional second PPO checkpoint (.pt) for side-by-side comparison')
    parser.add_argument('--jsonl', type=Path, required=True, help='Exported battles-training-*.jsonl file')
    parser.add_argument('--seat', type=int, default=1, choices=[0, 1], help='Seat to diagnose (default 1 = AI)')
    parser.add_argument('--stochastic', action='store_true', help='Sample instead of deterministic argmax')
    parser.add_argument('--json-output', type=Path, help='Optional path to save full JSON diagnostic report')
    args = parser.parse_args(argv)

    catalog, decisions = load_reconstructed(args.jsonl, seat=args.seat)
    primary = diagnose_checkpoint(args.checkpoint, catalog, decisions, deterministic=not args.stochastic)
    _print_report(primary)

    payload = {'primary': primary}
    if args.compare:
        print()
        secondary = diagnose_checkpoint(args.compare, catalog, decisions, deterministic=not args.stochastic)
        _print_report(secondary)
        payload['compare'] = secondary

    if args.json_output:
        out = args.json_output.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
