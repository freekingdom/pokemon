"""Streaming diagnostics; traces are not PPO/expert training samples."""
import json
from pathlib import Path


class TraceWriter:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.path.open('x',encoding='utf8')

    def __call__(self,event):
        self.stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
        self.stream.flush()

    def close(self):
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()


def public_snapshot(packet,learner):
    state=packet['observation']['state'];players=[]
    from .history import mon_state
    for seat,p in enumerate(state['players']):
        hidden_setup=seat!=learner and state['phase']=='setup'
        players.append({'side':'learner' if seat==learner else 'opponent',
                        'active':None if hidden_setup else mon_state(p['active'],state['turn']),
                        'bench':[] if hidden_setup else [mon_state(m,state['turn']) for m in p['bench']],
                        'handCount':None if hidden_setup else len(p['hand']),
                        'deckCount':len(p['deck']),'prizeCount':len(p['prizes'])})
    return {'phase':state['phase'],'turn':state['turn'],'players':players}
