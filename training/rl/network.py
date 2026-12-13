"""Shared state encoder, learned candidate scores and a player-perspective critic."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .history import HISTORY_LENGTH,HISTORY_DIM
from .facts import PENDING_DIM,MODE_VOCABULARY


def collate(samples, device='cpu'):
    if not samples:
        raise ValueError('Empty batch')
    maximum = max(1, max(len(s.mask) for s in samples))
    size, dim = len(samples), samples[0].candidates.shape[-1]
    cards = np.zeros((size, maximum, 3), dtype=np.int64)
    candidates = np.zeros((size, maximum, dim), dtype=np.float32)
    masks = np.zeros((size, maximum), dtype=bool)
    modes = np.zeros((size, maximum), dtype=np.int64)
    for i, sample in enumerate(samples):
        n = len(sample.mask)
        if n:
            cards[i,:n], candidates[i,:n], masks[i,:n] = sample.candidate_cards, sample.candidates, sample.mask
            modes[i,:n]=sample.candidate_modes
        else:
            masks[i,0] = True  # Value-only bootstrap: actor is not sampled.
    arrays = dict(board_cards=np.stack([s.board_cards for s in samples]), board_tools=np.stack([s.board_tools for s in samples]),
                  board_energy=np.stack([s.board_energy for s in samples]),board=np.stack([s.board for s in samples]),
                  bags=np.stack([s.bags for s in samples]), global_features=np.stack([s.global_features for s in samples]),
                  context=np.asarray([s.context for s in samples],dtype=np.int64), candidate_cards=cards,
                  candidates=candidates, mask=masks,candidate_modes=modes,
                  pending_cards=np.stack([s.pending_cards for s in samples]),pending_features=np.stack([s.pending_features for s in samples]))
    arrays.update(recent_cards=np.stack([s.recent_cards for s in samples]),recent_features=np.stack([s.recent_features for s in samples]))
    return {k:torch.as_tensor(v,device=device) for k,v in arrays.items()}


class PolicyNetwork(nn.Module):
    def __init__(self, encoder, hidden=256, embedding=32):
        super().__init__()
        self.register_buffer('card_rules',torch.from_numpy(encoder.static.copy()))
        self.card_embedding=nn.Embedding(len(encoder.keys),embedding,padding_idx=0)
        self.card_rules_encoder=nn.Linear(encoder.static.shape[1],embedding,bias=False)
        self.context_embedding=nn.Embedding(257,16)
        self.mode_embedding=nn.Embedding(MODE_VOCABULARY,16,padding_idx=0)
        state_dim=18*(3*embedding+encoder.board_dim)+8*embedding+encoder.global_dim+16+HISTORY_LENGTH*(2*embedding+HISTORY_DIM)+3*embedding+PENDING_DIM
        self.state=nn.Sequential(nn.Linear(state_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh())
        self.actor=nn.Sequential(nn.Linear(hidden+3*embedding+encoder.candidate_dim+16,hidden),nn.Tanh(),nn.Linear(hidden,1))
        self.critic=nn.Linear(hidden,1)
        # All legal actions start with similar probabilities. No tactical bias,
        # hand-written tactical priority or mandatory progress rule.
        nn.init.orthogonal_(self.actor[-1].weight,gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self,batch):
        table=self.card_embedding.weight+self.card_rules_encoder(self.card_rules)
        table=table*torch.arange(len(table),device=table.device).ne(0).unsqueeze(-1)
        board=torch.cat([table[batch['board_cards']],table[batch['board_tools']],torch.matmul(batch['board_energy'],table)],dim=-1)
        bags=torch.matmul(batch['bags'],table)
        recent=torch.cat([table[batch['recent_cards']].flatten(2),batch['recent_features']],dim=-1).flatten(1)
        state=self.state(torch.cat([torch.cat([board,batch['board']],dim=-1).flatten(1),bags.flatten(1),
                                    batch['global_features'],self.context_embedding(batch['context']),recent,
                                    table[batch['pending_cards']].flatten(1),batch['pending_features']],dim=-1))
        n=batch['candidates'].shape[1]
        candidates=torch.cat([state.unsqueeze(1).expand(-1,n,-1),table[batch['candidate_cards']].flatten(2),batch['candidates'],
                              self.mode_embedding(batch['candidate_modes'])],dim=-1)
        logits=self.actor(candidates).squeeze(-1).masked_fill(~batch['mask'],-torch.inf)
        if not bool(batch['mask'].any(dim=-1).all()):
            raise ValueError('Every policy row must have a legal continuation')
        return Categorical(logits=logits),self.critic(state).squeeze(-1)

    @torch.no_grad()
    def act(self,samples,device='cpu',deterministic=False):
        return self.analyze(samples,device,deterministic,-1)[:3]

    @torch.no_grad()
    def analyze(self,samples,device='cpu',deterministic=False,top_k=5):
        distribution,value=self(collate(samples,device))
        # Sampling uses CPU RNG on both CPU/MPS, so one saved RNG tape suffices.
        action=distribution.probs.argmax(-1) if deterministic else torch.multinomial(distribution.probs.cpu(),1).squeeze(-1).to(device)
        actions=action.cpu().tolist();details=[]
        probabilities=distribution.probs.cpu() if top_k>=0 else None
        entropies=distribution.entropy().cpu() if top_k>=0 else None
        for i,sample in enumerate(samples if top_k>=0 else []):
            valid=np.flatnonzero(sample.mask).tolist()
            ordered=sorted(valid,key=lambda j:float(probabilities[i,j]),reverse=True)
            if top_k:
                ordered=ordered[:top_k]
            # A concede type is one-hot at index 8, before history features.
            concede=sum(float(probabilities[i,j]) for j in valid if sample.candidates[j,8]>.5)
            details.append({'chosenProbability':float(probabilities[i,actions[i]]),
                            'entropy':float(entropies[i]),'concedeProbability':concede,
                            'topCandidates':[{'index':j,'probability':float(probabilities[i,j])} for j in ordered]})
        return actions,distribution.log_prob(action).cpu().tolist(),value.cpu().tolist(),details

    @torch.no_grad()
    def values(self,samples,device='cpu'):
        return self(collate(samples,device))[1].cpu().tolist()


def choose_device(name):
    if name=='auto':
        return 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name=='mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS is not available in this PyTorch/macOS installation')
    if name not in ('cpu','mps'):
        raise ValueError('device must be cpu, mps or auto')
    return name
