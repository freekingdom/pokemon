"""Shared state encoder, learned candidate scores and a player-perspective critic."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def collate(samples, device='cpu'):
    if not samples:
        raise ValueError('Empty batch')
    maximum = max(1, max(len(s.mask) for s in samples))
    size, dim = len(samples), samples[0].candidates.shape[-1]
    cards = np.zeros((size, maximum, 3), dtype=np.int64)
    candidates = np.zeros((size, maximum, dim), dtype=np.float32)
    masks = np.zeros((size, maximum), dtype=bool)
    for i, sample in enumerate(samples):
        n = len(sample.mask)
        if n:
            cards[i,:n], candidates[i,:n], masks[i,:n] = sample.candidate_cards, sample.candidates, sample.mask
        else:
            masks[i,0] = True  # Value-only bootstrap: actor is not sampled.
    arrays = dict(board_cards=np.stack([s.board_cards for s in samples]), board_tools=np.stack([s.board_tools for s in samples]),
                  board_energy=np.stack([s.board_energy for s in samples]),board=np.stack([s.board for s in samples]),
                  bags=np.stack([s.bags for s in samples]), global_features=np.stack([s.global_features for s in samples]),
                  context=np.asarray([s.context for s in samples],dtype=np.int64), candidate_cards=cards,
                  candidates=candidates, mask=masks)
    return {k:torch.as_tensor(v,device=device) for k,v in arrays.items()}


class PolicyNetwork(nn.Module):
    def __init__(self, encoder, hidden=256, embedding=32):
        super().__init__()
        self.register_buffer('card_rules',torch.from_numpy(encoder.static.copy()))
        self.card_embedding=nn.Embedding(len(encoder.keys),embedding,padding_idx=0)
        self.card_rules_encoder=nn.Linear(encoder.static.shape[1],embedding,bias=False)
        self.context_embedding=nn.Embedding(257,16)
        state_dim=18*(3*embedding+encoder.board_dim)+8*embedding+encoder.global_dim+16
        self.state=nn.Sequential(nn.Linear(state_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh())
        self.actor=nn.Sequential(nn.Linear(hidden+3*embedding+encoder.candidate_dim,hidden),nn.Tanh(),nn.Linear(hidden,1))
        self.critic=nn.Linear(hidden,1)
        # All legal actions start with similar probabilities. No tactical bias,
        # hand-written priority, reward shaping or mandatory progress rule.
        nn.init.orthogonal_(self.actor[-1].weight,gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self,batch):
        table=self.card_embedding.weight+self.card_rules_encoder(self.card_rules)
        table=table*torch.arange(len(table),device=table.device).ne(0).unsqueeze(-1)
        board=torch.cat([table[batch['board_cards']],table[batch['board_tools']],torch.matmul(batch['board_energy'],table)],dim=-1)
        bags=torch.matmul(batch['bags'],table)
        state=self.state(torch.cat([torch.cat([board,batch['board']],dim=-1).flatten(1),bags.flatten(1),
                                    batch['global_features'],self.context_embedding(batch['context'])],dim=-1))
        n=batch['candidates'].shape[1]
        candidates=torch.cat([state.unsqueeze(1).expand(-1,n,-1),table[batch['candidate_cards']].flatten(2),batch['candidates']],dim=-1)
        logits=self.actor(candidates).squeeze(-1).masked_fill(~batch['mask'],-torch.inf)
        if not bool(batch['mask'].any(dim=-1).all()):
            raise ValueError('Every policy row must have a legal continuation')
        return Categorical(logits=logits),self.critic(state).squeeze(-1)

    @torch.no_grad()
    def act(self,samples,device='cpu',deterministic=False):
        distribution,value=self(collate(samples,device))
        # Sampling uses CPU RNG on both CPU/MPS, so one saved RNG tape suffices.
        action=distribution.probs.argmax(-1) if deterministic else torch.multinomial(distribution.probs.cpu(),1).squeeze(-1).to(device)
        return action.cpu().tolist(),distribution.log_prob(action).cpu().tolist(),value.cpu().tolist()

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
