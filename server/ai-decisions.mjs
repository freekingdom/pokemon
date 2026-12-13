import {def,top} from '../dist/engine.js';
import {directActionEffect} from './ai-facts.mjs';
import {deckEffectFacts} from './ai-deck-effects.mjs';

// This is a selection protocol, not a second rules engine or tactical ranking.
export function decisionTask(kind){
 return {kind,legality:kind==='effect_choice'?'engine_validated_options':'engine_validated_actions',objective:'choose_best',...(kind==='action'?{execution:'select_action_then_choose_targets_and_resources'}:{})};
}

function cardFacts(g,action,seat){
 const p=g.p(seat),card=action.type==='play'?p.hand.find(c=>c.id===action.id):null;
 if(card){const c=def(card);return {cardKey:card.key,cardKind:c.kind,...(c.text?{effect:c.text}:{}),...(g.s.phase==='play'?{followUp:'targets_and_resources_if_needed'}:{})};}
 if(action.type==='ability'){const m=g.mon(action.id,seat),c=top(m);return {cardKey:m.stack.at(-1).key,effect:c.ability.text,followUp:'targets_and_resources_if_needed'};}
 if(action.type==='retreat')return {effect:'撤退并交换战斗宝可梦。',followUp:'先选择新的战斗宝可梦，再按引擎给出的费用选取支付能量。'};
 if(action.type==='attack')return {followUp:'伤害预览是规则事实；需要选择目标或资源数量时，在后续步骤作答。'};
 return {};
}

export function candidateFacts(g,action,seat){const directEffect=directActionEffect(g,seat,action),deckEffect=deckEffectFacts(g,seat,action);return {...cardFacts(g,action,seat),...(directEffect?{directEffect}:{}),...(deckEffect?{deckEffect}:{})};}

// Even a valid ID cannot carry an extra engine command, target or state override.
export function validSelectionShape(value,kind,planLimit){
 if(!value||typeof value!=='object'||Array.isArray(value))return false;
 const allowed=kind==='effect_choice'?['operation','ids','plan']:['actionId','plan'];
 return Object.keys(value).every(key=>allowed.includes(key))&&(!Object.hasOwn(value,'plan')||typeof value.plan==='string'&&value.plan.length<=planLimit);
}
