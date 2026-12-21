import {def,inPlay} from '../dist/engine.js';

const shuffleCards=new Set(['arven','cilan','palPad','colressTenacity','hilda','ultra','secretbox','technoRadar','vessel','energypro','cipher','pokegear','crispin','pad','nest','poffin','energysearch','bug','rod','lillie','electricGenerator','brock','sacredAsh']);
const shuffleAbilities=new Set(['fanCall','transformStart','quick','groove','attract','metalSignal','tandem','teleportBack','runDraw']);
const shuffleAttacks=new Set(['tm','turbo','joltCharge','family','friend','messenger','burningCharge']);
export function deckEffectFacts(g,seat,action){
 const p=g.p(seat),known=g.deckKnowledge.facts(seat).cards.length;let shuffle=false,conditional=false,draw=0,extra={};
 if(action.type==='play'){
  const card=p.hand.find(c=>c.id===action.id);if(!card)return null;const c=def(card),key=card.key;
  shuffle=shuffleCards.has(key)||['judge','stamp'].includes(key);
  if(['judge','stamp'].includes(key))extra.bothDecksShuffled=true;
  if(key==='cipher')extra={...extra,setsNewKnownTopAfterShuffle:true,placesOnTop:Math.min(2,p.deck.length),cardsAddedToHand:0};
  if(key==='pokegear'||key==='bug')extra={...extra,looksAtTop:Math.min(7,p.deck.length),remainingCardsReturn:'shuffle_into_deck'};
  if(key==='iono'){draw=Math.min(p.prizes.length,p.deck.length+p.hand.length-1);extra={handReturn:'shuffled_hand_to_bottom',wholeDeckShuffled:false,existingTopOrderPreservedBeforeDraw:true};}
  if(key==='electricGenerator')extra={looksAtTop:Math.min(5,p.deck.length),remainingCardsReturn:'shuffle_into_deck'};
  if(key==='enrichingEnergy')draw=Math.min(4,p.deck.length);
  if(key==='research')draw=Math.min(7,p.deck.length);
  if(key==='lillie')draw=Math.min(p.prizes.length===6?8:6,p.deck.length+p.hand.length-1);
  if(key==='sada')draw=Math.min(3,p.deck.length);
  if(key==='candy'&&p.hand.some(c=>['infernal','punk','jewelSearch'].includes(def(c).ability?.effect)&&inPlay(p).some(m=>g.canCandy(m,c)))){shuffle=true;conditional=true;extra.trigger='if_chosen_evolution_ability_searches_deck';}
  if(c.kind==='pokemon'&&c.stage>0&&['infernal','punk','jewelSearch'].includes(c.ability?.effect)){shuffle=true;conditional=true;extra.trigger='on_evolution_ability_if_effective';}
 }else if(action.type==='stadium')shuffle=['artazon','spikemuth','grandTree','townStore'].includes(g.s.stadium?.card.key);
 else if(action.type==='ability'){
  const m=g.mon(action.id,seat),effect=g.abilityEffect(m);shuffle=shuffleAbilities.has(effect);
  if(effect==='recon')extra={looksAtTop:Math.min(2,p.deck.length),topPositionsConsumed:Math.min(2,p.deck.length),cardsAddedToHand:1,remainingCardsReturn:'bottom_without_shuffle'};
  if(effect==='coinBonus')draw=Math.min(p.deck.length,p.active===m?2:1);
  if(effect==='restart')draw=Math.min(p.deck.length,Math.max(0,3-p.hand.length));
  if(effect==='tealDance')draw=Math.min(1,p.deck.length);
  if(effect==='runDraw')extra={drawBeforeShuffle:true,knownTopCardsConsumed:Math.min(3,known)};
  if(effect==='flip'||effect==='runDraw')draw=Math.min(3,p.deck.length);
  if(effect==='squawk')draw=Math.min(6,p.deck.length);
  if(effect==='trade')draw=Math.min(2,p.deck.length);
 }else if(action.type==='attack'){
  const effect=g.attackFor(action.index,action.copyIndex??null,action.nightId??null)?.effect;shuffle=shuffleAttacks.has(effect);
  if(effect==='torrentialPump'){shuffle=true;conditional=true;extra.trigger='if_return_energy_option_selected';}
  if(['draw1','payday'].includes(effect))draw=Math.min(1,p.deck.length);
  if(effect==='draw2')draw=Math.min(2,p.deck.length);
  if(effect==='discardDraw6')draw=Math.min(6,p.deck.length);
  if(effect==='returnSix'){draw=Math.min(p.deck.length,Math.max(0,6-p.hand.length));conditional=true;}
  if(effect==='millOne'||effect==='hammerMill')extra.opponentTopCardsDiscarded=1;
  if(effect==='charmVoice')extra.opponentDeckShuffledIfHandNonempty=true;
 }
 if(!shuffle&&!draw&&!Object.keys(extra).length)return null;
 return {wholeDeckShuffled:shuffle,...(conditional?{conditional:true}:{}),...(shuffle?{knownTopInvalidated:known,orderEffect:'先前已知牌顶的位置会失效；不是把这些牌加入手牌。'}:{}),...(draw?{cardsDrawn:draw,knownTopCardsConsumed:shuffle?0:Math.min(draw,known)}:{}),...extra};
}
