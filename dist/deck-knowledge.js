// Player knowledge is separate from authoritative deck order. Learn only from
// explicit card effects that expose/order the top; never discover facts by
// comparing this memory with the hidden deck.
export class DeckKnowledge{
 constructor(){this.seats=[{cards:[],lastChange:null},{cards:[],lastChange:null}];}
 remember(seat,cards,source,turn){this.seats[seat]={cards:cards.map(({id,key})=>({id,key})),lastChange:{type:'revealed_or_ordered',source,turn}};}
 consume(seat,count,turn){const entry=this.seats[seat];if(!entry.cards.length)return;entry.cards.splice(0,count);entry.lastChange={type:'top_consumed',count,turn};}
 remove(seat,id){const entry=this.seats[seat],index=entry.cards.findIndex(c=>c.id===id);if(index>=0)entry.cards.splice(index,1);}
 shuffle(seat,turn){const entry=this.seats[seat];if(!entry.cards.length)return;entry.lastChange={type:'shuffled',knownCardsInvalidated:entry.cards.length,turn};entry.cards=[];}
 facts(seat){const entry=this.seats[seat];return {cards:entry.cards.map((c,i)=>({position:i+1,key:c.key})),...(entry.lastChange?{lastChange:{...entry.lastChange}}:{})};}
}
