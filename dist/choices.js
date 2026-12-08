// Keep original option indices when grouping, so clicks still select the exact card.
export function choiceGroups(options,viewer){
 if(!options.some(o=>o.field))return null;
 const entries=options.map((option,index)=>({option,index})),groups=[];
 for(const owner of [viewer,1-viewer])for(const zone of ['active','bench']){
  const items=entries.filter(e=>e.option.field?.owner===owner&&e.option.field.zone===zone);
  if(items.length)groups.push({key:`${owner}-${zone}`,zone,title:`${owner===viewer?'我方':'对方'}${zone==='active'?'战斗场':'备战区'}`,items});
 }
 const other=entries.filter(e=>!e.option.field);if(other.length)groups.push({key:'other',zone:'other',title:'其他可选目标',items:other});
 return groups;
}
export function choicePosition(option){
 if(!option.field)return '';
 return option.field.zone==='active'?'战斗宝可梦':`备战位 ${option.field.slot}`;
}
