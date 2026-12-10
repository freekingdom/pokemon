// Build runtime metadata from the locally retained upstream card records.
import fs from 'node:fs';
import path from 'node:path';
const root=path.resolve(import.meta.dirname,'..');
const source=JSON.parse(fs.readFileSync(path.join(root,'dist/card-source.json'),'utf8'));
const images=JSON.parse(fs.readFileSync(path.join(root,'dist/card-images.json'),'utf8')).cards;
const prints={};
for(const [key,record] of Object.entries(source.cards)){
 const d=record.data,p=d.pokemonAttr;
 const c={name:d.name,set:record.setCode,cardIndex:record.cardIndex,image:record.image,sourceUrl:`https://tcg.mik.moe/card/${record.setCode}/${record.cardIndex}`,rawText:d.description};
 const asset=images[key];if(!asset)throw Error(`Missing generated card image: ${key}`);
 Object.assign(c,{imageWebp:asset.imageWebp,imageOriginal:asset.imageOriginal,imageWidth:asset.width,imageHeight:asset.height});
 if(p){Object.assign(c,{hp:p.hp,type:p.energyType,stage:{Basic:0,'Stage 1':1,'Stage 2':2}[p.stage],from:p.evolvesFrom||null,retreat:p.retreatCost,weak:p.weakness?.energy||null,resist:p.resistance?.energy||null,attacks:p.attack.map(a=>({name:a.name,cost:a.cost==='0'?'':a.cost,damageText:a.damage,damageBase:a.damage.match(/\d+/)?Number(a.damage.match(/\d+/)[0]):null,text:a.text})),ability:p.ability?.[0]?{name:p.ability[0].name,text:p.ability[0].text}:null});}
 else if(d.description?.trim())c.text=d.description.trim();
 prints[key]=c;
}
fs.writeFileSync(path.join(root,'dist/card-prints.js'),'// Simplified Chinese prints. Source and full raw records: card-source.json\nexport const CARD_PRINTS = '+JSON.stringify(prints,null,2)+';\n');
console.log(`Generated ${Object.keys(prints).length} Simplified Chinese card records.`);
