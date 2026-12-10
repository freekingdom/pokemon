// Run when card PNGs change. Committed derivatives let production run without cwebp.
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
const exec=promisify(execFile),root=path.resolve(import.meta.dirname,'../dist');
const source=JSON.parse(await fs.readFile(path.join(root,'card-source.json'),'utf8'));
const manifestFile=path.join(root,'card-images.json'),settings='cwebp-q88-m6-sharp_yuv-v1';
let previous={};try{previous=JSON.parse(await fs.readFile(manifestFile,'utf8'));}catch(e){if(e.code!=='ENOENT')throw e;}
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
await fs.mkdir(path.join(root,'assets/cards/webp'),{recursive:true});
const entries=Object.entries(source.cards),cards={};let cursor=0,originalBytes=0,previewBytes=0,converted=0;
async function worker(){while(cursor<entries.length){const [key,record]=entries[cursor++],pngFile=path.resolve(root,record.image),png=await fs.readFile(pngFile),sourceHash=hash(png),old=previous.cards?.[key];
 let webp,webpHash,imageWebp;
 if(previous.settings===settings&&old?.sourceHash===sourceHash){try{webp=await fs.readFile(path.resolve(root,old.imageWebp));if(hash(webp)===old.webpHash){webpHash=old.webpHash;imageWebp=old.imageWebp;}}catch(e){if(e.code!=='ENOENT')throw e;}}
 if(!imageWebp){const temp=path.join(root,'assets/cards/webp',key+'.tmp.webp');
  try{await exec('cwebp',['-quiet','-q','88','-m','6','-sharp_yuv',pngFile,'-o',temp]);}
  catch(e){if(e.code==='ENOENT')throw Error('生成新卡图需要 cwebp：macOS 安装 brew install webp，Ubuntu/Debian 安装 apt install webp。已有卡图无需重新编码。');throw e;}
  try{webp=await fs.readFile(temp);webpHash=hash(webp);imageWebp=`./assets/cards/webp/${key}.${webpHash.slice(0,12)}.webp`;await fs.rename(temp,path.resolve(root,imageWebp));converted++;}finally{await fs.unlink(temp).catch(e=>{if(e.code!=='ENOENT')throw e;});}
 }
 cards[key]={sourceHash,webpHash,imageOriginal:record.image+'?v='+sourceHash.slice(0,12),imageWebp,width:png.readUInt32BE(16),height:png.readUInt32BE(20)};
 originalBytes+=png.length;previewBytes+=webp.length;
}}
await Promise.all(Array.from({length:4},worker));
const sorted=Object.fromEntries(entries.map(([key])=>[key,cards[key]]));
await fs.writeFile(manifestFile,JSON.stringify({version:1,settings,cards:sorted},null,2)+'\n');
console.log(`Card images: ${entries.length} WebP (${converted} converted), ${(originalBytes/1048576).toFixed(2)} → ${(previewBytes/1048576).toFixed(2)} MiB (${(100*(1-previewBytes/originalBytes)).toFixed(1)}% smaller).`);
