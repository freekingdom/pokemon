import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import {CARDS} from '../dist/data.js';
const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
test('every collected card has a smaller local WebP and content-versioned original PNG',()=>{
 const manifest=JSON.parse(fs.readFileSync(new URL('../dist/card-images.json',import.meta.url))),keys=Object.keys(CARDS);assert.equal(keys.length,239);assert.deepEqual(Object.keys(manifest.cards).sort(),keys.sort());let before=0,after=0;
 for(const key of keys){const c=CARDS[key];
  const source=fs.readFileSync(new URL('../dist/'+c.image.slice(2),import.meta.url)),webp=fs.readFileSync(new URL('../dist/'+c.imageWebp.slice(2),import.meta.url)),asset=manifest.cards[key];
  assert.equal(webp.subarray(0,4).toString(),'RIFF',key);assert.equal(webp.subarray(8,12).toString(),'WEBP',key);
  assert.equal(asset.sourceHash,digest(source),key);assert.equal(asset.webpHash,digest(webp),key);assert.ok(c.imageWebp.endsWith('.'+digest(webp).slice(0,12)+'.webp'),key);assert.equal(c.imageOriginal,c.image+'?v='+digest(source).slice(0,12),key);
  assert.equal(c.imageWidth,source.readUInt32BE(16),key);assert.equal(c.imageHeight,source.readUInt32BE(20),key);before+=source.length;after+=webp.length;
 }
 assert.ok(after<before/2,'WebP preview payload should be less than half the original card pool');
});
