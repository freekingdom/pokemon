import test from 'node:test';
import assert from 'node:assert/strict';
import {CARDS,DECKS} from '../dist/data.js';
import {DECK_GUIDES,getDeckGuide,renderDeckGuide,GUIDE_RULE_SOURCES} from '../dist/deck-guides.js';

const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
test('all eleven shipped presets have their own complete strategy guide',()=>{
 assert.deepEqual(Object.keys(DECK_GUIDES).sort(),DECKS.map(d=>d.id).sort());
 for(const deck of DECKS){const {guide,modified}=getDeckGuide(deck);assert.equal(modified,false);assert.ok(guide.summary&&guide.prizePlan&&guide.style&&guide.level,deck.name);
  for(const field of ['opening','core','combos','advanced','matchups','tips','pitfalls'])assert.ok(guide[field].length>=2,deck.name+' '+field);
  for(const combo of guide.combos)assert.ok(combo.title&&combo.steps.length>=2,deck.name);
 }
});
test('all core cards and combo pieces actually exist in the preset they teach',()=>{
 for(const deck of DECKS){const guide=DECK_GUIDES[deck.id],keys=[...guide.core.map(([key])=>key),...guide.combos.flatMap(c=>c.cards)];
  for(const key of keys){assert.ok(CARDS[key],deck.name+' '+key);assert.ok(deck.list[key]>0,deck.name+' does not contain '+CARDS[key].name);}
 }
});
test('editing a preset retains its original guide and visibly marks changed card lists',()=>{
 const deck=structuredClone(DECKS[0]);deck.name='管理员改名';assert.equal(getDeckGuide(deck).modified,false);deck.list.fire--;
 assert.equal(getDeckGuide(deck).modified,true);assert.match(renderDeckGuide(deck,esc),/卡表已调整/);
 delete deck.list.charizard;const html=renderDeckGuide(deck,esc);assert.match(html,/当前卡表未包含此版本/);assert.match(html,/攻略按初始卡表编写/);
 const original=renderDeckGuide(DECKS[0],esc);assert.ok(!original.includes('卡表已调整'));assert.equal(DECKS[0].list.fire,6);
});
test('every guide renders working chapter anchors and valid card-detail buttons',()=>{
 for(const deck of DECKS){const html=renderDeckGuide(deck,esc),ids=[...html.matchAll(/id="(guide-[a-z]+)"/g)].map(m=>m[1]),links=[...html.matchAll(/href="#(guide-[a-z]+)"/g)].map(m=>m[1]);assert.equal(ids.length,7);assert.equal(new Set(ids).size,7);assert.deepEqual(ids,links);
  for(const [,key]of html.matchAll(/data-key="([a-zA-Z0-9]+)"/g))assert.ok(CARDS[key]);assert.ok(!/undefined|\[object Object\]/.test(html),deck.name);
 }
});
test('custom preset IDs have a safe generic reading path without another decks strategy',()=>{
 for(const id of ['custom','toString','constructor','__proto__']){const deck={...DECKS[0],id};assert.equal(getDeckGuide(deck),null);const html=renderDeckGuide(deck,esc);assert.match(html,/自定义预组卡/);assert.ok(!html.includes('燃烧黑暗'));assert.ok(!html.includes('data-key='));}
});
test('guide rule links point only to official Pokemon rule sources',()=>{
 for(const source of GUIDE_RULE_SOURCES){const url=new URL(source.url);assert.equal(url.protocol,'https:');assert.equal(url.hostname,'www.pokemon-card.com');assert.ok(source.title);}
});
