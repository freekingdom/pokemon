import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {resolveStoragePaths} from '../server/storage-paths.mjs';

async function fixture(t){const base=await mkdtemp(path.join(tmpdir(),'pokemon-paths-'));t.after(()=>rm(base,{recursive:true,force:true}));const root=path.join(base,'code');await mkdir(root);return {base,root};}
test('default paths use the sibling pokemon-data directory outside the code tree',async t=>{
 const {root,base}=await fixture(t),paths=resolveStoragePaths({root,env:{}});assert.deepEqual(paths,{usersFile:path.join(base,'pokemon-data/users.json'),databaseFile:path.join(base,'pokemon-data/pokemon.sqlite')});assert.ok(!paths.databaseFile.startsWith(root+path.sep));
});
test('DATA_DIR points both legacy import and SQLite at the same persistent location',async t=>{
 const {root,base}=await fixture(t),directory=path.join(base,'persistent');assert.deepEqual(resolveStoragePaths({root,env:{DATA_DIR:directory}}),{usersFile:path.join(directory,'users.json'),databaseFile:path.join(directory,'pokemon.sqlite')});
});
test('existing explicit legacy locations remain compatible with earlier startup configurations',async t=>{
 const {root,base}=await fixture(t),usersFile=path.join(base,'old/users.json');assert.deepEqual(resolveStoragePaths({root,env:{USERS_FILE:usersFile}}),{usersFile,databaseFile:path.join(base,'old/pokemon.sqlite')});
});
test('explicit options override environment file paths and the SQLite override keeps its exact location',async t=>{
 const {root,base}=await fixture(t),usersFile=path.join(base,'explicit/users.json'),databaseFile=path.join(base,'explicit/custom.sqlite');assert.deepEqual(resolveStoragePaths({root,env:{USERS_FILE:'ignored',DATABASE_FILE:'ignored'},usersFile,databaseFile}),{usersFile,databaseFile});
 const paths=resolveStoragePaths({root,env:{DATA_DIR:path.join(base,'persistent'),DATABASE_FILE:databaseFile}});assert.equal(paths.databaseFile,databaseFile);assert.equal(paths.usersFile,path.join(base,'persistent/users.json'));
});
test('unconfigured old data stops startup instead of silently creating a second database',async t=>{
 const {root,base}=await fixture(t),old=path.join(root,'data');await mkdir(old);await writeFile(path.join(old,'pokemon.sqlite'),'existing database');assert.throws(()=>resolveStoragePaths({root,env:{}}),/旧 data/);assert.equal(resolveStoragePaths({root,env:{DATA_DIR:old}}).databaseFile,path.join(old,'pokemon.sqlite'));
 // Even two existing trees need an explicit choice; do not pick a possibly stale copy.
 await mkdir(path.join(base,'pokemon-data'));await writeFile(path.join(base,'pokemon-data/pokemon.sqlite'),'other database');assert.throws(()=>resolveStoragePaths({root,env:{}}),/两份数据/);
});

test('old data with only backup or unknown files is not mistaken for a fresh deployment',async t=>{
 const {root}=await fixture(t);await mkdir(path.join(root,'data/backups'),{recursive:true});assert.throws(()=>resolveStoragePaths({root,env:{}}),/旧 data/);
});
