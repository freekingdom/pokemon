import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {mkdir,stat} from 'node:fs/promises';
import {SqliteStore} from '../server/sqlite-store.mjs';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..'),legacyFile=process.env.USERS_FILE||path.join(root,'data/users.json');
const databaseFile=path.resolve(process.env.DATABASE_FILE||path.join(path.dirname(legacyFile),'pokemon.sqlite'));let store;
try{if(!(await stat(databaseFile)).size)throw Error('数据库为空，请先完成迁移。');store=new SqliteStore({legacyFile,databaseFile});await store.ready;const dir=path.join(path.dirname(store.file),'backups');await mkdir(dir,{recursive:true,mode:0o700});const target=path.join(dir,'pokemon-'+new Date().toISOString().replace(/[:.]/g,'-')+'.sqlite');await store.exportBackup(target);console.log('SQLite 一致性备份已保存：'+target);}catch(e){console.error('备份未完成：'+e.message);process.exitCode=1;}finally{store?.close();}
