import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Users} from '../server/users.mjs';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const users=new Users(process.env.USERS_FILE||path.join(root,'data/users.json'),{databaseFile:process.env.DATABASE_FILE});
try{await users.ready;const db=users.storage;console.log(JSON.stringify({database:db.file,users:db.stmt('SELECT COUNT(*) AS n FROM users').get().n,personalCollections:db.stmt('SELECT COUNT(*) AS n FROM personal_collections').get().n,decks:db.stmt('SELECT COUNT(*) AS n FROM decks').get().n,integrity:db.stmt('PRAGMA quick_check').get().quick_check,migration:db.stmt('SELECT version,backup_path FROM schema_migrations').get()},null,2));}
catch(e){console.error('迁移未完成：'+e.message);process.exitCode=1;}finally{users.close();}
