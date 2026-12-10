import {Users} from '../server/users.mjs';
import {resolveStoragePaths} from '../server/storage-paths.mjs';
const paths=resolveStoragePaths(),users=new Users(paths.usersFile,{databaseFile:paths.databaseFile});
try{await users.ready;const db=users.storage;console.log(JSON.stringify({database:db.file,users:db.stmt('SELECT COUNT(*) AS n FROM users').get().n,personalCollections:db.stmt('SELECT COUNT(*) AS n FROM personal_collections').get().n,decks:db.stmt('SELECT COUNT(*) AS n FROM decks').get().n,integrity:db.stmt('PRAGMA quick_check').get().quick_check,migration:db.stmt('SELECT version,backup_path FROM schema_migrations').get()},null,2));}
catch(e){console.error('迁移未完成：'+e.message);process.exitCode=1;}finally{users.close();}
