import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {readdirSync} from 'node:fs';

const projectRoot=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
// Shared by the service and maintenance commands; independent of the shell cwd.
export function resolveStoragePaths({root=projectRoot,env=process.env,usersFile,databaseFile}={}){
 const explicitLegacy=usersFile??env.USERS_FILE;
 const directory=path.resolve(env.DATA_DIR||path.join(root,'..','pokemon-data'));
 const legacyFile=path.resolve(explicitLegacy||path.join(directory,'users.json'));
 const sqliteFile=path.resolve(databaseFile??env.DATABASE_FILE??path.join(explicitLegacy?path.dirname(legacyFile):directory,'pokemon.sqlite'));
 const oldDirectory=path.join(root,'data');
 if(!env.DATA_DIR&&!explicitLegacy&&!databaseFile&&!env.DATABASE_FILE&&path.resolve(oldDirectory)!==directory){
  const hasData=dir=>{try{return readdirSync(dir).some(name=>!['.DS_Store','.gitkeep','.keep'].includes(name));}catch(e){if(e.code==='ENOENT')return false;throw e;}};
  if(hasData(oldDirectory))throw Error('检测到项目内的旧 data 目录。请先停止旧服务并将完整数据目录移到项目旁的 pokemon-data，或用 DATA_DIR 指定原数据目录；为避免产生两份数据，已停止启动。');
 }
 return {usersFile:legacyFile,databaseFile:sqliteFile};
}
