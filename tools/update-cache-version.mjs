// Commit a complete, versioned module graph so an ordinary refresh updates every import.
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
const root=path.resolve(import.meta.dirname,'../dist');
const files=fs.readdirSync(root).filter(name=>/\.(js|css)$/.test(name)).sort();
const hash=createHash('sha256');for(const name of files)hash.update(name).update(fs.readFileSync(path.join(root,name)));
const version=hash.digest('hex').slice(0,12);
const imports=Object.fromEntries(files.filter(name=>name.endsWith('.js')).map(name=>['./'+name,'./'+name+'?v='+version]));
const file=path.join(root,'index.html');let html=fs.readFileSync(file,'utf8');
html=html.replace(/<script type="importmap">[\s\S]*?<\/script>/g,'');
html=html.replace(/href="\.\/([^"?]+\.css)(?:\?v=[^"]*)?"/g,`href="./$1?v=${version}"`);
html=html.replace(/<script type="module" src="\.\/app\.js(?:\?v=[^"]*)?"><\/script>/,`<script type="importmap">${JSON.stringify({imports})}</script><script type="module" src="./app.js?v=${version}"></script>`);
fs.writeFileSync(file,html);console.log('Updated browser module version: '+version);
