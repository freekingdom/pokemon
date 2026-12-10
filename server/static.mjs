import {readFile,stat} from 'node:fs/promises';
import {createHash} from 'node:crypto';

// Long-lived caching is safe only when the requested URL identifies these exact bytes.
export async function serveStatic(req,res,file,url,contentType){
 const info=await stat(file);if(!info.isFile()){res.writeHead(404);res.end();return;}
 const bytes=await readFile(file),digest=createHash('sha256').update(bytes).digest('hex'),etag=`"${digest}"`;
 const image=/\.(?:png|webp)$/i.test(file),fileVersion=file.match(/\.([a-f0-9]{12})\.webp$/)?.[1];
 const versioned=image&&(url.searchParams.get('v')===digest.slice(0,12)||fileVersion===digest.slice(0,12));
 res.setHeader('Cache-Control',image?(versioned?'public, max-age=31536000, immutable':'public, max-age=0, must-revalidate'):'no-cache');
 res.setHeader('ETag',etag);res.setHeader('Last-Modified',info.mtime.toUTCString());res.setHeader('Content-Type',contentType);
 const tags=req.headers['if-none-match'],since=req.headers['if-modified-since'];
 const unchanged=tags!==undefined?tags.split(',').some(tag=>tag.trim()==='*'||tag.trim().replace(/^W\//,'')===etag):since!==undefined&&Number.isFinite(Date.parse(since))&&Math.floor(info.mtimeMs/1000)<=Math.floor(Date.parse(since)/1000);
 if(unchanged){res.writeHead(304);res.end();return;}
 res.writeHead(200,{'Content-Length':bytes.length});res.end(req.method==='HEAD'?undefined:bytes);
}
