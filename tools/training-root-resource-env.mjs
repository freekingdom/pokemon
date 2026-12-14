// Enrich the original worker's visible results. Requests and rules are shared
// byte-for-byte with the V5 worker in both experimental arms.
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {readFileSync} from 'node:fs';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {addRootResourceFacts} from '../training/root-resource-facts.mjs';

const fingerprint = createHash('sha256')
  .update(readFileSync(new URL(import.meta.url)))
  .update(readFileSync(new URL('../training/root-resource-facts.mjs', import.meta.url)))
  .digest('hex');
const worker = spawn(process.execPath, [fileURLToPath(new URL('./training-env.mjs', import.meta.url))],
  {stdio: ['pipe', 'pipe', 'inherit']});
process.stdin.pipe(worker.stdin);
worker.stdin.on('error', error => {
  if (error.code !== 'EPIPE') throw error;
});
worker.on('error', error => {
  console.error(error.message);
  process.exitCode = 1;
});
worker.on('close', code => {
  process.stdin.unpipe(worker.stdin);
  process.stdin.pause();
  if (code) process.exitCode = code;
});

function enrich(result) {
  if (Array.isArray(result)) {
    for (const entry of result) enrich(entry.transition ?? entry);
  } else if (result?.rulesFingerprint && result.cards) {
    result.rootResourceFingerprint = fingerprint;
  } else if (result?.decision) {
    addRootResourceFacts(result);
  }
}

for await (const line of createInterface({input: worker.stdout, crlfDelay: Infinity})) {
  let response = JSON.parse(line);
  try {
    enrich(response.result);
  } catch (error) {
    response = {requestId: response.requestId, error: {message: `Root resource projection: ${error.message}`}};
  }
  if (!process.stdout.write(JSON.stringify(response) + '\n')) await once(process.stdout, 'drain');
}
