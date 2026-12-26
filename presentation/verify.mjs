import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import assert from 'node:assert/strict';

const profile = mkdtempSync(join(tmpdir(), 'petrobras-slides-'));
const browser = spawn(process.env.EDGE_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  ['--headless', '--disable-gpu', '--no-first-run', '--disable-extensions',
   '--remote-debugging-port=0', '--remote-debugging-address=127.0.0.1', '--user-data-dir='+profile,
   new URL('present.html', import.meta.url).href], {windowsHide:true, stdio:'ignore'});
let socket;
try {
  let target;
  for (let i=0; i<120 && !target; i++) {
    try {
      const port=readFileSync(join(profile,'DevToolsActivePort'),'utf8').split('\n')[0];
      const pages=await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
      target=pages.find(p=>p.url.endsWith('/present.html'));
    } catch {}
    if (!target) await wait(250);
  }
  assert(target,'Edge did not load the local presentation');
  socket=new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject});
  let seq=0;
  const pending=new Map();
  socket.onmessage=({data})=>{const m=JSON.parse(data);if(pending.has(m.id)){pending.get(m.id)(m);pending.delete(m.id)}};
  const call=(method,params={})=>new Promise(resolve=>{const id=++seq;pending.set(id,resolve);socket.send(JSON.stringify({id,method,params}))});
  const evaluate=async expression=>{
    const {result}=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
    assert(!result.exceptionDetails,JSON.stringify(result.exceptionDetails));
    return result.result.value;
  };
  await call('Emulation.setDeviceMetricsOverride',{width:1280,height:720,deviceScaleFactor:1,mobile:false});
  const count=await evaluate('slides.length');
  for(let i=0;i<count;i++){
    await evaluate("document.querySelectorAll('img').length ? Promise.all([...document.images].map(im=>im.decode())).then(()=>true) : true");
    assert.equal(await evaluate("document.querySelector('h1').textContent"),await evaluate('slides['+i+'].title'));
    assert(await evaluate("document.documentElement.scrollWidth<=innerWidth"),'horizontal overflow on slide '+(i+1));
    assert(await evaluate("document.documentElement.scrollHeight<=innerHeight+1"),'vertical overflow on slide '+(i+1));
    assert(await evaluate("notes.click();Boolean(document.querySelector('aside')?.textContent.length)"));
    await evaluate("notes.click();next.click()");
  }
  await evaluate("document.dispatchEvent(new KeyboardEvent('keydown',{key:'Home'}))");
  assert.equal(await evaluate('index'),0);
  await evaluate("jump.value=2;jump.dispatchEvent(new Event('change'))");
  assert.equal(await evaluate('index'),2);
  console.log(count+' slides passed at 1280 x 720: images decoded, titles, layout, slide controls, notes and navigation.');
} finally {socket?.close();browser.kill()}
