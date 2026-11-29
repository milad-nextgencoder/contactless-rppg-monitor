// Optional browser QA: Node 22+, Chrome CDP on 9223, headless app on 8001.
const fs = require('fs');
fs.mkdirSync('.local', {recursive:true});
const assert = require('assert');
(async () => {
  const pages = await (await fetch('http://127.0.0.1:9223/json')).json();
  const page = pages.find(p => p.type === 'page' && p.url === 'about:blank') || pages.find(p => p.url.startsWith('http://127.0.0.1:8001'));
  assert(page, 'isolated test page exists');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise(resolve => ws.onopen = resolve);
  let id = 0; const pending = new Map(); const errors = [];
  ws.onmessage = e => {
    const data = JSON.parse(e.data);
    if (data.method === 'Runtime.exceptionThrown') errors.push(data.params.exceptionDetails.text);
    if (pending.has(data.id)) { const {resolve,reject} = pending.get(data.id); pending.delete(data.id); data.error ? reject(data.error) : resolve(data.result); }
  };
  const send = (method, params={}) => new Promise((resolve,reject) => {pending.set(++id,{resolve,reject}); ws.send(JSON.stringify({id,method,params}));});
  const evaluate = async expression => {
    const value = await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
    if (value.exceptionDetails) throw new Error(JSON.stringify(value.exceptionDetails));
    return value.result.value;
  };
  await send('Runtime.enable'); await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1100,deviceScaleFactor:1,mobile:false});
  await send('Page.navigate',{url:'http://127.0.0.1:8001'});
  await new Promise(resolve=>setTimeout(resolve,1800));
  assert(await evaluate("document.getElementById('recordingStatus').textContent.includes('Logger active')"));
  const original = await evaluate("document.getElementById('studioToggle').getAttribute('aria-pressed')");
  await evaluate('toggleStudio()');
  assert.notEqual(await evaluate("document.getElementById('studioToggle').getAttribute('aria-pressed')"), original);
  await evaluate('toggleStudio()');
  await evaluate("setAlgorithm('CHROM')"); await evaluate('pollTelemetry()');
  assert.equal(await evaluate('latestData.mode'),'CHROM');
  await evaluate("setAlgorithm('POS')"); await evaluate('pollTelemetry()');
  for (const [width,height,path] of [[1440,1100,'.local/dashboard-desktop.png'],[390,844,'.local/dashboard-mobile.png']]) {
    await send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:width<500});
    await new Promise(resolve=>setTimeout(resolve,250));
    const dimensions = await evaluate('({width:innerWidth,scrollWidth:document.documentElement.scrollWidth})');
    assert(dimensions.scrollWidth <= dimensions.width, JSON.stringify(dimensions));
    const screenshot = await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});
    fs.writeFileSync(path,Buffer.from(screenshot.data,'base64'));
    console.log(`${width}px layout passed; screenshot: ${path}`);
  }
  assert.deepEqual(errors,[]);
  console.log('Browser: filter ON/OFF, mode controls, polling, responsive overflow and JavaScript errors passed');
  ws.close();
})().catch(error=>{console.error(error);process.exit(1)});
