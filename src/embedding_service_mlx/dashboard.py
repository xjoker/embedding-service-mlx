DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MLX Embedding Server</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0d1117;color:#e6edf3;font-family:'SF Mono',SFMono-Regular,Consolas,'Liberation Mono',Menlo,monospace;font-size:14px;line-height:1.5;padding:24px;min-height:100vh}
h1{font-size:20px;font-weight:600;color:#58a6ff;margin-bottom:4px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px;margin-bottom:16px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:20px}
.card-title{font-size:12px;text-transform:uppercase;letter-spacing:0.5px;color:#8b949e;margin-bottom:12px}
.metric{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px}
.metric:last-child{margin-bottom:0}
.metric-label{color:#8b949e;font-size:13px}
.metric-value{font-size:22px;font-weight:600;color:#e6edf3;transition:color 0.3s}
.metric-value.highlight{color:#58a6ff}
.metric-value.warn{color:#d29922}
.metric-value.error{color:#f85149}
.metric-value.green{color:#3fb950}
.metric-unit{font-size:12px;color:#8b949e;margin-left:4px}
.status-bar{display:flex;align-items:center;gap:8px;margin-bottom:20px}
.status-dot{width:8px;height:8px;border-radius:50%;background:#3fb950;flex-shrink:0}
.status-dot.offline{background:#f85149}
.status-text{color:#8b949e;font-size:13px}
/* progress bar */
.progress-wrap{margin-bottom:16px}
.progress-header{display:flex;justify-content:space-between;color:#8b949e;font-size:12px;margin-bottom:6px}
.progress-bar{height:6px;background:#21262d;border-radius:3px;overflow:hidden}
.progress-fill{height:100%;background:#58a6ff;border-radius:3px;transition:width 0.4s ease}
.progress-fill.active{background:#3fb950}
/* log panel */
.log-panel{background:#161b22;border:1px solid #30363d;border-radius:8px;margin-bottom:16px;display:flex;flex-direction:column;max-height:320px}
.log-header{display:flex;justify-content:space-between;align-items:center;padding:12px 16px;border-bottom:1px solid #30363d}
.log-header-title{font-size:12px;text-transform:uppercase;letter-spacing:0.5px;color:#8b949e}
.log-header-info{font-size:11px;color:#484f58}
.log-body{overflow-y:auto;padding:8px 0;flex:1;min-height:0}
.log-line{padding:2px 16px;font-size:12px;line-height:1.6;white-space:nowrap}
.log-line:hover{background:#1c2128}
.log-ts{color:#484f58;margin-right:8px}
.log-level{display:inline-block;width:52px;font-weight:600}
.log-level.INFO{color:#58a6ff}
.log-level.WARNING{color:#d29922}
.log-level.ERROR{color:#f85149}
.log-level.DEBUG{color:#8b949e}
.log-name{color:#8b949e;margin-right:8px}
.log-msg{color:#e6edf3}
.footer{color:#484f58;font-size:12px;text-align:center;margin-top:16px}
</style>
</head>
<body>
<h1>MLX Embedding Server</h1>
<div class="status-bar">
  <div class="status-dot" id="statusDot"></div>
  <span class="status-text" id="statusText">Connecting...</span>
</div>

<!-- processing progress -->
<div class="progress-wrap" id="progressWrap" style="display:none">
  <div class="progress-header">
    <span id="progressLabel">Processing...</span>
    <span id="progressDetail">0 texts</span>
  </div>
  <div class="progress-bar"><div class="progress-fill active" id="progressFill" style="width:0%"></div></div>
</div>

<div class="grid">
  <div class="card">
    <div class="card-title">Service Info</div>
    <div class="metric"><span class="metric-label">Model</span><span class="metric-value" id="modelName" style="font-size:13px;word-break:break-all;text-align:right;max-width:200px" title="">-</span></div>
    <div class="metric"><span class="metric-label">Dimension</span><span class="metric-value highlight" id="dimension">-</span></div>
    <div class="metric"><span class="metric-label">Uptime</span><span class="metric-value" id="uptime">-</span></div>
  </div>
  <div class="card">
    <div class="card-title">Memory (Metal GPU)</div>
    <div class="metric"><span class="metric-label">Used</span><span><span class="metric-value green" id="memUsed">0</span><span class="metric-unit">MB</span></span></div>
    <div class="metric"><span class="metric-label">Peak</span><span><span class="metric-value warn" id="memPeak">0</span><span class="metric-unit">MB</span></span></div>
    <div class="metric"><span class="metric-label">Cache</span><span><span class="metric-value" id="memCache">0</span><span class="metric-unit">MB</span></span></div>
  </div>
  <div class="card">
    <div class="card-title">Throughput</div>
    <div class="metric"><span class="metric-label">Tokens/s</span><span class="metric-value highlight" id="tokPerSec">0</span></div>
    <div class="metric"><span class="metric-label">Texts/s</span><span class="metric-value highlight" id="txtPerSec">0</span></div>
    <div class="metric"><span class="metric-label">QPS</span><span class="metric-value" id="qps">0</span></div>
    <div class="metric"><span class="metric-label">Total Requests</span><span class="metric-value" id="totalRequests">0</span></div>
    <div class="metric"><span class="metric-label">Total Texts</span><span class="metric-value" id="totalTexts">0</span></div>
    <div class="metric"><span class="metric-label">Total Tokens</span><span class="metric-value" id="totalTokens">0</span></div>
  </div>
  <div class="card">
    <div class="card-title">Latency</div>
    <div class="metric"><span class="metric-label">Avg</span><span><span class="metric-value" id="latAvg">0</span><span class="metric-unit">ms</span></span></div>
    <div class="metric"><span class="metric-label">P50</span><span><span class="metric-value" id="latP50">0</span><span class="metric-unit">ms</span></span></div>
    <div class="metric"><span class="metric-label">P95</span><span><span class="metric-value warn" id="latP95">0</span><span class="metric-unit">ms</span></span></div>
    <div class="metric"><span class="metric-label">P99</span><span><span class="metric-value warn" id="latP99">0</span><span class="metric-unit">ms</span></span></div>
  </div>
  <div class="card">
    <div class="card-title">Batch &amp; Queue</div>
    <div class="metric"><span class="metric-label">Queue Size</span><span class="metric-value" id="queueSize">0</span></div>
    <div class="metric"><span class="metric-label">Active Batch</span><span class="metric-value" id="activeBatch">0</span></div>
    <div class="metric"><span class="metric-label">Avg Batch Size</span><span class="metric-value" id="avgBatch">0</span></div>
    <div class="metric"><span class="metric-label">Total Batches</span><span class="metric-value" id="totalBatches">0</span></div>
  </div>
  <div class="card">
    <div class="card-title">Errors</div>
    <div class="metric"><span class="metric-label">Total Errors</span><span class="metric-value error" id="totalErrors">0</span></div>
  </div>
</div>

<!-- log panel -->
<div class="log-panel">
  <div class="log-header">
    <span class="log-header-title">Logs</span>
    <span class="log-header-info" id="logInfo">0 lines</span>
  </div>
  <div class="log-body" id="logBody"></div>
</div>

<div class="footer" id="footer">Last updated: -</div>

<script>
function fmtUptime(s){
  const d=Math.floor(s/86400),h=Math.floor(s%86400/3600),m=Math.floor(s%3600/60),sec=Math.floor(s%60);
  let p=[];if(d)p.push(d+'d');if(h)p.push(h+'h');p.push(m+'m');p.push(sec+'s');return p.join(' ');
}
function fmtNum(n){return n>=1e6?(n/1e6).toFixed(1)+'M':n>=1e3?(n/1e3).toFixed(1)+'K':String(n);}
function $(id){return document.getElementById(id);}
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML;}

let lastLogSeq=-1;
const MAX_LOG_DOM=200;

async function refreshMetrics(){
  try{
    const r=await fetch('/metrics');
    if(!r.ok)throw new Error(r.status);
    const d=await r.json();
    $('statusDot').classList.remove('offline');
    $('statusText').textContent='Running';
    $('modelName').textContent=d.model_name||'-';
    $('dimension').textContent=d.dimension||'-';
    $('uptime').textContent=fmtUptime(d.uptime_seconds);
    $('tokPerSec').textContent=d.tokens_per_sec||0;
    $('txtPerSec').textContent=d.texts_per_sec||0;
    $('qps').textContent=d.qps;
    $('totalRequests').textContent=fmtNum(d.total_requests);
    $('totalTexts').textContent=fmtNum(d.total_texts);
    $('totalTokens').textContent=fmtNum(d.total_tokens);
    $('latAvg').textContent=d.latency.avg_ms;
    $('latP50').textContent=d.latency.p50_ms;
    $('latP95').textContent=d.latency.p95_ms;
    $('latP99').textContent=d.latency.p99_ms;
    $('queueSize').textContent=d.queue_size;
    $('activeBatch').textContent=d.active_batch_size;
    $('avgBatch').textContent=d.avg_batch_size;
    $('totalBatches').textContent=fmtNum(d.total_batches);
    $('totalErrors').textContent=d.total_errors;
    // memory
    if(d.memory){
      $('memUsed').textContent=d.memory.used_mb;
      $('memPeak').textContent=d.memory.peak_mb;
      $('memCache').textContent=d.memory.cache_mb;
    }
    // progress bar
    const busy=d.active_batch_size>0||d.queue_size>0;
    const pw=$('progressWrap');
    if(busy){
      pw.style.display='block';
      const total=d.active_batch_size+d.queue_size;
      const pct=total>0?Math.round(d.active_batch_size/total*100):0;
      $('progressFill').style.width=pct+'%';
      $('progressLabel').textContent='Processing batch...';
      $('progressDetail').textContent=d.active_batch_size+' texts active, '+d.queue_size+' queued';
    }else{
      pw.style.display='none';
    }
    $('footer').textContent='Last updated: '+new Date().toLocaleTimeString();
  }catch(e){
    $('statusDot').classList.add('offline');
    $('statusText').textContent='Connection lost';
  }
}

async function refreshLogs(){
  try{
    const r=await fetch('/logs?after='+lastLogSeq);
    if(!r.ok)return;
    const lines=await r.json();
    if(!lines.length)return;
    const body=$('logBody');
    const wasAtBottom=body.scrollHeight-body.scrollTop-body.clientHeight<40;
    for(const l of lines){
      const div=document.createElement('div');
      div.className='log-line';
      div.innerHTML='<span class="log-ts">'+esc(l.ts)+'</span>'
        +'<span class="log-level '+l.level+'">'+l.level+'</span>'
        +'<span class="log-name">'+esc(l.name)+'</span>'
        +'<span class="log-msg">'+esc(l.msg)+'</span>';
      body.appendChild(div);
      lastLogSeq=l.seq;
    }
    // 截断 DOM 节点
    while(body.children.length>MAX_LOG_DOM){body.removeChild(body.firstChild);}
    $('logInfo').textContent=body.children.length+' lines';
    if(wasAtBottom)body.scrollTop=body.scrollHeight;
  }catch(e){}
}

refreshMetrics();refreshLogs();
setInterval(refreshMetrics,2000);
setInterval(refreshLogs,2000);
</script>
</body>
</html>"""


def get_dashboard_html() -> str:
    return DASHBOARD_HTML
