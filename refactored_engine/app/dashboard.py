DASHBOARD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Refactored Engine Safety Console</title>
<style>
:root{color-scheme:dark;--bg:#11151a;--panel:#1b222a;--text:#e8edf2;--muted:#94a3b8;--green:#36c98f;--amber:#e9b949;--red:#f06565;--grey:#667085}
body{margin:0;font:15px system-ui;background:var(--bg);color:var(--text)}main{max-width:1080px;margin:auto;padding:24px}
h1{font-size:24px}.notice{border-left:4px solid var(--amber);background:var(--panel);padding:14px;margin:16px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}.card{background:var(--panel);border:1px solid #2b3540;border-radius:8px;padding:16px}
.label{color:var(--muted);font-size:12px;text-transform:uppercase}.value{font-size:20px;margin-top:7px}.HEALTHY{color:var(--green)}.DEGRADED{color:var(--amber)}.BLOCKED{color:var(--red)}
button{background:#29333d;color:var(--text);border:1px solid #465463;padding:10px 14px;border-radius:6px;margin:5px}button.danger{border-color:var(--red);color:#ffd7d7}
input{background:#0e1216;color:var(--text);border:1px solid #465463;padding:9px;border-radius:6px}pre{white-space:pre-wrap;color:var(--muted)}
</style></head><body><main><h1>Refactored Engine Safety Console</h1>
<div class="notice">This system cannot guarantee profits. Leveraged gold and CFDs can lose money rapidly. Paper results do not prove live safety.</div>
<div class="grid"><div class="card"><div class="label">Mode</div><div class="value" id="mode">Loading</div></div>
<div class="card"><div class="label">New trades</div><div class="value" id="permission">Loading</div></div>
<div class="card"><div class="label">Emergency stop</div><div class="value" id="stop">Loading</div></div>
<div class="card"><div class="label">System health</div><div class="value" id="health">Loading</div></div>
<div class="card"><div class="label">Paper runtime</div><div class="value" id="runtime">Loading</div></div>
<div class="card"><div class="label">World Monitor</div><div class="value" id="worldmonitor">Loading</div></div>
<div class="card"><div class="label">Research risk ceiling</div><div class="value" id="researchMultiplier">Loading</div></div>
<div class="card"><div class="label">Active research warnings</div><div class="value" id="warningCount">Loading</div></div>
<div class="card"><div class="label">Market information</div><div class="value" id="marketFresh">Loading</div></div>
<div class="card"><div class="label">Account record</div><div class="value" id="accountFresh">Loading</div></div>
<div class="card"><div class="label">Balance</div><div class="value" id="balance">—</div></div>
<div class="card"><div class="label">Equity</div><div class="value" id="equity">—</div></div>
<div class="card"><div class="label">Today's result</div><div class="value" id="todayResult">—</div></div>
<div class="card"><div class="label">Daily loss room</div><div class="value" id="dailyRoom">—</div></div>
<div class="card"><div class="label">Total drawdown room</div><div class="value" id="totalRoom">—</div></div>
<div class="card"><div class="label">Open positions / cash risk</div><div class="value" id="openRisk">—</div></div>
<div class="card"><div class="label">Position check</div><div class="value" id="reconciliation">Loading</div></div></div>
<h2>Safety controls</h2><div class="card"><input id="token" type="password" placeholder="Local control token">
<input id="reason" placeholder="Reason required"><button class="danger" onclick="emergency()">Activate emergency stop</button>
<button onclick="resetEmergency()">Reset emergency stop after review</button><button onclick="pause()">Pause new entries</button><button onclick="resume()">Resume after review</button>
<button onclick="reconcileNow()">Check positions</button><button onclick="cancelPending()">Cancel system pending orders</button><button class="danger" onclick="closePositions()">Close system positions</button>
<button onclick="startRuntime()">Start paper runtime</button><button onclick="stopRuntime()">Stop paper runtime</button></div><h2>Component details</h2><pre id="details"></pre>
<script>
async function refresh(){const [r,rr,rw,ra]=await Promise.all([fetch('/health'),fetch('/runtime'),fetch('/research'),fetch('/audit/chains?limit=5')]);const d=await r.json(),rt=await rr.json(),research=await rw.json(),auditChains=await ra.json();mode.textContent=d.mode;permission.textContent=d.new_trades_permitted?'PERMITTED':'BLOCKED';permission.className='value '+(d.new_trades_permitted?'HEALTHY':'BLOCKED');stop.textContent=d.emergency_stop.active?'ACTIVE':'INACTIVE';stop.className='value '+(d.emergency_stop.active?'BLOCKED':'HEALTHY');health.textContent=d.overall;health.className='value '+d.overall;runtime.textContent=!rt.available?'UNAVAILABLE':(rt.running?'RUNNING':'STOPPED');runtime.className='value '+(rt.running?'HEALTHY':'DEGRADED');worldmonitor.textContent=research.status;worldmonitor.className='value '+(research.status==='HEALTHY'?'HEALTHY':research.status==='REDUCED'?'DEGRADED':research.status==='DISABLED'?'': 'BLOCKED');researchMultiplier.textContent=research.active_multiplier;researchMultiplier.className='value '+(research.active_multiplier==='1'?'HEALTHY':research.active_multiplier==='0'?'BLOCKED':'DEGRADED');warningCount.textContent=research.active_warnings.length;warningCount.className='value '+(research.active_warnings.length?'DEGRADED':'HEALTHY');if(rt.available){marketFresh.textContent=rt.market_data_fresh?'CURRENT':'OLD / MISSING';marketFresh.className='value '+(rt.market_data_fresh?'HEALTHY':'BLOCKED');accountFresh.textContent=rt.account_data_fresh?'CURRENT':'OLD / MISSING';accountFresh.className='value '+(rt.account_data_fresh?'HEALTHY':'BLOCKED');balance.textContent=rt.balance;equity.textContent=rt.equity;todayResult.textContent=rt.effective_result_today;dailyRoom.textContent=rt.remaining_daily_loss_room;totalRoom.textContent=rt.remaining_total_drawdown_room;openRisk.textContent=rt.open_positions+' / '+rt.open_cash_risk;reconciliation.textContent=rt.reconciliation.matched?'MATCHED':'MISMATCH';reconciliation.className='value '+(rt.reconciliation.matched?'HEALTHY':'BLOCKED')}details.textContent=JSON.stringify({components:d.components,runtime:rt,research:research,recent_audit_chains:auditChains},null,2)}
async function post(path,query=''){const token=document.getElementById('token').value;const r=await fetch(path+query,{method:'POST',headers:{'X-Control-Token':token}});if(!r.ok)alert((await r.json()).detail);await refresh()}
function getReason(){return document.getElementById('reason').value}
function emergency(){if(!getReason())return alert('Enter a reason');if(confirm('Activate the emergency stop and block all new entries?'))post('/controls/emergency-stop','?reason='+encodeURIComponent(getReason()))}
function resetEmergency(){if(!getReason())return alert('Enter the completed safety-review note');if(confirm('Reset the emergency stop after reviewing account and position state?'))post('/controls/reset-emergency-stop','?review_note='+encodeURIComponent(getReason())+'&confirmation='+encodeURIComponent('RESET EMERGENCY STOP'))}
function pause(){post('/controls/pause','?reason='+encodeURIComponent(document.getElementById('reason').value||'manual pause'))}
function resume(){if(confirm('Resume new entries only after completing the safety review?'))post('/controls/resume','?confirmation='+encodeURIComponent('RESUME AFTER SAFETY REVIEW'))}
function reconcileNow(){if(!getReason())return alert('Enter a reason');post('/controls/reconcile','?reason='+encodeURIComponent(getReason())+'&confirmation='+encodeURIComponent('RECONCILE SYSTEM STATE'))}
function cancelPending(){if(!getReason())return alert('Enter a reason');if(confirm('Cancel all pending orders owned by this system?'))post('/controls/cancel-pending','?reason='+encodeURIComponent(getReason())+'&confirmation='+encodeURIComponent('CANCEL SYSTEM PENDING ORDERS'))}
function closePositions(){if(!getReason())return alert('Enter a reason');if(confirm('Close all positions owned by this PAPER simulator at the current executable price?'))post('/controls/close-positions','?reason='+encodeURIComponent(getReason())+'&confirmation='+encodeURIComponent('CLOSE SYSTEM POSITIONS'))}
function startRuntime(){if(confirm('Start the PAPER runtime?'))post('/controls/runtime-start','?confirmation='+encodeURIComponent('START PAPER RUNTIME'))}
function stopRuntime(){if(confirm('Stop new PAPER processing and reconcile state?'))post('/controls/runtime-stop','?confirmation='+encodeURIComponent('STOP PAPER RUNTIME'))}
refresh();setInterval(refresh,5000);
</script></main></body></html>"""
