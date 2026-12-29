"""Static GUI for the catalogue; all scientific processing is server-side."""

CSS = r'''
.workspace-tabs{display:flex;gap:8px;margin:12px 0 16px;border-bottom:1px solid var(--line)}
.workspace-tabs button{margin:0 0 -1px;background:transparent;color:var(--muted);border:0;border-bottom:3px solid transparent;border-radius:0;padding:10px 16px}
.workspace-tabs button.active{border-bottom-color:var(--accent);color:var(--accent);font-weight:600}
.db-query{display:grid;grid-template-columns:180px minmax(160px,1fr) 140px auto;align-items:end;gap:10px}
.db-query label,.db-filters label{margin:0 0 4px;font-size:12px}
.db-query button{margin:0}
.db-databases{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}
.db-databases summary{cursor:pointer;font-weight:600}
.db-provider-list{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:4px 12px;max-height:210px;overflow:auto;margin-top:8px}
.db-provider-list label,.db-checks label{font-size:12px;font-weight:400;margin:0;display:flex;gap:5px;align-items:start;overflow-wrap:anywhere}
.db-kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:10px 0}
.db-kpi{padding:10px;border:1px solid var(--line);border-radius:5px}
.db-kpi strong{display:block;font-size:22px;font-variant-numeric:tabular-nums}
.db-layout{display:grid;grid-template-columns:220px minmax(0,1fr);gap:14px;align-items:start}
.db-filters{display:flex;flex-direction:column;gap:10px}
.db-filters input[type=number]{max-width:100%}.db-checks{display:grid;gap:5px}
.db-filters button,.db-actions button,.db-page button{margin:0;padding:6px 9px;font-size:12px}
.db-actions,.db-page{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.db-page{margin-top:10px;justify-content:space-between}
.db-table-scroll{overflow:auto;max-height:580px}
#dbFamilies,#dbMembers{width:100%;border-collapse:collapse;table-layout:fixed}
#dbFamilies th,#dbFamilies td,#dbMembers th,#dbMembers td{padding:8px!important;text-align:left!important;white-space:normal!important;vertical-align:middle!important;border-bottom:1px solid var(--line)!important}
#dbFamilies th,#dbMembers th{position:static!important;background:#f0f4f7!important;font-weight:600}
#dbFamilies th:first-child,#dbFamilies td:first-child,#dbMembers th:first-child,#dbMembers td:first-child{width:26px!important;text-align:left!important}
#dbFamilies td,#dbMembers td{overflow-wrap:anywhere}
#dbFamilies th:nth-child(2),#dbFamilies td:nth-child(2){width:12%}
#dbFamilies th:nth-child(3),#dbFamilies td:nth-child(3){width:18%}
#dbFamilies th:nth-child(4),#dbFamilies td:nth-child(4){width:10%}
#dbFamilies th:nth-child(5),#dbFamilies td:nth-child(5){width:16%}
#dbFamilies th:nth-child(6),#dbFamilies td:nth-child(6),#dbFamilies th:nth-child(7),#dbFamilies td:nth-child(7){width:8%}
#dbFamilies th:nth-child(8),#dbFamilies td:nth-child(8){width:76px}
#dbMembers th:nth-child(2),#dbMembers td:nth-child(2){width:18%}
#dbMembers th:nth-child(3),#dbMembers td:nth-child(3){width:18%}
#dbMembers th:nth-child(4),#dbMembers td:nth-child(4){width:8%}
#dbMembers th:nth-child(5),#dbMembers td:nth-child(5){width:20%}
#dbMembers th:nth-child(6),#dbMembers td:nth-child(6){width:14%}
#dbMembers th:nth-child(7),#dbMembers td:nth-child(7){width:76px}
.db-viewer-row{display:grid;grid-template-columns:1fr;gap:8px;margin-top:8px}.db-viewer-row.split{grid-template-columns:1fr 1fr}.db-viewer3d{position:relative;width:100%;height:420px;border:1px solid var(--line);border-radius:5px;overflow:hidden}.db-saed-wrap{border:1px solid var(--line);border-radius:5px;background:var(--bg);display:flex;align-items:center;justify-content:center;min-height:420px;overflow:hidden}.db-saed-wrap canvas{max-width:100%;height:auto}.db-legend{position:absolute;top:6px;right:6px;background:rgba(255,255,255,.88);border:1px solid var(--line);border-radius:4px;padding:5px 8px;font-size:12px;display:flex;flex-direction:column;gap:2px;pointer-events:none;z-index:2}.db-legend span{display:flex;align-items:center;gap:6px}.db-swatch{width:10px;height:10px;border-radius:2px;border:1px solid #999;display:inline-block}
.db-viewer3d canvas{display:block;position:absolute;left:0;top:0}
#dbReflPlot{width:100%;height:260px;border:1px solid var(--line);border-radius:5px;margin-top:8px;background:var(--bg)}
.db-row-active{background:#e2f0f5}.db-table-scroll button{margin:0;padding:4px 7px;font-size:12px}
.db-origin{font-size:12px;color:var(--muted)}
.db-details{margin-top:12px;border-top:1px solid var(--line);padding-top:12px}
.db-details summary{cursor:pointer}.db-meta{white-space:pre-wrap;overflow-wrap:anywhere;max-height:250px;overflow:auto;background:var(--bg);padding:10px}
.db-sticky{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.db-sticky summary{cursor:pointer}
.db-sticky select{width:auto;max-width:220px}.db-sticky button{margin:0;font-size:12px;padding:6px 9px}
.db-selected-list{max-height:120px;overflow:auto;margin:8px 0}.db-selected-list button{margin:0;padding:2px 6px}
.db-warning{color:#855411}
#dbGeometry{font-size:12px;overflow-wrap:anywhere} #dbSelectionCount{font-weight:600}
@media(max-width:850px){.db-query{grid-template-columns:1fr 1fr}.db-layout{grid-template-columns:1fr}.db-kpis{grid-template-columns:1fr 1fr}.db-filters{display:grid;grid-template-columns:1fr 1fr}.db-sticky select{max-width:100%}}
'''

TABS = r'''
<nav class="workspace-tabs" aria-label="Workspace"><button id="tabCrystal" type="button" class="active" aria-pressed="true">Crystallography</button><button id="tabDatabase" type="button" aria-pressed="false">Structure database</button></nav>
'''

PANEL = r'''
<section id="databasePanel" hidden>
<section class="card compact-card">
<div class="db-query">
<div><label for="dbMode">Search mode</label><select id="dbMode"><option value="formula">Exact formula</option><option value="elements">Exact chemical system</option></select></div>
<div><label for="dbQuery">Composition</label><input id="dbQuery" placeholder="e.g. Nb2O5" maxlength="128"></div>
<div><label for="dbLimit">Limit / database</label><select id="dbLimit"><option>100</option><option selected>250</option><option>500</option><option>1000</option></select></div>
<button id="dbSearch" disabled>Search</button>
</div>
<details class="db-databases" id="dbProviderBox" open>
<summary id="dbProviderSummary">Select databases</summary>
<div class="db-actions" style="margin-top:8px"><button class="secondary" id="dbDiscover">Load databases</button><button class="secondary" id="dbAll">Select all</button><button class="secondary" id="dbNone">Clear</button><input id="dbProviderFind" placeholder="Find database" style="max-width:220px"></div>
<div id="dbProviders" class="db-provider-list"></div>
<p class="muted small" id="dbDiscoveryNotes"></p>
</details>
<div class="db-actions"><button class="secondary" id="dbCancel" hidden>Cancel search</button>
<progress id="dbProgress" aria-label="Database progress" hidden></progress></div>
<details id="dbProgressBox" hidden open><summary>Database progress</summary><pre class="db-meta" id="dbProgressList"></pre></details>
<p id="dbStatus" class="muted small" role="status">Load the OPTIMADE registry to begin.</p>
</section>
<section class="card" id="dbResult" hidden>
<div class="db-kpis">
<div class="db-kpi"><div class="muted small">Raw records</div><strong id="dbRaw">0</strong></div>
<div class="db-kpi"><div class="muted small">Canonical records</div><strong id="dbCanonical">0</strong></div>
<div class="db-kpi"><div class="muted small">Structural families</div><strong id="dbFamiliesTotal">0</strong></div>
<div class="db-kpi"><div class="muted small">Excluded records</div><strong id="dbDropped">0</strong></div>
</div>
<p id="dbCoverage" class="small"></p>
<details><summary>Database reports and excluded records</summary><div id="dbReports" class="db-table-scroll"></div><pre id="dbExcluded" class="db-meta"></pre></details>
</section>
<section class="card compact-card" id="dbSelectionBox" hidden>
<div class="db-sticky"><details><summary id="dbSelectionCount">0 structures selected</summary><div id="dbSelected" class="db-selected-list"></div></details><button id="dbClearSelection" class="secondary">Clear selection</button><select id="dbTarget" aria-label="Destination NOMAD project"><option value="">Select writable project</option></select><button class="secondary" id="dbDownload" title="CIFs include provider records and search provenance" disabled>Download CIFs + provenance</button><button class="secondary" id="dbSave" disabled>Save to NOMAD</button><button id="dbUse" disabled>Use for indexing</button></div>
<p class="muted small" id="dbTransferInfo"></p>
</section>
<div class="db-layout" id="dbBrowse" hidden>
<aside class="card db-filters">
<div><h2>Filters</h2><label for="dbFormulaFilter">Formula contains</label><input id="dbFormulaFilter" placeholder="All formulas"></div>
<div><label>Origin</label><div class="db-checks" id="dbOrigins">
<label><input type="checkbox" value="experimental" checked>Experimental</label>
<label><input type="checkbox" value="theoretical" checked>Theoretical</label>
<label><input type="checkbox" value="hybrid" checked>Hybrid</label>
<label><input type="checkbox" value="unknown" checked>Unknown</label>
</div></div>
<div><label for="dbProviderFilter">Database record source</label><select id="dbProviderFilter"><option value="">All providers</option></select></div>
<div><label for="dbSystem">Crystal system (family representative)</label><select id="dbSystem"><option value="">All systems</option><option>triclinic</option><option>monoclinic</option><option>orthorhombic</option><option>tetragonal</option><option>trigonal</option><option>hexagonal</option><option>cubic</option></select></div>
<div><label>Record quality & provenance</label><div class="db-checks"><label><input type="checkbox" id="dbNoWarnings">No known warnings</label><label><input type="checkbox" id="dbHasDoi">Has DOI</label></div></div>
<div><label for="dbMinPubs">Minimum known DOI count</label><input id="dbMinPubs" type="number" min="0" step="1" value="0"></div>
<div><label for="dbMaxR">Maximum R(obs), fraction</label><input id="dbMaxR" type="number" min="0" max="1" step="0.01" placeholder="No limit"><div class="db-checks"><label><input type="checkbox" id="dbMissingR">Include missing R(obs)</label></div></div>
<div><label for="dbSort">Sort families</label><select id="dbSort"><option value="formula">Composition</option><option value="publications">Known publications</option><option value="records">Matching records</option></select></div>
<button class="secondary" id="dbApply">Apply filters</button><button class="secondary" id="dbReset">Reset filters</button>
</aside>
<div>
<section class="card compact-card"><h2>Structural families <span id="dbMatching" class="muted small"></span></h2>
<p class="small muted">Counts refer to matching canonical records; aliases are not independent confirmations. Symmetry is computed for the family representative.</p>
<div class="db-table-scroll"><table><thead><tr><th style="text-align:left;padding:8px">Use</th><th style="text-align:left;padding:8px">Composition</th><th style="text-align:left;padding:8px">Structure type / name</th><th style="text-align:left;padding:8px">Space group</th><th style="text-align:left;padding:8px">Origins</th><th style="text-align:left;padding:8px">Records</th><th style="text-align:left;padding:8px">DOIs</th><th style="text-align:left;padding:8px">Inspect</th></tr></thead><tbody id="dbFamilies"></tbody></table></div>
<div class="db-page"><button class="secondary" id="dbPrev">Previous</button><span id="dbPageInfo" class="small muted"></span><button class="secondary" id="dbNext">Next</button></div>
</section>
<section class="card compact-card" id="dbFamilyDetail" hidden><h2 id="dbFamilyTitle">Family</h2><p id="dbGeometry" class="muted"></p><p id="dbFamilyCounts" class="small muted"></p>
<div class="db-table-scroll"><table><thead><tr><th style="text-align:left;padding:8px">Use</th><th style="text-align:left;padding:8px">Record</th><th style="text-align:left;padding:8px">Name / title</th><th style="text-align:left;padding:8px">Origin</th><th style="text-align:left;padding:8px">Authors</th><th style="text-align:left;padding:8px">DOI</th><th style="text-align:left;padding:8px">Inspect</th></tr></thead><tbody id="dbMembers"></tbody></table></div>
<div class="db-page"><button class="secondary" id="dbMemberPrev">Previous</button><span id="dbMemberPage" class="small muted"></span><button class="secondary" id="dbMemberNext">Next</button></div>
<div id="dbRecordDetail" class="db-details" hidden><h2 id="dbRecordTitle">Record</h2><p id="dbRecordOrigin" class="small muted"></p><div id="dbRecordLinks" class="db-actions"></div><div class="db-actions"><button class="secondary" id="dbView3d" type="button">3D structure</button><button class="secondary" id="dbRefl" type="button">Reflections (q)</button><label class="small muted" for="dbSupA">cells a×b×c</label><input id="dbSupA" type="number" min="1" max="4" value="1" style="width:52px"><input id="dbSupB" type="number" min="1" max="4" value="1" style="width:52px"><input id="dbSupC" type="number" min="1" max="4" value="1" style="width:52px"><label class="small muted" for="dbZoneU">zone [u v w]</label><input id="dbZoneU" type="number" value="0" style="width:44px"><input id="dbZoneV" type="number" value="0" style="width:44px"><input id="dbZoneW" type="number" value="1" style="width:44px"><button class="secondary" id="dbSaed" type="button">SAED pattern</button></div><div id="dbViewerRow" class="db-viewer-row" hidden><div id="dbViewer3d" class="db-viewer3d"></div><div id="dbSaedWrap" class="db-saed-wrap" hidden><canvas id="dbSaedPlot" width="520" height="520"></canvas></div></div><canvas id="dbReflPlot" width="900" height="260" hidden></canvas><pre id="dbRecordMeta" class="db-meta"></pre><details><summary>Database aliases and canonicalization</summary><pre id="dbAliases" class="db-meta"></pre></details></div>
</section>
</div>
</div>

</section>
'''

SCRIPT = r'''
'use strict';
let dbRegistry=null, dbSummary=null, dbJob=null, dbBusy=false, dbPage=1, dbTotal=0, dbFamily=null, dbMemberPage=1, dbMemberTotal=0;
let dbChosen=new Map(),dbSelectedProviders=new Set(),dbFilter={},dbProviderSources=new Set();
const dbPageSize=25;
function dbStatus(message,bad=false){$('dbStatus').textContent=message;$('dbStatus').className=bad?'error small':'muted small'}
function dbPost(path,payload={}){return json(new URL('database/'+path,root),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})}
function dbControl(){
  $('dbSearch').disabled=dbBusy||!dbSelectedProviders.size||!$('dbQuery').value.trim();
  for(const id of ['dbMode','dbQuery','dbLimit','dbDiscover','dbAll','dbNone','dbProviderFind','dbApply','dbReset','dbClearSelection','dbTarget'])$(id).disabled=dbBusy;
  for(const node of document.querySelectorAll('#dbProviders input,#dbBrowse input,#dbBrowse select,#dbBrowse button,#dbSelected button'))node.disabled=dbBusy;
  $('dbPrev').disabled=dbBusy||dbPage<=1;$('dbNext').disabled=dbBusy||dbPage*dbPageSize>=dbTotal;
  $('dbMemberPrev').disabled=dbBusy||dbMemberPage<=1;$('dbMemberNext').disabled=dbBusy||dbMemberPage*dbPageSize>=dbMemberTotal;
  const count=dbChosen.size,p=projects.find(p=>p.upload_id===$('dbTarget').value&&p.writable);
  $('dbDownload').disabled=dbBusy||!count||count>50;
  $('dbSave').disabled=dbBusy||!p||!count||count>50;
  $('dbUse').disabled=dbBusy||busy||!p||!count||count+cifs.size>maxCifs;
  $('dbSelectionCount').textContent=count+' structures selected';
  $('dbTransferInfo').hidden=count+cifs.size<=maxCifs;
  $('dbTransferInfo').textContent=count+cifs.size>maxCifs?'Indexing supports up to '+maxCifs+' total candidate CIFs. Save or download a larger shortlist (up to 50).':'Saved CIFs include the original provider record and search provenance.';
  $('dbProviderSummary').textContent=dbRegistry?dbSelectedProviders.size+' / '+dbRegistry.databases.length+' databases selected':'Select databases';
}
async function dbGuard(work){
  if(dbBusy)return;dbBusy=true;dbControl();
  try{await work()}catch(e){dbStatus(e.message,true)}finally{dbBusy=false;dbControl()}
}
function dbSwitch(database){
  $('databasePanel').hidden=!database;$('crystallographyPanel').hidden=database;
  $('tabDatabase').classList.toggle('active',database);$('tabCrystal').classList.toggle('active',!database);
  $('tabDatabase').setAttribute('aria-pressed',String(database));$('tabCrystal').setAttribute('aria-pressed',String(!database));
  if(database){dbSyncProjects();if(!dbRegistry&&!dbBusy)dbGuard(dbResume)}
}
$('tabCrystal').onclick=()=>dbSwitch(false);
$('tabDatabase').onclick=()=>dbSwitch(true);
function dbSyncProjects(){
  const previous=$('dbTarget').value||$('project').value;
  optionList('dbTarget','Select writable project',projects.filter(p=>p.writable),p=>p.upload_name||p.upload_id,p=>p.upload_id);
  if(projects.some(p=>p.writable&&p.upload_id===previous))$('dbTarget').value=previous;
  dbControl();
}
let dbRunning=null;
function dbProgress(task,label){
  const progress=task.progress||{},providers=progress.providers||[];
  const pending=providers.filter(p=>['queued','running','native COD'].includes(p.state)).length;
  $('dbProgress').hidden=!providers.length;
  $('dbProgress').max=providers.length||1;
  $('dbProgress').value=providers.length-pending;
  $('dbProgressList').textContent=providers.map(p=>p.name+' · '+p.state).join('\n');
  $('dbProgressBox').hidden=!providers.length;
  $('dbCancel').disabled=task.state==='cancelling';
  dbStatus(task.state==='cancelling'?'Stopping database task…':
    (progress.phase||label)+(providers.length?' · '+(providers.length-pending)+' / '+providers.length:'…'));
}
$('dbCancel').onclick=async()=>{
  const id=dbRunning;
  if(!id)return;
  $('dbCancel').disabled=true;
  try{await dbPost('jobs/'+id+'/cancel',{})}
  catch(e){if(id===dbRunning){dbStatus(e.message,true);$('dbCancel').disabled=false}}
};
async function dbWait(task,label){
  try{
    while(['running','cancelling'].includes(task.state)){
      dbRunning=task.job_id;
      $('dbCancel').hidden=false;
      dbProgress(task,label);
      await new Promise(resolve=>setTimeout(resolve,750));
      task=await json(new URL('database/jobs/'+dbRunning,root));
    }
    if(task.state==='cancelled')throw Error('Database task cancelled. Ready for another search.');
    if(task.state!=='done')throw Error(task.error||'Database task failed.');
    return task;
  }finally{
    dbRunning=null;
    for(const id of ['dbCancel','dbProgress','dbProgressBox'])$(id).hidden=true;
  }
}
async function dbResume(){
  const task=await json(new URL('database/active',root));
  if(!task.job_id)return dbDiscover();
  const done=await dbWait(task,'Resuming database task');
  if(!dbRegistry)await dbDiscover();
  if(done.kind==='search')await dbShowSearch(done);
}
function dbRenderProviders(){
  const target=$('dbProviders');target.replaceChildren();
  const search=$('dbProviderFind').value.toLowerCase();
  for(const d of dbRegistry?.databases||[]){
    if(search&&!([d.name,d.provider,d.url].join(' ').toLowerCase().includes(search)))continue;
    const label=document.createElement('label'),check=document.createElement('input'),name=document.createElement('span');
    check.type='checkbox';check.checked=dbSelectedProviders.has(d.id);
    check.onchange=()=>{check.checked?dbSelectedProviders.add(d.id):dbSelectedProviders.delete(d.id);dbControl()};
    name.textContent=d.name+' ('+d.provider+')';label.title=d.url;label.append(check,name);target.append(label);
  }
  dbControl();
}
async function dbDiscover(){
  dbStatus('Discovering registered OPTIMADE databases…');
  const task=await dbWait(await dbPost('discover'),'Database discovery');
  const first=!dbRegistry;dbRegistry=task.registry;
  const ids=new Set(dbRegistry.databases.map(d=>d.id));
  dbSelectedProviders=new Set(first?dbRegistry.databases.filter(d=>d.provider==='cod').map(d=>d.id):[...dbSelectedProviders].filter(id=>ids.has(id)));
  dbRenderProviders();
  const errors=Object.entries(dbRegistry.discovery_errors||{});
  $('dbDiscoveryNotes').textContent=errors.length?errors.length+' provider registries unavailable: '+errors.map(([id])=>id).join(', ')+'. Select all covers the discovered databases only.':'Select all covers the currently discovered aggregatable databases.';
  dbStatus('Database catalogue ready.');
}
$('dbDiscover').onclick=()=>dbGuard(dbResume);
$('dbProviderFind').oninput=dbRenderProviders;
$('dbAll').onclick=()=>{dbSelectedProviders=new Set((dbRegistry?.databases||[]).map(d=>d.id));dbRenderProviders()};
$('dbNone').onclick=()=>{dbSelectedProviders.clear();dbRenderProviders()};
$('dbQuery').oninput=dbControl;
$('dbMode').onchange=()=>{$('dbQuery').placeholder=$('dbMode').value==='formula'?'e.g. Nb2O5':'e.g. Nb, O'};
$('dbTarget').onchange=dbControl;
function dbCell(row,value){const cell=row.insertCell();cell.textContent=value??'—';cell.style.textAlign='left';cell.style.padding='8px';return cell}
function dbActionCell(row){const cell=row.insertCell();cell.style.textAlign='left';cell.style.padding='8px';return cell}
function dbButton(label,action){const b=document.createElement('button');b.type='button';b.className='secondary';b.textContent=label;b.onclick=action;return b}
function dbRenderSummary(){
  const s=dbSummary;$('dbResult').hidden=false;$('dbBrowse').hidden=false;$('dbSelectionBox').hidden=false;
  for(const [id,value] of [['dbRaw',s.raw_count],['dbCanonical',s.canonical_count],['dbFamiliesTotal',s.family_count],['dbDropped',s.dropped.length]])$(id).textContent=value.toLocaleString();
  $('dbCoverage').className=s.partial?'db-warning small':'muted small';
  $('dbCoverage').textContent=s.partial?'Partial search: one or more endpoints failed or may be truncated. Family counts describe retrieved records only.':'Search completed with no reported truncation or provider errors.';
  const reports=$('dbReports');reports.replaceChildren();const table=document.createElement('table');
  for(const r of s.database_reports){const row=table.insertRow();dbCell(row,r.database.name);dbCell(row,r.endpoint||r.database.url);dbCell(row,r.retrieved??'—');dbCell(row,r.error?'Error: '+r.error:r.possibly_truncated?'Possibly truncated':'Completed')}
  reports.append(table);
  $('dbExcluded').textContent=[...(s.provider_notes||[]),...s.dropped.map(r=>r.key+': '+r.reason)].join('\n')||'No exclusions or notes.';
  dbProviderSources=new Set(s.provider_sources||[]);
  optionList('dbProviderFilter','All providers',[...dbProviderSources].sort(),x=>x,x=>x);
}
function dbResetFilters(){
  $('dbFormulaFilter').value='';$('dbProviderFilter').value='';$('dbSystem').value='';$('dbMinPubs').value='0';$('dbMaxR').value='';$('dbNoWarnings').checked=false;$('dbHasDoi').checked=false;$('dbMissingR').checked=false;$('dbSort').value='formula';
  for(const node of $('dbOrigins').querySelectorAll('input'))node.checked=true;
}
function dbReadFilters(){
  const origins=[...$('dbOrigins').querySelectorAll('input:checked')].map(n=>n.value);
  const r=$('dbMaxR').value,minimum=Number($('dbMinPubs').value||0);
  if(r!==''&&(!Number.isFinite(Number(r))||Number(r)<0||Number(r)>1))throw Error('R(obs) must be a fraction between 0 and 1.');
  if(!Number.isInteger(minimum)||minimum<0)throw Error('Minimum DOI count must be a nonnegative integer.');
  return {formula:$('dbFormulaFilter').value.trim(),origins:origins.length?origins:['__none__'],providers:$('dbProviderFilter').value?[$('dbProviderFilter').value]:[],crystal_system:$('dbSystem').value,no_warnings:$('dbNoWarnings').checked,has_doi:$('dbHasDoi').checked,min_publications:minimum,max_robs:r===''?null:Number(r),include_missing_robs:$('dbMissingR').checked,sort:$('dbSort').value};
}
function dbSelect(key,label,checked){
  if(checked)dbChosen.set(key,label);else dbChosen.delete(key);
  dbRenderSelection();
  for(const n of document.querySelectorAll('#dbFamilies input[data-key],#dbMembers input[data-key]'))n.checked=dbChosen.has(n.dataset.key);
}
function dbCheck(key,label){const n=document.createElement('input');n.type='checkbox';n.dataset.key=key;n.checked=dbChosen.has(key);n.setAttribute('aria-label','Select '+label);n.onchange=()=>dbSelect(key,label,n.checked);return n}
function dbOriginsText(counts){return Object.entries(counts||{}).map(([k,v])=>k+' '+v).join(' · ')||'—'}
function dbAuthorsText(meta){
  const a=(meta&&meta.authors)||'';if(!a)return '—';
  const parts=Array.isArray(a)?a:(String(a).split(/\s*;\s*/).filter(Boolean));
  const first=parts.slice(0,2).join(' & ');
  return parts.length>2?first+' et al.':(first||'—');
}
function dbRenderSelection(){
  const target=$('dbSelected');target.replaceChildren();
  for(const [key,label] of dbChosen){const row=document.createElement('div');row.className='cif-item';const name=document.createElement('span');name.textContent=label;name.title=key;row.append(name,dbButton('×',()=>dbSelect(key,label,false)));target.append(row)}
  dbControl();
}
async function dbLoadFamilies(){
  const data=await dbPost('jobs/'+dbJob+'/families',{...dbFilter,page:dbPage,page_size:dbPageSize});
  dbTotal=data.total;$('dbMatching').textContent='· '+data.total+' families / '+data.matching_records+' records';
  const tbody=$('dbFamilies');tbody.replaceChildren();
  for(const f of data.items){
    const row=tbody.insertRow();if(f.id===dbFamily)row.className='db-row-active';
    dbActionCell(row).append(dbCheck(f.matching_representative,(f.formula||'Unknown')+' · '+f.matching_representative));
    dbCell(row,f.formula);
    const typeCell=dbCell(row,f.prototype&&f.prototype.text?f.prototype.text:(f.title?String(f.title).slice(0,60):'—'));
    if(f.prototype&&f.prototype.label)typeCell.title='AFLOW '+f.prototype.label+(f.prototype.candidates&&f.prototype.candidates.length>1?' ('+f.prototype.candidates.length+' candidates)':'');
    dbCell(row,f.geometry.space_group||'Unknown');dbCell(row,dbOriginsText(f.matching_origin_counts)).className='db-origin';
    dbCell(row,f.matching_count+' / '+f.member_count);dbCell(row,f.matching_publication_count+' / '+f.publication_count);
    dbActionCell(row).append(dbButton('Inspect',()=>dbGuard(async()=>{dbFamily=f.id;dbMemberPage=1;await dbLoadMembers()})));
  }
  if(!data.items.length){const cell=tbody.insertRow().insertCell();cell.colSpan=8;cell.textContent='No families match the filters.'}
  $('dbPageInfo').textContent='Page '+dbPage+' / '+Math.max(1,Math.ceil(dbTotal/dbPageSize));
  dbControl();
}
async function dbLoadMembers(){
  const data=await dbPost('jobs/'+dbJob+'/families',{...dbFilter,family_id:dbFamily,page:dbMemberPage,page_size:dbPageSize});
  const f=data.family,g=f.geometry;dbMemberTotal=data.total;
  $('dbFamilyDetail').hidden=false;$('dbRecordDetail').hidden=true;
  $('dbFamilyTitle').textContent=(f.formula||'Unknown composition')+' · '+(g.space_group||'Unknown symmetry');
  $('dbGeometry').textContent='Representative: '+f.representative+' · a,b,c = '+g.abc_angstrom.map(v=>v.toFixed(4)).join(', ')+' Å · α,β,γ = '+g.angles_deg.map(v=>v.toFixed(2)).join(', ')+'° · '+g.nsites+' sites · symprec '+g.symprec_angstrom+' Å';
  $('dbFamilyCounts').textContent=f.matching_count+' / '+f.member_count+' canonical records · '+f.alias_count+' aliases · '+f.matching_publication_count+' / '+f.publication_count+' known DOIs · '+f.unknown_publication_count+' records without DOI.';
  const tbody=$('dbMembers');tbody.replaceChildren();
  for(const m of data.items){
    const row=tbody.insertRow();dbActionCell(row).append(dbCheck(m.key,m.formula+' · '+m.key));
    dbCell(row,m.key+(m.key===f.representative?' (representative)':''));dbCell(row,(m.metadata&&m.metadata.title)?String(m.metadata.title).slice(0,60):'—');dbCell(row,m.origin);
    dbCell(row,dbAuthorsText(m.metadata));
    const doi=dbActionCell(row);if(m.doi){const link=document.createElement('a');link.textContent=m.doi;link.href='https://doi.org/'+encodeURI(m.doi);link.target='_blank';link.rel='noopener noreferrer';doi.append(link)}else doi.textContent='—';
    dbActionCell(row).append(dbButton('Details',()=>dbShowRecord(m)));
  }
  $('dbMemberPage').textContent='Page '+dbMemberPage+' / '+Math.max(1,Math.ceil(dbMemberTotal/dbPageSize));
  dbControl();
}
function dbShowRecord(m){
  $('dbRecordDetail').hidden=false;$('dbRecordTitle').textContent=m.key;
  $('dbRecordOrigin').textContent=m.origin+' · '+m.origin_basis+(m.warnings?' · Known warning/flag':'');
  $('dbRecordLinks').replaceChildren();
  if(m.doi){const a=document.createElement('a');a.textContent='Publication DOI';a.href='https://doi.org/'+encodeURI(m.doi);a.target='_blank';a.rel='noopener noreferrer';$('dbRecordLinks').append(a)}
  const data={formula:m.formula,provider:m.provider,provider_url:m.provider_url,structure_id:m.structure_id,optimization_type:m.optimization_type,nsites:m.nsites,structure_features:m.structure_features,metadata:m.metadata};
  $('dbRecordMeta').textContent=JSON.stringify(data,null,2);$('dbAliases').textContent=JSON.stringify({aliases:m.aliases,reasons:m.canonicalization_reasons},null,2);
  dbRecordKey=m.key;
  $('dbView3d').onclick=()=>dbGuard(()=>dbShow3D(m.key));
  $('dbRefl').onclick=()=>dbGuard(()=>dbShowReflections(m.key));
  $('dbSaed').onclick=()=>dbGuard(()=>dbShowSaed(m.key));
  for(const id of ['dbZoneU','dbZoneV','dbZoneW'])$(id).onchange=()=>{if(dbRecordKey&&!$('dbSaedWrap').hidden)dbGuard(()=>dbShowSaed(dbRecordKey))};
}
let dbViewer3d=null,dbRecordKey=null;
function dbCurrentSupercell(){return [1,1,1].map((d,i)=>Math.min(4,Math.max(1,Math.round(Number([$('dbSupA'),$('dbSupB'),$('dbSupC')][i].value)||1))))}
function dbCurrentZone(){return ['dbZoneU','dbZoneV','dbZoneW'].map(id=>Math.round(Number($(id).value)||0))}
let dbSaedView=null,dbSaedSpots=[],dbSaedZone=[0,0,1];
function dbDrawSaed(spots,zone,err){
  dbSaedSpots=spots;dbSaedZone=zone;
  const c=$('dbSaedPlot');const dpr=window.devicePixelRatio||1;
  const cssW=Math.max(280,Math.min(520,($('dbSaedWrap').clientWidth||536)-16)),cssH=cssW;
  if(c.width!==Math.round(cssW*dpr)){c.width=Math.round(cssW*dpr);c.height=Math.round(cssH*dpr);c.style.width=cssW+'px';c.style.height=cssH+'px'}
  const ctx=c.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
  const W=cssW,H=cssH,pad=40,half=W/2;
  const qFull=Math.max(0.1,...spots.map(s=>Math.hypot(s.x,s.y)));
  if(!dbSaedView)dbSaedView=[0,qFull];
  const [q0,q1]=dbSaedView;const sc=(half-pad)/Math.max(1e-6,q1);
  ctx.clearRect(0,0,W,H);ctx.strokeStyle='#888';ctx.fillStyle='#333';ctx.font='11px sans-serif';
  ctx.beginPath();ctx.arc(half,half,half-pad,0,2*Math.PI);ctx.stroke();
  if(q0>1e-9){ctx.beginPath();ctx.arc(half,half,q0*sc,0,2*Math.PI);ctx.stroke()}
  ctx.fillText('SAED · zone ['+zone.join(' ')+'] · q '+q0.toFixed(2)+'–'+q1.toFixed(2)+' Å⁻¹ · rotella zoom, doppio click reset',pad,16);
  if(err){ctx.fillText('error: '+err,pad,34);return}
  if(!spots.length){ctx.fillText('no spots in the selected range',pad,34);return}
  const imax=Math.max(0.1,...spots.map(s=>s.intensity));
  for(const s of spots){
    if(s.q<q0||s.q>q1)continue;
    const px=half+s.x*sc,py=half-s.y*sc;
    const r=2+6*Math.sqrt(s.intensity/imax);
    ctx.fillStyle='#b14820';ctx.beginPath();ctx.arc(px,py,r,0,2*Math.PI);ctx.fill();
  }
  for(const s of spots.filter(s=>s.q>Math.max(q0,1e-9)&&s.q<=q1&&s.intensity/imax>0.25)){
    ctx.fillStyle='#333';ctx.fillText('('+s.hkl.join(' ')+')',half+s.x*sc+5,half-s.y*sc-4);
  }
}
function dbOrientViewer(zone,g){
  if(!dbViewer3d||!g)return;
  const [a,b,c]=g.abc_angstrom,[al,be,ga]=g.angles_deg.map(x=>x*Math.PI/180);
  const av=[a,0,0],bv=[b*Math.cos(ga),b*Math.sin(ga),0];
  const cx=c*Math.cos(be),cy=c*(Math.cos(al)-Math.cos(be)*Math.cos(ga))/Math.sin(ga);
  const cz=Math.sqrt(Math.max(1e-12,c*c-cx*cx-cy*cy)),cv=[cx,cy,cz];
  const d=[0,0,0];
  for(let i=0;i<3;i++)d[i]=zone[0]*av[i]+zone[1]*bv[i]+zone[2]*cv[i];
  const n=Math.hypot(d[0],d[1],d[2]);if(n<1e-9)return;
  const v=d.map(x=>x/n);
  const dot=Math.max(-1,Math.min(1,v[2]));
  const ax=[v[1],-v[0],0],an=Math.hypot(ax[0],ax[1],ax[2]);
  try{
    if(an<1e-6){if(dot<0)dbViewer3d.rotate(180,[1,0,0])}
    else dbViewer3d.rotate(Math.acos(dot)*180/Math.PI,[ax[0]/an,ax[1]/an,ax[2]/an]);
    dbViewer3d.zoomTo();dbViewer3d.render();
  }catch(e){}
}
async function dbShowSaed(key){
  const zone=dbCurrentZone();
  if(!zone.some(n=>n!==0)){dbStatus('Set a non-zero zone axis [u v w] first.',true);return}
  const data=await dbPost('jobs/'+dbJob+'/inspect',{key,zone_axis:zone,supercell:dbCurrentSupercell()});
  if(data.saed_error)dbStatus('SAED pattern failed: '+data.saed_error,true);
  await dbShow3D(key,data);
  $('dbViewerRow').classList.add('split');$('dbSaedWrap').hidden=false;
  dbOrientViewer(zone,data.geometry);
  dbSaedView=null;
  dbDrawSaed(data.saed||[],zone,data.saed_error);
  const c=$('dbSaedPlot');
  c.onwheel=e=>{e.preventDefault();const spots=dbSaedSpots;if(!spots.length)return;const qFull=Math.max(0.1,...spots.map(s=>Math.hypot(s.x,s.y)));if(!dbSaedView)dbSaedView=[0,qFull];const [q0,q1]=dbSaedView;const rect=c.getBoundingClientRect();const px=e.clientX-rect.left,py=e.clientY-rect.top;const half=rect.width/2,sc=(half-40)/Math.max(1e-6,q1);const qr=Math.hypot(px-half,py-half)/sc;const f=e.deltaY>0?1.25:0.8;const nq0=Math.max(0,qr-(qr-q0)*f),nq1=Math.min(qFull,qr+(q1-qr)*f);if(nq1-nq0>1e-3){dbSaedView=[nq0,nq1];dbDrawSaed(spots,dbSaedZone)}},{passive:false};
  c.ondblclick=()=>{dbSaedView=null;dbDrawSaed(dbSaedSpots,dbSaedZone)};
}
let dbMolPromise=null;
function dbMol(){if(!dbMolPromise)dbMolPromise=new Promise((res,rej)=>{if(window.$3Dmol)return res(window.$3Dmol);const s=document.createElement('script');s.src='https://3Dmol.org/build/3Dmol-min.js';s.onload=()=>res(window.$3Dmol);s.onerror=()=>rej(Error('3Dmol.js could not be loaded from CDN'));document.head.append(s)});return dbMolPromise}
async function dbInspect(key,supercell){return dbPost('jobs/'+dbJob+'/inspect',{key,supercell})}
async function dbShow3D(key,prefetch){
  const data=prefetch||await dbInspect(key,dbCurrentSupercell());const $3Dmol=await dbMol();
  const row=$('dbViewerRow');row.hidden=false;row.classList.remove('split');$('dbSaedWrap').hidden=true;
  const v=$('dbViewer3d');v.replaceChildren();
  const viewer=$3Dmol.createViewer(v,{backgroundColor:'white',orthographic:true});
  const size=()=>{const c=v.querySelector('canvas');if(c){c.width=v.clientWidth||600;c.height=v.clientHeight||420;c.style.width='100%';c.style.height='100%'}c&&viewer.resize()};
  size();
  viewer.addModel(data.cif,'cif');viewer.setStyle({},{stick:{},sphere:{scale:0.3}});
  try{viewer.setProjection('orthographic')}catch(e){}
  const legend=document.createElement('div');legend.className='db-legend';
  const jmol=($3Dmol.elementColors&&$3Dmol.elementColors.Jmol)||{};
  const elems=[...new Set(viewer.selectedAtoms({}).map(a=>a.elem))].sort();
  for(const el of elems){
    const hex=jmol[el]??jmol[el.toUpperCase()]??jmol[el.toLowerCase()]??0xff1493;
    const row=document.createElement('span'),sw=document.createElement('i');
    sw.className='db-swatch';sw.style.background='#'+hex.toString(16).padStart(6,'0');
    row.append(sw,document.createTextNode(el));legend.append(row);
  }
  if(elems.length)v.append(legend);
  viewer.zoomTo();viewer.render();
  dbViewer3d=viewer;
  new ResizeObserver(()=>{size();viewer.zoomTo();viewer.render()}).observe(v);
  return data;
}
let dbReflData=null,dbReflView=null;
function dbDrawReflections(){
  const c=$('dbReflPlot');if(!c||!dbReflData)return;c.hidden=false;
  const dpr=window.devicePixelRatio||1;
  const cssW=c.clientWidth||900,cssH=260;
  if(c.width!==Math.round(cssW*dpr)){c.width=Math.round(cssW*dpr);c.height=Math.round(cssH*dpr);c.style.height=cssH+'px'}
  const ctx=c.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
  const W=cssW,H=cssH,ml=56,mr=12,mt=18,mb=34;
  const rs=dbReflData.reflections||[];if(!rs.length)return;
  const imax=Math.max(0.1,...rs.map(r=>r.intensity));
  const qFull=Math.max(0.1,...rs.map(r=>r.q));
  if(!dbReflView)dbReflView=[0,qFull];
  const [q0,q1]=dbReflView;const span=Math.max(1e-6,q1-q0);
  const x=q=>ml+(W-ml-mr)*((q-q0)/span),y=i=>H-mb-(H-mt-mb)*(i/imax);
  ctx.clearRect(0,0,W,H);ctx.strokeStyle='#888';ctx.fillStyle='#888';ctx.font='11px sans-serif';
  ctx.beginPath();ctx.moveTo(ml,mt);ctx.lineTo(ml,H-mb);ctx.lineTo(W-mr,H-mb);ctx.stroke();
  ctx.fillText('q (Å⁻¹) — rotella per zoom, doppio click per reset',ml+6,H-mb+28);
  ctx.save();ctx.translate(14,H/2+30);ctx.rotate(-Math.PI/2);ctx.fillText('relative intensity (XRD prior)',0,0);ctx.restore();
  const step=Math.max(0.1,Math.round(span/8*10)/10);
  for(let t=Math.ceil(q0/step)*step;t<=q1;t+=step){ctx.fillText(t.toFixed(1),x(t)-8,H-mb+14);ctx.beginPath();ctx.moveTo(x(t),H-mb);ctx.lineTo(x(t),H-mb+4);ctx.stroke()}
  ctx.strokeStyle='#b14820';ctx.lineWidth=1.6;
  const inView=rs.filter(r=>r.q>=q0&&r.q<=q1);
  for(const r of inView){const px=x(r.q),py=y(r.intensity);ctx.beginPath();ctx.moveTo(px,H-mb);ctx.lineTo(px,py);ctx.stroke()}
  ctx.lineWidth=1;
  const labeled=[...inView].sort((a,b)=>b.intensity-a.intensity).slice(0,12);
  ctx.fillStyle='#333';
  for(const r of labeled){const px=x(r.q),py=y(r.intensity);ctx.fillText('('+r.hkls.map(h=>h.join(' ')).join(', ')+')',Math.min(px+2,W-78),Math.max(py-3,10))}
}
async function dbShowReflections(key){
  dbReflData=await dbInspect(key);dbReflView=null;
  dbDrawReflections();
  const c=$('dbReflPlot');
  c.onwheel=e=>{e.preventDefault();const W=c.width,ml=56,mr=12;const rs=dbReflData.reflections||[];const qFull=Math.max(0.1,...rs.map(r=>r.q));if(!dbReflView)dbReflView=[0,qFull];const [q0,q1]=dbReflView;const q=q0+(e.offsetX-ml)/(W-ml-mr)*(q1-q0);const f=e.deltaY>0?1.25:0.8;const nq0=Math.max(0,q-(q-q0)*f),nq1=Math.min(qFull,q+(q1-q)*f);if(nq1-nq0>1e-3){dbReflView=[nq0,nq1];dbDrawReflections()}},{passive:false};
  c.ondblclick=()=>{dbReflView=null;dbDrawReflections()};
}
async function dbApplyFilters(){dbFilter=dbReadFilters();dbPage=1;dbFamily=null;$('dbFamilyDetail').hidden=true;await dbLoadFamilies()}
$('dbApply').onclick=()=>dbGuard(dbApplyFilters);
$('dbReset').onclick=()=>dbGuard(async()=>{dbResetFilters();await dbApplyFilters()});
$('dbPrev').onclick=()=>dbGuard(async()=>{if(dbPage>1){dbPage--;await dbLoadFamilies()}});
$('dbNext').onclick=()=>dbGuard(async()=>{if(dbPage*dbPageSize<dbTotal){dbPage++;await dbLoadFamilies()}});
$('dbMemberPrev').onclick=()=>dbGuard(async()=>{if(dbMemberPage>1){dbMemberPage--;await dbLoadMembers()}});
$('dbMemberNext').onclick=()=>dbGuard(async()=>{if(dbMemberPage*dbPageSize<dbMemberTotal){dbMemberPage++;await dbLoadMembers()}});
$('dbClearSelection').onclick=()=>{dbChosen.clear();dbRenderSelection();for(const n of document.querySelectorAll('#dbFamilies input[data-key],#dbMembers input[data-key]'))n.checked=false};
$('dbSearch').onclick=()=>dbGuard(async()=>{
  if(dbChosen.size&&!window.confirm('Start a new search and clear the current shortlist?'))return;
  const existing=await json(new URL('database/active',root));
  if(existing.job_id)return dbResume();
  dbStatus('Submitting federated search…');
  const task=await dbWait(await dbPost('search',{query:$('dbQuery').value.trim(),mode:$('dbMode').value,database_ids:[...dbSelectedProviders],limit:Number($('dbLimit').value)}),'Federated search and structural consolidation');
  await dbShowSearch(task);
});
async function dbShowSearch(task){
  dbJob=task.job_id;dbSummary=task.summary;dbChosen.clear();dbRenderSelection();dbRenderSummary();
  dbResetFilters();await dbApplyFilters();$('dbProviderBox').open=false;
  dbStatus(dbSummary.partial?'Search completed with incomplete coverage. Inspect database reports.':'Search complete.');
}
async function dbExport(mode){
  if(!dbChosen.size||dbChosen.size>50)throw Error('Select between 1 and 50 structures.');
  const project=projects.find(p=>p.upload_id===$('dbTarget').value&&p.writable);
  if(mode!=='download'&&!project)throw Error('Select a writable NOMAD project.');
  if(mode==='use'&&(busy||dbChosen.size+cifs.size>maxCifs))throw Error('Too many candidates for the current indexing session, or analysis running.');
  dbStatus('Preparing selected CIFs and provenance…');
  const exported=await dbPost('jobs/'+dbJob+'/export',{keys:[...dbChosen.keys()],project_layout:mode!=='download'});
  const bytes=Uint8Array.from(atob(exported.zip_base64),c=>c.charCodeAt(0));
  const archive=new Blob([bytes],{type:'application/zip'});
  if(mode==='download'){
    const url=URL.createObjectURL(archive),a=document.createElement('a');a.href=url;a.download='crystal-resolver-structures.zip';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);dbStatus('Archive prepared.');return;
  }
  const dir=structuresDir;
  const q=new URLSearchParams({file_name:'structures.zip',overwrite_if_exists:'false',auto_decompress:'true'});
  await request(apiBase+'/uploads/'+encodeURIComponent(project.upload_id)+'/raw/'+encPath(dir)+'?'+q,{method:'PUT',body:archive,headers:{'Content-Type':'application/octet-stream'}});
  dbStatus('Saved '+exported.files.length+' CIFs and provenance in '+dir);
  if(mode==='use'){
    if(busy)throw Error('CIFs were saved; finish the active analysis before loading them.');
    await guarded(async()=>{
      if(cifs.size+exported.files.length>maxCifs)throw Error('Indexing candidate limit exceeded.');
      for(const f of exported.files){const file=new File([f.cif],f.name.split("/").pop(),{type:'text/plain'});if(file.size>maxCifBytes)throw Error('Generated CIF exceeds the indexing file-size limit.');await addCif(project,dir+'/'+f.name,file.name,file);const key=cifKey(project.upload_id,dir+'/'+f.name);cifs.get(key).database_provenance={record_key:f.key,provenance_path:dir+'/'+f.name+'.json'}}
      $('cifExplorer').open=false;dbSwitch(false);status('Database structures added to indexing candidates.');
    });
  }
}
$('dbDownload').onclick=()=>dbGuard(()=>dbExport('download'));
$('dbSave').onclick=()=>dbGuard(()=>dbExport('save'));
$('dbUse').onclick=()=>dbGuard(()=>dbExport('use'));
dbControl();
'''


def attach_database_ui(page: str) -> str:
    """Add the tab without recreating or clearing the crystallography workspace."""
    return (
        page.replace("</style>", CSS + "\\n</style>", 1)
        .replace('<div class="grid"><aside>', TABS + '<div class="grid" id="crystallographyPanel"><aside>', 1)
        .replace("</div></div></main>", "</div></div>" + PANEL + "</main>", 1)
        .replace("</script></body></html>", "</script><script>" + SCRIPT + "</script></body></html>", 1)
    )
