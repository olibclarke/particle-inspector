'use strict';
const $ = id=>document.getElementById(id);
const theme=(()=>{
 const css=getComputedStyle(document.documentElement);
 const keys=['bg','ink','input','muted','line','inset','accent','active-line','green','red','yellow','cyan','amber','blue'];
 return Object.fromEntries(keys.map(key=>[key,css.getPropertyValue('--'+key).trim()]));
})();
const data=JSON.parse($('data').textContent);
$('data').remove();
const n=data.count??data.uids.length, offline=data.offline, storage='inspector.v1.'+data.identity;
const orderKey='Particle number', scoreKey='Similarity', names=['Vault','TPP2','Icosahedral','Octahedral'];
const meta=Object.assign(Object.create(null),data.metrics||{}), byField=data.images.map(()=>[]);

const create=(tag,text,cls)=>{const el=document.createElement(tag); if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el};
const num=v=>v.toLocaleString('en-US'), px=v=>v+'px';
const visibleType=k=>k==='raw'?'Original':'Denoised';
const fmt=(key,v)=>v==null||!Number.isFinite(v)?'—':key==='Reference species'?names[v]:key===scoreKey?v.toFixed(3):Number.isInteger(v)?num(v):Math.abs(v)>100?v.toFixed(1):+v.toPrecision(4)+'';
const pair=(left,right)=>{const div=create('div',undefined,'pair');div.append(create('span',left),create('span',right));return div};
const wait=ms=>new Promise(r=>setTimeout(r,ms));
let timer, tab='all', filter=null, focus=0, anchor=0, chosen=new Set([0]), rows=[], rankAt=new Int32Array(n);
let labels=new Int16Array(n), classes=[], positive=[], negative=[], undo=[], redo=[];
// Edits use stable source rows and the binned pixel grid shared by both views.
// Cache a value key on edit so undo back to the scored positions restores
// the ranking's validity without a new search or a comparison per tile.
let centers={}, centerKey='{}', scoredCenters='{}', savedCenters='{}';
let launchXY=data.xy;
const position=i=>centers[i]||data.xy[i];
function insideField(i,xy){
 if(!Number.isInteger(i)||i<0||i>=n||!Array.isArray(xy)||xy.length!==2||!xy.every(Number.isFinite))return false;
 const [h,w]=data.images[data.fields[i]].shape;
 return xy[0]>=-.5&&xy[0]<w-.5&&xy[1]>=-.5&&xy[1]<h-.5;
}
let source=data.sources.includes('denoised')?'denoised':'raw', flip=false;
// Only the intensity controls follow the image source. Tile and crop sizes
// stay on the shared controls so a comparison keeps the same field of view.
const imageAdjustments=new Map();
let scoreSettings=null, sortKey=orderKey, direction=1, version=0;
// Provisional scores never enter the completed ranking, autosave or exports.
let live=null;
let writing=Promise.resolve(), change=0, savedChange=0, revision=data.revision, busy=false;
let zoom=1, offset=[0,0], markers=true, drag=null, fieldState=null, frame=0;
let tiles=new Map(), columns=1, side=128, pitch=156, gap=7;
let metricData={}, radialKey='', radialLoad=null;
const scroll=$('scroll'),canvas=$('field'),ctx=canvas.getContext('2d');
const plots=createPlots(),galleryWorker=createGalleryWorker(n);
let alignment=data.alignment, switching=false, ready=false;
const overlays=createOverlays();
const modeNames={stored:'Raw coordinates','2D':'2D shifts','3D':'3D shifts'};
async function switchPositions(){
 const mode=$('positions').value;
 if(switching||busy||mode===alignment){$('positions').value=alignment;return}
 cancelDrag();plots.cancel();
 switching=true;
 const previous=alignment;
 refreshStats();
 // A coordinate set is a view of the same source rows. Keep manual
 // overrides absolute, and wait for their server-side geometry to settle.
 try{
  await writing;
  if(change!==savedChange)throw new Error('Save the current edits before changing centers.');
  const result=await api('positions',{alignment:mode,kind:$('source').value,diameter:diameter()});
  alignment=mode;data.xy=result.xy;Object.assign(meta,result.columns);
  radialKey='';metricData={};dropScore();
  prepKey='';analysisSettingsChanged();watchPreparation();
  films();tiles.clear();$('tiles').replaceChildren();
 }finally{
  $('positions').value=alignment;switching=false;refreshStats();
 }
 await rebuild(true);
 if(zoom>1)centerField();
 if(previous!==alignment&&positive.length)say('Centers changed. Run Find similar to refresh the ranking.');
}
// Imported classes describe source rows. They never overwrite review labels.
const classKey='rlnClassNumber';
const hasClasses=data.starName&&(data.keys.includes(classKey)||data.partialClasses);
let relion=null;
function classShown(i){return !relion||relion.shown.has(relion.values[i])}
function particleColor(i){return relion?.colored?relion.colors.get(relion.values[i]):null}
function colorBox(el,i){
 const color=particleColor(i);
 el.classList.toggle('byClass',!!color);
 if(color)el.style.setProperty('--class-color',color);
 else el.style.removeProperty('--class-color');
}
function setShownClasses(ids){
 if(!relion)return;
 const {buttons,all}=relion;
 relion.shown=new Set(ids);
 const shown=relion.shown;
 for(const [id,btn] of buttons)btn.setAttribute('aria-pressed',String(shown.has(id)));
 relion.filtered=shown.size!==all.length;
 const panel=$('relionPanel'),toggle=$('relionClasses');
 toggle.textContent='Classes '+(relion.filtered?shown.size+'/':'')+all.length;
 toggle.classList.toggle('active',!panel.hidden||relion.filtered);
 toggle.setAttribute('aria-expanded',String(!panel.hidden));
 $('relionAll').disabled=!relion.filtered;
 $('relionNone').disabled=!shown.size;
}
async function setupRelionClasses(){
 if(!hasClasses)return;
 await getMetric(classKey);
 const values=meta[classKey],counts=new Map(),buttons=new Map(),colors=new Map();
 for(const v of values)counts.set(v,(counts.get(v)||0)+1);
 const all=[...counts.keys()].sort((a,b)=>a==null?1:b==null?-1:a-b);
 relion={values,buttons,all,colors,colored:$('classColors').checked};
 const panel=$('relionPanel');
 panel.hidden=all.length>10;
 $('relionClasses').hidden=false;
 function toggle(){panel.hidden=!panel.hidden;setShownClasses(relion.shown)}
 on('relionClasses',toggle);on('relionClose',toggle);
 function show(ids){setShownClasses(ids);return rebuild()}
 on('relionAll',()=>show(all));on('relionNone',()=>show([]));
 $('classColors').onchange=()=>{relion.colored=$('classColors').checked;paint(true);inspect();plots.redraw()};
 // Allocate the distinct palette first even when the original IDs have
 // gaps. Filtering and sorting never reassign these colors.
 const palette=[theme.blue,theme.amber,'#db98ff',theme.green,theme.red,theme.cyan,'#e2c799','#b2a2ff','#f59ed1','#b3df70'];
 for(const [index,id] of all.entries()){
  const name=id==null?'Missing':'C'+id;
  const btn=create('button',name);
  btn.dataset.relionClass=id??'missing';
  const color=palette[index]||'hsl('+((index*137.508)%360)+' 80% 69%)';
  colors.set(id,id==null?theme.muted:color);
  btn.style.setProperty('--class-color',colors.get(id));
  btn.append(create('small',num(counts.get(id))));
  btn.title=(id==null?'Missing class':'RELION class '+id)+' · '+num(counts.get(id))+' particles · Shift-click to isolate';
  btn.onclick=e=>{
   if(e.shiftKey)return show([id]);
   const next=new Set(relion.shown);
   if(!next.delete(id))next.add(id);
   return show(next);
  };
  buttons.set(id,btn);$('relionChoices').append(btn);
 }
 setShownClasses(all);
}
function say(msg){clearTimeout(timer);$('toast').textContent=msg;$('toast').hidden=false;timer=setTimeout(()=>$('toast').hidden=true,4500)}
function error(e){console.error(e);if($('dialog').open)$('body').append(create('p',e.message));else say(e.message)}
window.addEventListener('unhandledrejection',e=>error(e.reason));
function on(id,fn){$(id).onclick=fn}
// On short screens the open tools share their own scroll area. Reveal a
// newly opened panel without moving the particle grid or the entire page.
const toolsBox=$('galleryTools');
new MutationObserver(records=>{
 for(const {target} of records){
  if(target.hidden||target.parentElement!==toolsBox)continue;
  const box=toolsBox.getBoundingClientRect(),panel=target.getBoundingClientRect();
  if(panel.top<box.top)toolsBox.scrollTop+=panel.top-box.top;
  else if(panel.bottom>box.bottom)toolsBox.scrollTop+=Math.min(panel.top-box.top,panel.bottom-box.bottom);
 }
}).observe(toolsBox,{subtree:true,attributes:true,attributeFilter:['hidden']});
let checkExport;
function dialog(title,...items){
 checkExport=null;
 $('title').textContent=title;$('body').replaceChildren(...items);$('actions').replaceChildren();
 if(!$('dialog').open)$('dialog').showModal();
}
function action(label,fn,main=false){const btn=create('button',label,main?'action':'');btn.onclick=fn;$('actions').append(btn);return btn}
const closeDialog=()=>$('dialog').close();
on('close',closeDialog);
// A running source checkout can still serve the older JSON-only template.
function postRequest(path,payload){
 if(data.binary)return inspectorWire.post(path,payload,true);
 return {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)};
}
async function api(path,payload,signal){
 const init=payload?postRequest(path,{...payload,token:data.token,revision}):{headers:{}};
 if(signal)init.signal=signal;
 if(data.binary)init.headers.Accept=inspectorWire.mime;
 // Relative requests keep images, scores and edits in this review's URL.
 const response=await fetch(path,init);
 if(data.binary)return inspectorWire.read(response);
 const value=await response.json();
 if(!response.ok)throw new Error(value.error||'Request failed');
 return value;
}
function reviewOptions(){
 return {classes:[...classes],positive:[...positive],negative:[...negative],
         kind:$('source').value,statsKind:$('statsSource').value,diameter:diameter(),feedback:$('feedback').checked};
}
function documentState(){
 return {identity:data.identity,labels:Array.from(labels),...reviewOptions(),
         ...(data.recenter?{centers:{...centers}}:{})};
}
// All edits use source rows, regardless of rank, filters or alignment. Keep
// the last acknowledged state while writes are pending, including on failure.
const synced=data.deltas&&!offline?{labels:new Int8Array(n),centers:{},options:null}:null;
const dirtyRows=new Set(),dirtyCenters=new Set();
function encodeDecisions(patch,ids,values){
 const runs=[],maskBytes=Math.ceil(n/8),size=maskBytes+ids.length;
 for(let start=0;start<ids.length;){
  let end=start+1;
  while(end<ids.length&&ids[end]===ids[end-1]+1&&values[end]===values[start])end++;
  runs.push([ids[start],end-start,values[start]]);
  // For a fragmented selection, cap the payload at one bit per source row
  // and one signed byte per changed row. Long contiguous runs stay tiny.
  if(data.binary&&runs.length*8>size+128){
   const bytes=new Uint8Array(size);
   for(const i of ids)bytes[i>>>3]|=1<<(i&7);
   bytes.set(values,maskBytes);
   patch.packedLabels=bytes;
   return;
  }
  start=end;
 }
 if(runs.length)patch.labels=runs;
}
function reviewPatch(){
 const patch={identity:data.identity},options=reviewOptions();
 for(const [key,value] of Object.entries(options)){
  if(!synced.options||JSON.stringify(value)!==JSON.stringify(synced.options[key]))patch[key]=value;
 }
 const ids=[...dirtyRows].filter(i=>labels[i]!==synced.labels[i]).sort((a,b)=>a-b);
 const values=Int8Array.from(ids,i=>labels[i]);
 encodeDecisions(patch,ids,values);
 for(const i of dirtyCenters){
  const a=centers[i],b=synced.centers[i];
  if(a?.[0]!==b?.[0]||a?.[1]!==b?.[1])(patch.centers??={})[i]=a??null;
 }
 function acknowledge(){
  // An undo, import or second edit may have arrived during this request.
  // Commit only the snapshot that was sent, then retain all newer changes.
  synced.options=options;
  ids.forEach((i,j)=>synced.labels[i]=values[j]);
  for(const [i,xy] of Object.entries(patch.centers||{})){
   if(xy)synced.centers[i]=xy;else delete synced.centers[i];
  }
  for(const i of dirtyRows)if(labels[i]===synced.labels[i])dirtyRows.delete(i);
  for(const i of dirtyCenters){
   const a=centers[i],b=synced.centers[i];
   if(a?.[0]===b?.[0]&&a?.[1]===b?.[1])dirtyCenters.delete(i);
  }
 }
 return {patch,acknowledge};
}
function restore(doc){
 if(!doc)return;
 if(!Array.isArray(doc.positive)||!Array.isArray(doc.negative)||!Array.isArray(doc.labels)||
    ('feedback' in doc&&typeof doc.feedback!=='boolean'))throw new Error('Invalid review file.');
 const ids=[...doc.positive,...doc.negative];
 if(doc.identity!==data.identity||doc.labels.length!==n||!Array.isArray(doc.classes)||doc.classes.length>120||
  !doc.classes.every(t=>typeof t==='string'&&/^[A-Za-z][A-Za-z0-9_]{0,31}$/.test(t))||new Set(doc.classes.map(t=>t.toLowerCase())).size!==doc.classes.length||
  !doc.labels.every(i=>Number.isInteger(i)&&i>=-1&&i<=doc.classes.length+1)||
  new Set(ids).size!==ids.length||ids.length>64||ids.some(i=>!Number.isInteger(i)||i<0||i>=n)||
  !data.sources.includes(doc.kind)||('statsKind' in doc&&!data.sources.includes(doc.statsKind))||
  !validD(doc.diameter))throw new Error('Invalid session or different input particles.');
 const edits=doc.centers===undefined?{}:doc.centers;
 if(!edits||typeof edits!=='object'||Array.isArray(edits)||
    Object.entries(edits).some(([k,v])=>!data.recenter||String(+k)!==k||!insideField(+k,v)))
  throw new Error('Invalid particle centers or unsupported review.');
 if(synced&&doc!==data.doc){
  // Imported sessions replace the review, including resets to undecided.
  for(let i=0;i<n;i++)if(labels[i]!==doc.labels[i])dirtyRows.add(i);
  for(const key of Object.keys(centers))dirtyCenters.add(+key);
  for(const key of Object.keys(edits))dirtyCenters.add(+key);
 }
 centers={...edits};
 centerKey=JSON.stringify(centers);
 labels=Int16Array.from(doc.labels);classes=doc.classes;positive=doc.positive;negative=doc.negative;
 $('source').value=doc.kind;$('diameter').value=doc.diameter;$('feedback').checked=doc.feedback!==false;
 $('statsSource').value=doc.statsKind??'raw';
 if(synced&&doc===data.doc){
  synced.labels.set(labels);synced.centers={...centers};synced.options=reviewOptions();
 }
}
function queueSave(){
 const round=++change;
 $('saved').textContent=savedCenters===centerKey?'Saving…':'Updating descriptor…';
 if(offline){
  try{localStorage.setItem(storage,JSON.stringify(documentState()));savedChange=round;$('saved').textContent='Saved locally'}
  catch{$('saved').textContent='Download to save'}
  return;
 }
 writing=writing.then(async()=>{
  if(round!==change)return;
  const moved=centerKey;
  const delta=synced?reviewPatch():null;
  const answer=await api('save',delta?{patch:delta.patch,alignment}:{doc:documentState(),alignment});
  delta?.acknowledge();
  revision=answer.revision;savedChange=round;savedCenters=moved;
  if(answer.geometry){
   const {rows:ids,columns}=answer.geometry;
   for(const [key,values] of Object.entries(columns)){
    if(meta[key]){
     ids.forEach((i,j)=>meta[key][i]=values[j]);
     galleryWorker.invalidate(key);
    }
   }
   if(!busy&&(sortKey in columns||filter?.key in columns||Object.keys(columns).some(plots.uses)))await rebuild(true);
   else inspect();
  }
  if(data.precompute&&(prepKey!==bankKey()||prepStatsKey!==statsKey()||answer.geometry))watchPreparation();
  if(round===change){$('saved').textContent='Saved';$('saved').classList.remove('failed')}
 }).catch(e=>{$('saved').textContent='Save failed';$('saved').classList.add('failed');error(e)});
}
window.addEventListener('beforeunload',e=>{if(change!==savedChange){e.preventDefault();e.returnValue=''}});
function validD(d){return Number.isFinite(d)&&d>=data.diameter*.1&&d<=data.diameter*3&&(!offline||data.diameters.includes(d))}
function diameter(){const d=+$('diameter').value;return validD(d)?d:data.diameter}
function bankKey(kind=$('source').value){return kind+'/'+diameter()+(alignment?'/'+alignment:'')}
function statsKey(){return bankKey($('statsSource').value)}
function galleryUsesMeasurements(){return data.radial.includes(sortKey)||data.radial.includes(filter?.key)}
function usesRadial(){return galleryUsesMeasurements()||data.radial.some(plots.uses)}
function view(){return flip?(source==='denoised'?'raw':'denoised'):source}
function settings(){return {kind:$('source').value,diameter:diameter(),alignment,positive:[...positive],negative:$('feedback').checked?[...negative]:[]}}
function scoresCurrent(){
 return !!scoreSettings&&scoredCenters===centerKey&&JSON.stringify(scoreSettings)===JSON.stringify(settings());
}
const countKey='Neighbors within 1 diameter';
const metricHints=new Map([
 [countKey,'Other primary picks within '+data.diameter+' Å on this micrograph. Uses the input diameter.'],
 ['Nearest neighbor (Å)','Distance to the closest other primary pick on this micrograph.'],
 ['Signal offset (% D)','Distance from the pick to the absolute contrast centroid as a percentage of scoring diameter. Check for neighbors before moving the center.'],
 ['Outer signal fraction','Share of absolute contrast between 0.50 and 0.70 scoring diameters from the pick. High values can indicate crowding.'],
 ['Gradient coherence','0 means no preferred gradient direction. Near 1, look for a strong edge or an elongated particle.'],
 ['Peak contrast (σ)','Strongest absolute contrast in smoothed background SD units. Look for compact features or unusually quiet background.'],
 ['Background SD','Intensity variation in the background annulus, in input units.']
]);
const geometryKeys=['Nearest neighbor (Å)',countKey,'Edge distance (Å)','Picks on field'];
function setOptions(id,arr,value){
 const select=$(id);
 const measures=['sort','metric','plotX','plotY'].includes(id)&&arr.every(k=>typeof k==='string');
 const groups=new Map();
 select.replaceChildren();
 for(const item of arr){
  const option=Array.isArray(item)?new Option(item[1],item[0]):new Option(item,item);
  if(measures&&item!==orderKey&&item!==scoreKey){
   const label=data.radial.includes(item)?'Image measurements':geometryKeys.includes(item)?'Micrograph geometry':'Source metadata';
   if(!groups.has(label)){const group=create('optgroup');group.label=label;groups.set(label,group)}
   if(metricHints.has(item))option.title=metricHints.get(item);
   groups.get(label).append(option);
  }else select.append(option);
 }
 for(const label of ['Micrograph geometry','Image measurements','Source metadata']){
  if(groups.has(label))select.append(groups.get(label));
 }
 select.value=value??(measures?arr[0]:select.value);
}
function classOptions(){
 setOptions('assign',[['',hasClasses?'Assign review class…':'Assign class…'],...classes.map((t,i)=>[i+2,t]),['new','+ New class…']]);
 const old=$('classfilter').value;
 setOptions('classfilter',[['',hasClasses?'All review classes':'All classes'],...classes.map((t,i)=>[i+2,t])]);
 if(classes[Number(old)-2])$('classfilter').value=old;
}
function scoreOptions(){
 const keys=[orderKey,...(meta[scoreKey]?[scoreKey]:[]),...data.keys,...data.radial];
 setOptions('sort',keys,sortKey);
 const old=$('metric').value;
 setOptions('metric',keys,keys.includes(old)?old:sortKey);
 plots.options(keys);
}
function updateCropWidth(){
 const width=Math.round(data.diameter*+$('scale').value)+' Å';
 $('width').textContent=width;
 $('scale').setAttribute('aria-valuetext',width);
}
// A restore replaces labels. Edits, including undo and redo, advance change.
// Moving the selection or changing the view can reuse the same counts.
let decisionCounts;
function refreshStats(){
 if($('dialog').open)checkExport?.();
 if(decisionCounts?.labels!==labels||decisionCounts.change!==change){
  let yes=0,no=0;for(const v of labels){if(v>0)yes++;else if(v<0)no++}
  decisionCounts={labels,change,all:n,yes,no,maybe:n-yes-no};
 }
 const stats=decisionCounts;
 document.querySelectorAll('[data-tab]').forEach(t=>{t.classList.toggle('active',tab===t.dataset.tab);t.setAttribute('aria-pressed',String(tab===t.dataset.tab));t.querySelector('b').textContent=num(stats[t.dataset.tab])});
 $('undo').disabled=!undo.length;$('redo').disabled=!redo.length;
 const streaming=!!live?.scores;
 let outside=streaming?chosen.size:0;
 if(streaming)for(const i of rows)if(chosen.has(i))outside--;
 $('selection').textContent=num(chosen.size)+' selected'+(outside?' · '+num(outside)+' outside live hits':'');
 for(const k of ['accept','reject','unset','assign','deselect','positive','negative'])$(k).disabled=chosen.size===0;
 $('rank').disabled=busy||switching||!positive.length;
 $('positions').disabled=busy||switching||data.positionModes?.length===1;
 $('positionNote').textContent=switching?'Updating centers…':centerKey!=='{}'?'Manual centers take priority':
   data.positionModes?.length===1?'Only valid mode for this set':'Gallery · micrograph · scoring';
 setInactive(!ready||switching);
 $('examples').disabled=busy;
 $('resetmarks').disabled=busy||!(positive.length||negative.length||meta[scoreKey]);
 for(const id of ['sort','direction','diameter','export','clearresult'])$(id).disabled=busy;
 for(const id of ['source','statsSource'])$(id).disabled=busy||data.sources.length<2;
 $('direction').textContent=streaming||direction<0?'↓':'↑';
 $('selectall').textContent=streaming?'Select shown':'Select all';
 $('selectall').title=streaming?'Select the current live hits':'Select all matching particles';
 $('filter').classList.toggle('active',!!filter||!$('filters').hidden);
 updateCropWidth();
 $('markers').classList.toggle('active',markers);$('markers').setAttribute('aria-pressed',String(markers));
 if(!busy){
  const stale=scoreSettings&&!scoresCurrent();
  $('ranknote').textContent=scoreSettings&&scoredCenters!==centerKey?'Centers changed. Run Find similar to update the scores.':
    stale?'Settings or examples changed. Run Find similar to update.':
    positive.length?'Click an example thumbnail to remove it. Decisions stay separate.':'Select particles and press P to add examples. N adds counterexamples.';
 }
 plots.sync();
 const measuring=galleryUsesMeasurements()&&plots.measurementNote();
 const clearable=filter||plots.range||relion?.filtered||meta[scoreKey]||tab!=='all';
 $('result').hidden=!measuring&&!streaming&&!clearable;
 $('clearresult').hidden=streaming||!clearable;
 $('holdResults').hidden=!streaming;
 const terms=[];
 if(streaming){
  terms.push((live.held?'Order held':'Live')+' · Top '+num(live.scores.size)+' so far · training examples excluded');
  $('holdResults').textContent=live.held?'Resume live':'Hold order';
  $('holdResults').setAttribute('aria-pressed',String(live.held));
  $('holdResults').title=live.held?'Show the latest hits':'Keep these hits in place while scoring continues';
  $('ranknote').textContent='Review hits now. Example changes apply to the next search.';
 }else if(scoreSettings)terms.push((scoresCurrent()?'NCC':'Previous NCC')+' · '+visibleType(scoreSettings.kind)+' · '+scoreSettings.diameter+' Å · '+scoreSettings.positive.length+' positive / '+scoreSettings.negative.length+' negative');
 if(filter?.key==='Teaching field'&&filter.low===0&&filter.high===0){
  terms.push('Held-out');
  if(!streaming&&scoreSettings&&sortKey===scoreKey&&direction<0&&meta['Reference species']){
   for(const [key,demo] of Object.entries(data.presets||{})){
    if(demo.positive.join(',')!==scoreSettings.positive.join(','))continue;
    const species=['vault','tpp2','ico','oct'].indexOf(key);
    const first=rows.slice(0,50);
    terms.push(first.filter(i=>meta['Reference species'][i]===species).length+'/'+first.length+' '+names[species]);
   }
  }
 }else if(filter&&filter.key)terms.push(filter.key+' '+(filter.low??'−∞')+' to '+(filter.high??'∞'));
 if(filter?.cls)terms.push(classes[filter.cls-2]);
 if(filter?.hide)terms.push('Examples hidden');
 if(relion?.filtered){
  const ids=relion.all.filter(id=>relion.shown.has(id));
  terms.push(ids.length&&ids.length<=6?'RELION '+ids.map(v=>v==null?'Missing':'C'+v).join(', '):
   num(ids.length)+' of '+num(relion.all.length)+' RELION classes');
 }
 if(plots.range)terms.push(plots.summary());
 if(measuring)terms.push(measuring);
 if(!streaming||rows.length!==live.scores.size)terms.push(num(rows.length)+' shown');
 $('summary').textContent=terms.join('   ·   ');
}
let prepKey='',prepStatsKey='',statsReady=false,prepTimer,prepVersion=0;
// A bad source plane affects every pick on it. Keep the two source summaries
// independent even when the user swaps the pass order or pauses preparation.
const unavailable=new Map(),warningRows=new Map();
const imageProblems={constant:'constant pixels',near_constant:'nearly constant pixels',nonfinite:'NaN or infinity'};
function rememberUnavailable(kind,info){
 if(info?.fields>0&&info.fields>=(unavailable.get(kind)?.fields??0))unavailable.set(kind,info);
}
function updateImageWarnings(){
 const search=$('source').value,stats=$('statsSource').value;
 for(const [kind,info] of unavailable){
  let row=warningRows.get(kind);
  if(!row){
   row=create('details');row.dataset.source=kind;
   row.append(create('summary'),create('p'),create('p'));
   $('imageWarnings').append(row);warningRows.set(kind,row);
  }
  const uses=[];
  if(search===kind)uses.push('similarity scores');
  if(stats===kind)uses.push('image measurements');
  row.hidden=!uses.length&&kind!==view();
  if(row.hidden)continue;
  const count=(n,word)=>num(n)+' '+word+(n===1?'':'s');
  const all=info.particles===n;
  const other=all&&data.sources.find(k=>k!==kind&&unavailable.get(k)?.particles!==n);
  const affected=all?'No usable images · '+count(info.particles,'pick')+' on '+count(info.fields,'field'):
    count(info.fields,'image')+' unavailable · '+count(info.particles,'pick');
  const summary=visibleType(kind)+' · '+affected+(other?' · Try '+visibleType(other):'');
  const reasons=Object.entries(info.reasons).filter(([,total])=>total>0).map(([reason,total])=>{
   const fields=info.examples.filter(x=>x.reason===reason).map(x=>'M'+(x.field+1));
   return num(total)+' with '+imageProblems[reason]+(fields.length?' ('+fields.join(', ')+(fields.length<total?', …':'')+')':'');
  });
  const message=uses.length?'No '+uses.join(' or ')+' for these picks. Decisions are kept.':
     'The other image source is used for both calculations.';
  [summary,reasons.join(' · '),message].forEach((text,i)=>{
   if(row.children[i].textContent!==text)row.children[i].textContent=text;
  });
 }
 if(fieldState?.failed)showFieldProblem(fieldState);
}
function showFieldProblem(st){
 const reason=unavailable.get(st.kind)?.examples.find(x=>x.field===st.f)?.reason;
 $('fieldhint').hidden=false;$('fieldhint').textContent='Field unavailable'+(reason?' · '+imageProblems[reason]:'');
}
function analysisSettingsChanged(){
 if(prepKey!==bankKey()||prepStatsKey!==statsKey()){
  $('precompute').hidden=true;
  $('prepFailure').textContent='';
 }
 updateImageWarnings();
}
async function changeWorkers(){
 const select=$('workers'),workers=+select.value;
 select.disabled=true;
 try{
  await writing;
  const result=await api('preparation',{workers});
  data.workers=result.workers;
 }catch(e){error(e)}
 finally{
  select.value=data.workers;select.disabled=false;
  watchPreparation();
 }
}
function showPreparation(prefix,name,step,diameter){
 const {state,kind,total}=step,bar=$(prefix+'Bar');
 // A foreground request in another tab can advance the statistics cache
 // while the background counter stays at the point where it yielded.
 const measuring=state==='searching'&&kind===$('statsSource').value&&usesRadial();
 const done=measuring?Math.max(step.done,plots.available()):step.done;
 const ready=state==='ready';
 $(prefix+'Label').textContent=({
  ready:'✓ '+name+' ready',waiting:name,queued:'Starting '+name.toLowerCase(),
  preparing:name+' · '+visibleType(kind),searching:measuring?'Measuring '+visibleType(kind):'Searching',paused:name+' paused',error:name+' failed'
 })[state];
 $(prefix+'Stage').title=visibleType(kind)+' · '+diameter+' Å · '+num(done)+' of '+num(total)+' particles';
 bar.max=total;bar.value=done;
 bar.hidden=ready||state==='waiting'||state==='searching'&&!measuring;
 $(prefix+'Count').textContent=ready?'':state==='waiting'?'After descriptors':
  num(done)+' / '+num(total)+' · '+Math.floor(100*done/total)+'%';
}
async function watchPreparation(){
 if(!data.precompute)return;
 clearTimeout(prepTimer);
 const version=++prepVersion;
 const panel=$('precompute'),action=$('prepAction');
 let status;
 try{status=await api('preparation')}catch{}
 if(version!==prepVersion)return;
 if(status?.workers&&!$('workers').disabled){
  data.workers=status.workers;
  $('workers').value=status.workers;
 }
 const matches=status&&status.kind+'/'+status.diameter+(status.alignment?'/'+status.alignment:'')===bankKey()&&
  status.statistics.kind===$('statsSource').value;
 panel.hidden=!matches||busy;
 const next=status?.state==='ready'?status.statistics:status;
 if(matches){
  const {statistics,kind,diameter}=status,{state}=next;
  const shared=statistics.kind===kind;
  rememberUnavailable(kind,status.unavailable);
  if(!shared)rememberUnavailable(statistics.kind,statistics.unavailable);
  updateImageWarnings();
  const failure=state==='error'&&next.error?visibleType(next.kind)+' · '+next.error:'';
  if($('prepFailure').textContent!==failure)$('prepFailure').textContent=failure;
  prepKey=bankKey();prepStatsKey=statsKey();statsReady=statistics.state==='ready';
  plots.advance(statistics.done,state==='searching'||status.foreground,status.paused);
  showPreparation('prep',shared?'Descriptors and statistics':'Descriptors',status,diameter);
  $('statsStage').hidden=shared;
  if(!shared)showPreparation('stats','Statistics',statistics,diameter);
  panel.classList.toggle('complete',state==='ready');
  action.hidden=state==='ready'||state==='searching';
  action.textContent=state==='error'?'Retry':status.paused?'Resume':'Pause';
  action.onclick=async()=>{
   action.disabled=true;
   try{
    await writing;
    await api('preparation',{paused:state!=='error'&&!status.paused});
    await watchPreparation();
   }catch(e){error(e)}
   finally{action.disabled=false}
  };
 }
 // Idle tabs only need to detect changes made by another review window.
 const active=matches&&(status.foreground||['queued','preparing','searching'].includes(next.state));
 prepTimer=setTimeout(watchPreparation,active&&!document.hidden?1100:8000);
}
let selectionVersion=0;
function keepSelection(){selectionVersion++;if(live)live.touched=true}
// A worker or live ranking can finish between pointerdown and click. Hold
// the visible buttons in place until the browser has delivered the click.
let plotPressed=null;
for(const target of [scroll,canvas,$('magnify'),$('class2d'),$('plotCanvas')])target.addEventListener('pointerdown',e=>{
 if(!e.isPrimary||e.button!==0||plotPressed&&!plotPressed.ending)return;
 const press=plotPressed={id:e.pointerId};
 press.done=new Promise(resolve=>press.release=resolve);
});
for(const event of ['pointerup','pointercancel','blur'])window.addEventListener(event,e=>{
 const press=plotPressed;
 if(!press||press.ending||event!=='blur'&&press.id!==e.pointerId)return;
 press.ending=true;
 setTimeout(()=>{if(plotPressed===press)plotPressed=null;press.release()},0);
});
function updateHits(){
 if(!live?.pending||live.held||plotPressed||document.hidden)return;
 const {best,bestScores}=live.pending;
 live.pending=null;
 const previous=live.scores;
 if(previous&&previous.size===best.length&&best.every((i,j)=>live.ids[j]===i))return;
 if(!previous)setOptions('sort',[[scoreKey,'Similarity · Live']],scoreKey);
 live.ids=best;
 live.scores=new Map(best.map((i,j)=>[i,bestScores?.[j]]));
 live.updated=performance.now();
 showHits(true);
}
on('holdResults',()=>{
 if(!live?.scores)return;
 live.held=!live.held;
 if(!live.held)updateHits();
 refreshStats();
});
function watchSearch(run,doRank){
 const panel=$('searchProgress'),bar=$('searchBar'),stage=$('searchStage'),count=$('searchCount');
 const start=performance.now();
 let stopped=false,pollTimer;
 const measuring='Measuring '+visibleType($('statsSource').value).toLowerCase()+' images';
 stage.textContent=doRank?'Preparing search':measuring;
 count.textContent='';bar.removeAttribute('value');
 const reveal=setTimeout(()=>panel.hidden=false,200);
 async function poll(){
  let p;
  try{p=await api('progress?run='+encodeURIComponent(run))}catch{}
  if(stopped)return;
  // The original server only reports a [completed, total] crop count.
  if(Array.isArray(p))p={phase:'preparing',done:p[0],total:p[1]};
  const elapsed=Math.floor((performance.now()-start)/1000);
  if(p&&p.total>0){
   stage.textContent=({examples:'Reading examples',preparing:'Preparing crops',
     scoring:'Scoring particles',metrics:measuring,finalizing:'Finalizing scores',returning:'Sending results'})[p.phase];
   bar.max=p.total;bar.value=p.done;
   count.textContent=num(p.done)+' / '+num(p.total)+' · '+Math.floor(100*p.done/p.total)+'%';
   if(live&&p.phase==='scoring'&&p.best?.length&&p.done<p.total){
    live.pending=p;
    // Avoid a queue of obsolete image requests, especially on Original.
    if(!live.scores||performance.now()-live.updated>=1000&&!tilesLoading())updateHits();
   }
  }else if(elapsed>0){
   count.textContent=elapsed+' s elapsed';
  }
  pollTimer=setTimeout(poll,450);
 }
 // Often a warm search can go straight to the final order.
 pollTimer=setTimeout(poll,doRank&&prepKey===bankKey()&&$('prepBar').value===n?650:240);
 return ()=>{
  stopped=true;clearTimeout(reveal);clearTimeout(pollTimer);
  panel.hidden=true;
 };
}
async function analyze(doRank){
 if(busy)throw new Error('Wait for the current ranking.');
 if(doRank&&!positive.length)throw new Error('Mark at least one example first.');
 // Each request reads just one image source. Only share results when the
 // measurement and search settings point to the same crop bank.
 const s=settings(), positions=centerKey;
 if(!doRank){s.kind=$('statsSource').value;s.positive=s.negative=[]}
 const key=bankKey(s.kind);
 busy=true;refreshStats();$('ranknote').textContent='Computing '+(doRank?'NCC scores':'image measurements')+'…';
 $('precompute').hidden=true;
 let stopProgress,completed=false;
 try{
  let out;
  if(offline){
   await wait(30);const bank=data.banks[key];
   out={metrics:bank.metrics,scores:doRank?offlineRank(bank.coeff,n,s.positive,s.negative):null};
  }else{
   const run=crypto.randomUUID();
   if(doRank)live={touched:false,held:false,before:{focus,anchor,chosen}};
   stopProgress=watchSearch(run,doRank);
   // Fetch radial columns when the current view uses them.
   const needMetrics=!doRank||(key===statsKey()&&radialKey!==key&&
      (data.radial.includes(filter?.key)||data.radial.some(plots.uses)));
   const snapshot=data.deltas&&change===savedChange?{useSavedCenters:true}:{centers};
   out=await api('analysis',{...s,run,...snapshot,includeMetrics:needMetrics});
   while(live&&plotPressed)await plotPressed.done;
  }
  if(key!==(doRank?bankKey():statsKey()))throw new Error('Analysis settings changed. Please retry.');
  rememberUnavailable(s.kind,out.unavailable);
  updateImageWarnings();
  if(!doRank&&!out.metrics)throw new Error('The requested image measurements were unavailable.');
  if(out.metrics&&key===statsKey()&&positions===centerKey){
   plots.discardMeasurements();metricData=out.metrics;radialKey=key;
  }
  if(doRank){
   // This run always uses its starting examples. Any edits are saved for
   // the next search and refreshStats flags the completed ranking as stale.
   meta[scoreKey]=out.scores;scoreSettings=s;scoredCenters=positions;sortKey=scoreKey;direction=-1;
   scoreOptions();$('metric').value=scoreKey;
   completed=true;
   return !!live?.touched;
  }
 }finally{
  stopProgress?.();
  const failed=live?.scores&&!completed;
  if(failed&&!live.touched)({focus,anchor,chosen}=live.before);
  live=null;busy=false;
  if(failed){scoreOptions();await rebuild(true)}
  refreshStats();watchPreparation();
 }
}
const loadingColumns=new Map();
async function getMetric(key){
 if(!key||key===orderKey)return;
 if(data.radial.includes(key)){
  // Two axes, a filter and a sort can all request the same radial bank.
  // Wait for the same analysis and retry if centers changed during it.
  while(radialKey!==statsKey()){
   if(!radialLoad)radialLoad=analyze(false).finally(()=>{radialLoad=null});
   await radialLoad;
  }
  return;
 }
 if(meta[key]||key===scoreKey&&live?.scores)return;
 // Rapid changes can request the same metadata for sort, filter and axes
 // before its first reply. Share the transfer and keep newer geometry.
 if(!loadingColumns.has(key)){
  loadingColumns.set(key,api('column?key='+encodeURIComponent(key))
   .then(values=>{meta[key]??=values}).finally(()=>loadingColumns.delete(key)));
 }
 await loadingColumns.get(key);
}
function galleryColumn(key){
 if(!data.radial.includes(key))return meta[key];
 return plots.column(key)??(radialKey===statsKey()?metricData[key]:undefined);
}
function val(key,i){
 if(key===scoreKey&&live?.scores)return live.scores.get(i);
 return key===orderKey?i+1:galleryColumn(key)?.[i];
}
let galleryMask=null;
function queryRows(ids,plotOnly=false){
 const plot=plots.request(),range=plots.range,shown=relion?.filtered?relion.shown:null;
 const columns=new Map();
 for(const key of [filter?.key,ids||plotOnly?null:sortKey,shown?classKey:null,
                   plot?.kx,plot?.ky,range?.kx,range?.ky]){
  if(!key||key===orderKey||columns.has(key))continue;
  const col=ids&&key===scoreKey?Object.fromEntries(live.scores):
   galleryColumn(key);
  if(col)columns.set(key,col);
 }
 return galleryWorker.run({n,ids,plotOnly,plot,range,columns,tab,filter,orderKey,sortKey,direction,
  labels:tab!=='all'||filter?.cls?labels:null,classKey,shown,
  skip:filter?.hide?new Set(positive.concat(negative)):null});
}
function selection(a,b){
 if(b-a<10000)return new Set(rows.slice(a,b));
 const all=a===0&&b===rows.length;
 return new GallerySelection(all?rows:rows.slice(a,b),all?galleryMask:null,n);
}
function retainSelection(){
 if(galleryMask&&chosen instanceof GallerySelection)return chosen.retain(galleryMask);
 for(const i of chosen)if(rankAt[i]<0)chosen.delete(i);
}
function showHits(keep,automatic=true){
 const first=!live.shown;
 live.shown=true;
 // Only the first transition invalidates the full dataset's rank lookup.
 if(first)rankAt.fill(-1);else for(const i of rows)rankAt[i]=-1;
 const result=queryRows(live.ids);
 rows=result.rows;galleryMask=null;
 plots.present(result.sample);
 rows.forEach((i,j)=>rankAt[i]=j);
 if(!keep||!live.touched||(!automatic&&rankAt[focus]<0)){
  focus=anchor=rows[0]??focus;
  chosen=new Set(rows.slice(0,1));
 }else if(!automatic)retainSelection();
 if(first||!keep)scroll.scrollTop=0;
 if(first||!automatic){$('lo').value=1;live.rangeEdited=false}
 if(!live.rangeEdited)$('hi').value=Math.min(50,rows.length);
 $('empty').hidden=!!rows.length;
 refreshStats();reorder();inspect();
}
let rebuilding=false;
async function rebuild(keep=false){
 const stamp=++version,selectionAtStart=selectionVersion;
 rebuilding=true;plots.setPending();
 $('selectall').disabled=$('selectrange').disabled=true;
 try{
  await plots.prepare(stamp);
  if(stamp!==version)return;
  if(live?.scores)return showHits(keep,false);
  await updateRows(keep,{selectionAtStart});
 }finally{
  if(stamp===version){
   rebuilding=false;plots.setPending();
   $('selectall').disabled=$('selectrange').disabled=false;
  }
 }
}
async function updateRows(keep,{incremental=false,current=()=>true,selectionAtStart,reset=false}){
 const stamp=version,plotOnly=incremental&&!plots.range&&!galleryUsesMeasurements();
 const result=await queryRows(null,plotOnly);
 while(!incremental&&plotPressed&&stamp===version)await plotPressed.done;
 // A live ranking can replace an in-flight gallery rebuild without changing
 // the filter, as can a later progressive plot refresh.
 if(!result||stamp!==version||live?.scores||!current())return false;
 if(plotOnly){plots.present(result.sample,true);plots.sync();return true}
 const previousTop=incremental&&scroll.scrollTop>0?Math.floor(scroll.scrollTop*scrollScale/pitch):-1;
 const topRow=rows[previousTop*columns];
 rows=result.rows;rankAt=result.rank;galleryMask=result.mask;
 plots.present(result.sample,incremental);
 if(incremental){
  // Select matches is a snapshot. New arrivals may join the gallery but
  // must never silently join a user's selection or a bulk decision.
  if(reset){
   retainSelection();
   if(rankAt[focus]<0)focus=anchor=chosen[Symbol.iterator]().next().value??rows[0]??focus;
  }
  if(rankAt[topRow]>=0){
   const shift=Math.floor(rankAt[topRow]/columns)-previousTop;
   scroll.scrollTop+=shift*pitch/scrollScale;
  }
  if($('hi').value==='0'&&rows.length)$('hi').value=Math.min(50,rows.length);
 }else if(selectionAtStart!==selectionVersion){
  // A new click on the old gallery wins over the default focus reset.
  // Never transfer a decision target to an unrelated row after filtering.
  keep=true;retainSelection();
  if(rankAt[focus]<0)focus=anchor=(chosen.size?chosen[Symbol.iterator]().next().value:rows[0])??focus;
 }else if(!keep||rankAt[focus]<0){
  const prev=focus;focus=rows[0]??prev;anchor=focus;chosen=new Set(rows.slice(0,1));scroll.scrollTop=0;
 }else retainSelection();
 if(!incremental){$('lo').value=1;$('hi').value=Math.min(50,rows.length)}
 $('empty').hidden=!!rows.length;
 $('sort').value=sortKey;
 refreshStats();
 if(offline){invalidate();if(keep)reveal(focus)}
 else reorder(keep&&!incremental);
 if(!incremental||galleryUsesMeasurements())inspect();
 return true;
}
function clearFilter(){
 filter=null;$('min').value=$('max').value=$('classfilter').value='';$('skipmarks').checked=false;
}
function dropScore(){
 delete meta[scoreKey];scoreSettings=null;
 if(filter?.key===scoreKey)clearFilter();
 if(sortKey===scoreKey){sortKey=orderKey;direction=1}
 scoreOptions();
}
function valueRange(){
 const low=$('min').value===''?null:+$('min').value,high=$('max').value===''?null:+$('max').value;
 if(low!=null&&high!=null&&low>high)throw new Error('Minimum exceeds maximum.');
 filter={key:low!=null||high!=null?$('metric').value:null,low,high,cls:+$('classfilter').value,hide:$('skipmarks').checked};
 if(!filter.cls&&!filter.hide&&!filter.key)filter=null;
}
// Cache values belong to one browser tab and one reviewed dataset. Limit both
// total bytes and the number of retained objects (including tiny images).
function createImageCache(byteLimit,entryLimit){
 const entries=new Map();
 let bytes=0;
 function remove(key,expected){
  const item=entries.get(key);
  if(!item||expected!==undefined&&item.value!==expected)return;
  entries.delete(key);bytes-=item.size;
 }
 function get(key){
  const item=entries.get(key);
  if(!item)return;
  entries.delete(key);entries.set(key,item);
  return item.value;
 }
 function put(key,value,size){
  remove(key);
  if(size>byteLimit)return;
  entries.set(key,{value,size});bytes+=size;
  while(bytes>byteLimit||entries.size>entryLimit)remove(entries.keys().next().value);
 }
 return {get,put,remove,get bytes(){return bytes},get size(){return entries.size}};
}

const cache=createImageCache(192*1024*1024,96);
const thumbnails=!offline&&data.tileBatch?createThumbnailLoader(data.tileBatch,data.token):null;
const displayPreview=createDisplayPreview(canvas,offline,drawField,commitTones);
function plane(i){
 const {lp,contrast}=displayPreview.settings;
 const kind=view(),key=kind+'/'+i+(offline?'':'/'+lp+'/'+contrast);
 const cached=cache.get(key);
 if(cached)return cached;
 const img=new Image();
 img.src=offline?data.planes[kind][i]:'field?'+new URLSearchParams({i,kind,lp,contrast});
 const item=img.decode().then(()=>{
  if(cache.get(key)===item)cache.put(key,item,img.naturalWidth*img.naturalHeight*4);
  return img;
 }).catch(()=>{cache.remove(key,item);throw new Error('Could not load micrograph '+(i+1))});
 cache.put(key,item,0);
 return item;
}
function displayFilter(f,pixelsPerÅ){
 if(!offline)return 'none';
 const blur=(+$('lp').value)*pixelsPerÅ*0.18739;
 return 'contrast('+$('contrast').value+')'+(blur>0?' blur('+blur.toFixed(2)+'px)':'');
}
function thumbnailSpec(i,scale=+$('scale').value){
 const settings={kind:view(),scale,...displayPreview.settings};
 const params=new URLSearchParams({i,...settings}),item=[i];
 if(centers[i]||alignment!==data.alignment){
  const [x,y]=position(i);params.set('x',x);params.set('y',y);item.push(x,y);
 }
 return {key:'tile?'+params,settings,group:JSON.stringify(settings),item};
}
function thumbnail(box,i,scale){
 const spec=thumbnailSpec(i,scale),marker=create('span',undefined,'pendingCrop');
 const key=[spec.settings.kind,scale,...spec.item].join('/');
 const surface=displayPreview.prepare(box,key);
 box.replaceChildren(marker);
 if(surface)box.append(surface);
 function failed(){
  displayPreview.prepare(box,null);
  const small=box.matches('.film button,.examplethumb');
  const notice=create('span',small?'!':'Unavailable','missingCrop');
  notice.title='Particle '+(i+1)+' · Image unavailable';
  box.replaceChildren(notice);
  queueTileProgress();
 }
 function show(blob){
  if(marker.parentNode!==box)return;
  if(thumbnails&&!blob){failed();return}
  const img=new Image(),url=blob?URL.createObjectURL(blob):spec.key;
  img.alt='Particle '+(i+1);img.draggable=false;img.dataset.scale=scale;
  img.dataset.tileUrl=new URL(spec.key,location.href).href;
  // Only the compressed Blob remains in the LRU. Object URLs exist for
  // the duration of an individual image load, including detached tiles.
  img.onload=()=>{
   img.onload=img.onerror=null;
   if(blob)URL.revokeObjectURL(url);
   if(img.parentNode===box)displayPreview.loaded(box,key,img,scale*data.diameter,spec.settings);
   queueTileProgress();
  };
  img.onerror=()=>{
   img.onload=img.onerror=null;
   if(blob){URL.revokeObjectURL(url);thumbnails.cache.remove(spec.key,blob)}
   if(img.parentNode===box)failed();
  };
  img.src=url;marker.replaceWith(img);
 }
 if(thumbnails)thumbnails.request(spec,{marker,show,urgent:box.id==='magnify'||box.classList.contains('examplethumb')});
 else show(null);
}
function crop(box,i,scale=+$('scale').value){
 if(!offline)return thumbnail(box,i,scale);
 box.replaceChildren();
 const f=data.fields[i],im=data.images[f];
 const c=create('canvas'),size=180;c.width=c.height=size;box.append(c);
 plane(f).then(img=>{
  if(!c.isConnected)return;
  const width=scale*data.diameter/im.psize_A,[x,y]=data.xy[i];
  const dx=img.width/im.shape[1],dy=img.height/im.shape[0],factor=size/width;
  const pen=c.getContext('2d');pen.imageSmoothingQuality='high';
  pen.filter=displayFilter(f,factor/im.psize_A);
  pen.drawImage(img,(x+.5-width/2)*dx,(y+.5-width/2)*dy,width*dx,width*dy,0,0,size,size);
 }).catch(()=>box.textContent='Image unavailable');
}
function tile(i){
 const t=create('button',undefined,'tile'),photo=create('div',undefined,'photo'),caption=create('div',undefined,'caption');
 crop(photo,i);
 t.append(photo,caption,create('div',undefined,'badge'));t.dataset.row=i;
 t.onclick=e=>{
  if(e.detail)scroll.focus({preventScroll:true});
  choose(i,e.shiftKey,e.metaKey||e.ctrlKey);
 };
 t.ondblclick=()=>{zoom=3;centerField()};
 t.title='Particle '+(i+1)+' · Micrograph '+(data.fields[i]+1);
 t.setAttribute('aria-label','Particle '+(i+1));
 return t;
}
function caption(t,i){
 const l=labels[i],current=chosen.has(i);
 t.classList.toggle('focus',focus===i);t.classList.toggle('chosen',current);t.setAttribute('aria-pressed',String(current));
 const badges=t.children[2];badges.replaceChildren();
 if(relion){
  colorBox(t,i);
  const id=relion.values[i];
  badges.append(create('span',id==null?'C?':'C'+id,'tag relionTag'));
  t.title='Particle '+(i+1)+' · Micrograph '+(data.fields[i]+1)+' · RELION class '+(id??'missing');
 }
 if(l)badges.append(create('span',l<0?'×':l===1?'✓':classes[l-2],'tag '+(l>0?'yes':'no')));
 if(positive.includes(i))badges.append(create('span','+','tag seed'));
 if(negative.includes(i))badges.append(create('span','−','tag counter'));
 const key=live?.scores?scoreKey:sortKey;
 t.children[1].replaceChildren(create('span','#'+(i+1)),create('b',key===orderKey?'M'+(data.fields[i]+1):fmt(key,val(key,i))));
}
function reorder(follow=false){
 // Move the existing buttons with their particles. Reusing a rank's old
 // button would point clicks at a different row and refetch its crop.
 const next=new Map();
 for(const tile of tiles.values()){
  const rank=rankAt[+tile.dataset.row];
  if(rank<0)tile.remove();else next.set(rank,tile);
 }
 tiles=next;layout(follow);
}
function invalidate(){
 tiles.clear();$('tiles').replaceChildren();layout();
}
// Browsers cap the layout height of an element. Compress the scroll range
// only, leaving virtual rows and their thumbnails at full size.
const maxGridHeight=16000000;
let scrollScale=1,scrollLimit=0;
function layout(follow=false){
 const grid=$('tiles'),width=grid.clientWidth;
 columns=Math.max(1,Math.floor((width+gap)/(+$('size').value+gap)));
 side=(width-(columns-1)*gap)/columns;pitch=side+22+gap;
 const height=Math.max(0,Math.ceil(rows.length/columns)*pitch-gap);
 grid.style.height=px(Math.min(height,maxGridHeight));
 // Prevent a buffered row extending the scrollbar near the bottom.
 grid.style.overflow=height>maxGridHeight?'clip':'';
 const limit=height>maxGridHeight?Math.max(1,scroll.scrollHeight-scroll.clientHeight):0;
 // Keep the same fraction visible when the range readout wraps or a panel opens.
 if(limit&&scrollLimit&&limit!==scrollLimit)scroll.scrollTop*=limit/scrollLimit;
 scrollScale=limit?1+(height-grid.offsetHeight)/limit:1;
 scrollLimit=limit;
 // Jump to a selected particle before requesting any newly visible crops.
 if(follow===true)reveal(focus);else paint(true);
}
let tileFrame=0;
function tileLoading(tile){
 const child=tile.querySelector('.photo').firstElementChild;
 return child&&(child.classList.contains('pendingCrop')||child.complete===false);
}
function tilesLoading(){
 for(const tile of tiles.values())if(tileLoading(tile))return true;
 return false;
}
function queueTileProgress(){
 if(offline||tileFrame)return;
 tileFrame=requestAnimationFrame(()=>{
  tileFrame=0;
  let pending=0;
  for(const tile of tiles.values())if(tileLoading(tile))pending++;
  $('tileLoad').hidden=!pending;
  if(pending){
   $('tileBar').max=tiles.size;$('tileBar').value=tiles.size-pending;
   $('tileCount').textContent='Crops '+(tiles.size-pending)+' / '+tiles.size;
  }
 });
}
function paint(update=false){
 const physicalY=scroll.scrollTop;
 // Rounding and elastic scrolling can push scrollTop past the reported limit.
 const y=scrollLimit?Math.max(0,Math.min(physicalY,scrollLimit))*scrollScale:physicalY,shiftY=y-physicalY;
 const top=Math.max(0,Math.floor((y-12)/pitch)*columns),bottom=Math.min(rows.length,Math.ceil((y+scroll.clientHeight)/pitch)*columns);
 const a=Math.max(0,top-columns), b=Math.min(bottom+columns,rows.length);
 for(const [j,t] of tiles)if(j<a||j>=b){t.remove();tiles.delete(j)}
 let prev=null;
 for(let j=a;j<b;j++){
  let t=tiles.get(j);
  const rowTop=px(Math.floor(j/columns)*pitch-shiftY);
  const i=rows[j];
  if(!t){t=tile(i);tiles.set(j,t)}
  else if(!update){
   if(scrollScale!==1)t.style.top=rowTop;
   prev=t;continue;
  }
  const before=prev?prev.nextSibling:$('tiles').firstChild;
  if(before!==t)$('tiles').insertBefore(t,before);
  prev=t;
  Object.assign(t.style,{left:px((j%columns)*(side+gap)),top:rowTop,width:px(side),height:px(pitch-gap)});
  caption(t,i);
 }
 $('rangeinfo').textContent=rows.length?num(top+1)+'–'+num(bottom)+' of '+num(rows.length):'0 shown';
 thumbnails?.viewport(rows,top,bottom,a,b,columns,thumbnailSpec);
 displayPreview.update();
 queueTileProgress();
}
scroll.onscroll=()=>{if(!frame)frame=requestAnimationFrame(()=>{frame=0;paint()})};
function reveal(i){
 const j=rankAt[i];
 // A dim marker can select a neighbor outside the current gallery filter.
 if(j<0){paint(true);return}
 const y=Math.floor(j/columns)*pitch,current=scroll.scrollTop*scrollScale;
 if(y<current)scroll.scrollTop=scrollScale===1?y:Math.floor(y/scrollScale);
 else if(y+pitch+16>current+scroll.clientHeight){
  const target=y+pitch+16-scroll.clientHeight;
  scroll.scrollTop=scrollScale===1?target:Math.ceil(target/scrollScale);
 }
 paint(true);
}
function choose(i,range=false,toggle=false){
 if(i==null)return;
 keepSelection();
 if(range&&rankAt[anchor]>=0&&rankAt[i]>=0){
  const a=rankAt[anchor],b=rankAt[i];
  chosen=selection(Math.min(a,b),Math.max(a,b)+1);
 }else{
  anchor=i;
  if(toggle){if(chosen.has(i))chosen.delete(i);else chosen.add(i)}
  else chosen=new Set([i]);
 }
 focus=i;reveal(i);refreshStats();inspect();
}
function chooseRange(a,b){
 if(rebuilding)return;
 if(!Number.isInteger(a)||!Number.isInteger(b)||a<1||b<a||b>rows.length)return say('Choose ranks between 1 and '+num(rows.length)+'.');
 keepSelection();
 chosen=selection(a-1,b);focus=anchor=rows[a-1];reveal(focus);refreshStats();inspect();
}
function transform(){
 const f=data.images[data.fields[focus]],w=canvas.clientWidth,h=canvas.clientHeight;
 const factor=Math.min(w/f.shape[1],h/f.shape[0])*zoom,wi=f.shape[1]*factor,he=f.shape[0]*factor;
 offset[0]=Math.max(-wi/2,Math.min(wi/2,offset[0]));offset[1]=Math.max(-he/2,Math.min(he/2,offset[1]));
 return {factor,wi,he,x:(w-wi)/2+offset[0],y:(h-he)/2+offset[1]};
}
function point(i,t){
 const [x,y]=drag?.row===i&&drag.preview?drag.preview:position(i);
 return [t.x+(x+.5)*t.factor,t.y+(y+.5)*t.factor];
}
function drawField(){
 if(!fieldState)return;
 const img=displayPreview.fieldImage()||fieldState.img;
 if(!img){
  ctx.clearRect(0,0,canvas.width,canvas.height);$('fieldhint').hidden=false;
  return;
 }
 const {f}=fieldState,t=transform(),s=data.images[f],ratio=Math.min(2,devicePixelRatio||1);
 const w=canvas.clientWidth,h=canvas.clientHeight;
 if(!w||!h)return;
 const width=Math.floor(w*ratio),height=Math.floor(h*ratio);
 if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height}
 ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,width,height);ctx.scale(ratio,ratio);
 ctx.save();
 ctx.filter=displayFilter(f,t.factor/s.psize_A);
 ctx.drawImage(img,t.x,t.y,t.wi,t.he);ctx.filter='none';
 if(markers){
  const radius=Math.max(4,diameter()*t.factor/(2*s.psize_A));
  const ordered=overlays.primaryVisible()?byField[f].filter(i=>i!==focus):[];
  if(overlays.primaryVisible())ordered.push(focus);
  for(const i of ordered){
   if(!classShown(i))continue;
   const [x,y]=point(i,t),l=labels[i],selected=i===focus||chosen.has(i)||i===drag?.row;
   const color=particleColor(i);
   ctx.globalAlpha=selected?1:rankAt[i]<0?.25:.83;
   if(color&&selected){
    ctx.beginPath();ctx.arc(x,y,radius+3,0,Math.PI*2);
    ctx.lineWidth=3;ctx.strokeStyle='#08111ecc';ctx.stroke();
    ctx.lineWidth=1.5;ctx.strokeStyle=theme.yellow;ctx.stroke();
   }
   ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);
   ctx.lineWidth=selected||color?4:2;ctx.strokeStyle='#08111e90';ctx.stroke();
   ctx.lineWidth=selected?2.4:color?2:1.1;ctx.strokeStyle=color||(selected?theme.yellow:l>0?theme.green:l<0?theme.red:'white');
   ctx.stroke();
   if(l<0||i===focus||l>0){
    if(color)ctx.strokeStyle=l<0?theme.red:l>0?theme.green:theme.yellow;
    ctx.beginPath();
    if(l<0){const d=radius*.48;ctx.moveTo(x-d,y-d);ctx.lineTo(x+d,y+d);ctx.moveTo(x-d,y+d);ctx.lineTo(x+d,y-d)}
    else if(l>0){ctx.moveTo(x-4,y);ctx.lineTo(x-1,y+3);ctx.lineTo(x+5,y-4)}
    else{ctx.moveTo(x-3,y);ctx.lineTo(x+3,y);ctx.moveTo(x,y-3);ctx.lineTo(x,y+3)}
    ctx.stroke();
   }
  }
  ctx.globalAlpha=1;
  overlays.draw(ctx,t,f,radius);
 }
 const unit=t.factor/s.psize_A,bar=[1,2,5,10,20,50,100,200,500,1000,2000,5000].filter(x=>x*unit<=w*.24).pop()||1;
 ctx.fillStyle='#08111ed9';ctx.fillRect(6,h-27,bar*unit+14,22);ctx.fillStyle='white';ctx.font='10px sans-serif';
 ctx.fillText(bar+' Å',12,h-14);ctx.fillRect(12,h-11,bar*unit,2);
 ctx.restore();
}
let fieldFrame=0;
function queueField(){
 if(!fieldFrame)fieldFrame=requestAnimationFrame(()=>{fieldFrame=0;drawField()});
}
function centerField(defer=false){
 offset=[0,0];const t=transform(),p=point(focus,t);
 if(zoom>1)offset=[canvas.clientWidth/2-p[0],canvas.clientHeight/2-p[1]];
 if(defer)queueField();else drawField();
}
function setZoom(factor){zoom=Math.max(1,Math.min(10,zoom*factor));centerField(true)}
function classPosterior(p){
 if(!Number.isFinite(p)||p<0||p>1)return '';
 if(p>0&&p<.001)return '<0.1%';
 if(p<1&&p>.999)return '>99.9%';
 return +(100*p).toFixed(1)+'%';
}
function compareClass(i,scale,reference,name,posterior,endpoint){
 const pair=create('div');pair.id='classCompare';
 function panel(caption){
  const figure=create('figure'),box=create('div',undefined,'examplethumb');
  figure.append(box,create('figcaption',caption));pair.append(figure);return box;
 }
 const particle=panel('Particle #'+(i+1)+' · '+visibleType(view()));
 panel(name+(posterior?' · Posterior '+posterior:'')).append(reference.cloneNode());
 const source=[endpoint,Math.round(scale*data.diameter)+' Å across','Rotated into the particle frame'].filter(Boolean);
 dialog('Assigned 2D class',pair,create('p',source.join(' · ')));
 crop(particle,i,scale);
}
// Only the focused particle needs a reference. Changes in image source or
// contrast affect the crop, but leave the class average in the same frame.
const inspectClass=(()=>{
 const button=$('class2d'),preview=$('classPreview'),caption=$('classCaption'),prob=$('classProbability');
 const recent=createImageCache(8*1024*1024,128);
 let current;
 return function(i){
  if(!data.class2D||offline)return;
  const show=$('showClass2d').checked;
  button.hidden=!show;$('inspect').classList.toggle('withClass',show);
  $('cropCaption').textContent=visibleType(view());
  const [x,y]=position(i),scale=+$('scale').value,key=[i,scale,x,y].join('/');
  if(show&&current?.key===key)return;
  clearTimeout(current?.timer);current?.controller.abort();
  current=null;prob.hidden=!show;prob.lastElementChild.textContent='';preview.replaceChildren();
  button.disabled=true;button.onclick=null;button.classList.remove('retry');
  button.removeAttribute('aria-label');
  if(!show)return;
  const request=current={key,controller:new AbortController()};
  caption.textContent='2D class';preview.textContent='Loading…';button.title='Assigned 2D class';
  async function load(result){
   try{
    result??=await api('class2d',{i,scale,x,y},request.controller.signal);
    if(request!==current)return;
    if(!result.image){
     preview.textContent='No match';button.title=result.reason||'No 2D class assignment';return;
    }
    const img=new Image(),name='2D class'+(Number.isInteger(result.classId)?' '+result.classId:'');
    img.alt='Assigned '+name;img.src=result.image;
    await img.decode();
    if(request!==current)return;
    recent.put(key,result,result.image.length*2);
    const posterior=classPosterior(result.probability);
    prob.lastElementChild.textContent=posterior;
    preview.replaceChildren(img);caption.textContent=name;
    button.disabled=false;button.title='Compare particle #'+(i+1)+' with its assigned '+name;
    button.setAttribute('aria-label',button.title);
    button.onclick=()=>compareClass(i,scale,img,name,posterior,result.endpoint);
   }catch(e){
    if(request!==current)return;
    preview.textContent='Retry';button.disabled=false;button.classList.add('retry');
    button.title=e.message||'Could not load class average';
    button.onclick=()=>{current=null;inspectClass(i)};
   }
  }
  const cached=recent.get(key);
  if(cached)load(cached);else request.timer=setTimeout(load,90);
 };
})();
function inspect(){
 const i=focus,f=data.fields[i],im=data.images[f],l=labels[i];
 $('filename').textContent=im.name;$('filename').title=im.name+' · '+im.uid;
 $('fieldcount').textContent='M'+(f+1)+' · '+(relion?.filtered?byField[f].filter(classShown).length+'/':'')+byField[f].length+' picks';
 overlays.sync(f);
 const {lp,contrast}=displayPreview.settings;
 const magnify=$('magnify'),cropKey=[i,view(),$('scale').value,lp,contrast,centers[i],alignment].join('/');
 if(magnify.dataset.key!==cropKey){magnify.dataset.key=cropKey;crop(magnify,i)}
 inspectClass(i);
 const info=$('details'),status=l<0?'Rejected':l===0?'Undecided':l===1?'Accepted':classes[l-2];
 info.replaceChildren(create('strong','Particle #'+(i+1)+'  ·  '+status));
 if(relion){
  $('inspect').hidden=!classShown(i);
  colorBox(magnify,i);
  const tag=pair('RELION class',String(relion.values[i]??'Missing'));
  tag.lastChild.style.color=particleColor(i)||'';
  info.append(tag);
 }
 if(rankAt[i]<0)info.append(create('span',live?.scores?'  (outside live hits)':'  (filtered)'));
 info.title='ID '+data.uids[i];
 if(data.recenter){
  const moved=centers[i];
  $('resetcenter').hidden=!moved;
  const shift=moved?Math.hypot(moved[0]-data.xy[i][0],moved[1]-data.xy[i][1])*im.psize_A:0;
  $('centerhint').textContent=moved?'Moved '+shift.toFixed(1)+' Å':'Click crop or drag a pick to recenter';
 }
 const keys=new Set([live?.scores?scoreKey:sortKey,scoreKey,'Nearest neighbor (Å)','Reference species','defocus_A','Picks on field']);
 for(const key of keys){
  const v=val(key,i);
  if(key!==orderKey&&(!relion||key!==classKey)&&info.childElementCount<5&&
     (v!=null||v===null&&(key===scoreKey||data.radial.includes(key))))
   info.append(pair(key==='defocus_A'?'Defocus (Å)':key,fmt(key,v)));
 }
 // Set the viewport when selection changes, independently of image loading.
 // Switching sources, adjusting contrast and editing marks keep the same pan.
 const recenter=fieldState?.f!==f||(zoom>1&&fieldState.i!==i);
 const params=lp+'/'+contrast;
 if(fieldState?.f===f&&fieldState.kind===view()&&fieldState.params===params){
  fieldState.i=i;
  if(recenter)centerField();else drawField();return;
 }
 const st=fieldState={i,f,kind:view(),params},key=st.kind+'/'+f;
 const surface=displayPreview.prepare(canvas,key);
 if(recenter)centerField();
 $('fieldhint').textContent='Loading…';$('fieldhint').hidden=!!surface;
 if(surface)drawField();else ctx.clearRect(0,0,canvas.width,canvas.height);
 plane(f).then(img=>{
  if(fieldState!==st)return;
  st.img=img;displayPreview.loaded(canvas,key,img,im.shape[1]*im.psize_A,{lp,contrast});
  $('fieldhint').hidden=true;drawField();
 }).catch(()=>{
  if(fieldState!==st)return;
  displayPreview.prepare(canvas,null);ctx.clearRect(0,0,canvas.width,canvas.height);
  st.failed=true;showFieldProblem(st);
 });
}
function movePick(i,xy){
 if(!data.recenter)return;
 if(xy&&!insideField(i,xy)){drawField();return say('Keep the center inside the micrograph.')}
 const [x,y]=position(i);
 if(xy&&Math.hypot(xy[0]-x,xy[1]-y)<1e-6)return;
 keepSelection();
 commit({row:i,before:centers[i]||null,after:xy});
}
if(data.recenter){
 $('centeredit').hidden=false;
 $('magnify').classList.add('editable');
 $('magnify').title='Click the new particle center';
 canvas.title='Drag a pick to recenter it. Drag the background to pan.';
 on('resetcenter',()=>movePick(focus,null));
 on('magnify',e=>{
  const img=$('magnify').querySelector('img');
  if(!img?.naturalWidth||e.target!==img)return;
  const rect=img.getBoundingClientRect(),[x,y]=position(focus);
  const width=+img.dataset.scale*data.diameter/data.images[data.fields[focus]].psize_A;
  movePick(focus,[x+((e.clientX-rect.left)/rect.width-.5)*width,
                  y+((e.clientY-rect.top)/rect.height-.5)*width]);
 });
}
function hitPick(e,t){
 if(!markers||!overlays.primaryVisible()||!fieldState?.img)return null;
 const f=fieldState.f;let best=null,d=Math.max(7,diameter()*t.factor/(2*data.images[f].psize_A));
 for(const i of byField[f]){
  if(!classShown(i))continue;
  const [x,y]=point(i,t),dist=Math.hypot(x-e.offsetX,y-e.offsetY);
  if(dist<d||dist===d&&i===focus){d=dist;best=i}
 }
 return best;
}
canvas.onpointerdown=e=>{
 if(!e.isPrimary||e.button!==0)return;
 const t=transform(),hit=hitPick(e,t),row=data.recenter?hit:null;
 drag={x:e.clientX,y:e.clientY,id:e.pointerId,field:fieldState?.f,offset:[...offset],
       hit,row,xy:row===null?null:position(row),factor:t.factor};
 canvas.setPointerCapture(e.pointerId);
};
function dragTo(e){
 const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
 if(!drag.moved&&Math.hypot(dx,dy)<=4)return;
 drag.moved=true;
 if(drag.row===null)offset=[drag.offset[0]+dx,drag.offset[1]+dy];
 else drag.preview=[drag.xy[0]+dx/drag.factor,drag.xy[1]+dy/drag.factor];
 queueField();
}
canvas.onpointermove=e=>{
 if(!drag){
  canvas.style.cursor=data.recenter&&hitPick(e,transform())!==null?'move':'grab';
 }else if(e.pointerId===drag.id)dragTo(e);
};
function cancelDrag(){
 if(!drag)return;
 offset=drag.offset;drag=null;drawField();
}
canvas.onpointercancel=canvas.onlostpointercapture=cancelDrag;
canvas.onpointerup=e=>{
 if(!drag||drag.id!==e.pointerId)return;
 if(fieldState?.f!==drag.field)return cancelDrag();
 dragTo(e);
 const {hit,row,preview,moved}=drag;drag=null;
 if(moved){if(row!==null)movePick(row,preview);return}
 if(hit!==null){
  choose(hit,e.shiftKey,e.ctrlKey||e.metaKey);
  if(rankAt[hit]<0)say('This neighbor is outside the filter. Its crop is shown below the field.');
 }
};
canvas.onwheel=e=>{e.preventDefault();if(!drag)setZoom(e.deltaY>0?.8:1.25)};
on('zoomin',()=>setZoom(1.6));on('zoomout',()=>setZoom(1/1.6));on('fit',()=>{zoom=1;centerField()});
on('markers',()=>{markers=!markers;refreshStats();drawField()});
function films(){
 for(const [id,list] of [['pos',positive],['neg',negative]]){
  const film=$(id);film.replaceChildren();$('n'+id).textContent=list.length;
  for(const i of list){
   const el=create('button');el.dataset.particle=i;el.title='Remove #'+(i+1);
   el.onclick=()=>mark([i],0);film.append(el);crop(el,i);
  }
 }
}
function stateMarks(){return {positive:[...positive],negative:[...negative]}}
function edit(record,back=false){
 if(record.row!==undefined){
  const i=record.row,xy=back?record.before:record.after;
  if(xy)centers[i]=xy;else delete centers[i];
  if(synced)dirtyCenters.add(i);
  centerKey=JSON.stringify(centers);radialKey='';
  const tile=tiles.get(rankAt[i]);
  if(tile)crop(tile.querySelector('.photo'),i);
  for(const el of document.querySelectorAll('.film [data-particle="'+i+'"]'))crop(el,i);
  queueSave();
  if(fieldState?.f===data.fields[i])fieldState.i=i;
  choose(i);
  if(!busy&&usesRadial())rebuild(true);
  return;
 }
 if(record.ids){
  record.ids.forEach((i,j)=>{
   labels[i]=back?record.old[j]:record.value;
   if(synced)dirtyRows.add(i);
  });
 }else{
  const s=back?record.before:record.after;
  positive=s.positive;negative=s.negative;films();
 }
 queueSave();
 if(tab!=='all'||filter?.cls||filter?.hide)rebuild(true);
 else{refreshStats();paint(true);inspect()}
}
function commit(record){
 undo.push(record);redo=[];
 if(undo.length>60)undo.shift();
 edit(record);
}
function historyStep(back){
 const from=back?undo:redo,to=back?redo:undo;if(!from.length)return;
 const r=from.pop();to.push(r);edit(r,back);
}
function mark(ids,type){
 const added=ids===chosen||ids instanceof Set?ids:new Set(ids);if(!added.size)return;
 keepSelection();
 const after={positive:positive.filter(i=>!added.has(i)),negative:negative.filter(i=>!added.has(i))};
 if(type&&after.positive.length+after.negative.length+added.size>64)return say('Use up to 64 examples and counterexamples total.');
 if(type===1)after.positive.push(...added);if(type===-1)after.negative.push(...added);
 commit({before:stateMarks(),after});
}
function decide(value){
 const ids=Array.from(chosen);
 if(!ids.length)return;
 keepSelection();
 function apply(protect){
  const selected=ids.filter(i=>labels[i]!==value&&(!protect||!labels[i]));
  if(!selected.length)return say('No decisions to change.');
  commit({ids:Int32Array.from(selected),old:Int16Array.from(selected,i=>labels[i]),value});
  if(ids.length===1&&tab==='all'&&!filter?.cls&&rankAt[focus]>=0&&rankAt[focus]+1<rows.length)choose(rows[rankAt[focus]+1]);
  if(ids.length>1)say('Changed '+num(selected.length)+' particles. Undo is available.');
 }
 if(ids.length===1){apply(false);return}
 const reviewed=ids.filter(i=>labels[i]!==0).length;
 const sample=create('div',undefined,'sample'),random=ids.slice();
 for(let j=0;j<Math.min(12,ids.length);j++){
  const k=j+Math.floor(Math.random()*(ids.length-j));[random[j],random[k]]=[random[k],random[j]];
  const block=create('div',undefined,'examplethumb');sample.append(block);crop(block,random[j]);
 }
 const protect=create('input');protect.type='checkbox';protect.checked=value!==0;protect.disabled=!value;
 const line=create('label');line.append(protect,'Preserve existing decisions ('+num(reviewed)+')');
 const heading=value<0?'Reject':value===0?'Mark undecided':value===1?'Accept':'Assign '+classes[value-2];
 dialog(heading+' · '+num(ids.length)+' selected',create('p','Random sample from this selection'),sample,line);
 line.hidden=!reviewed||!value;
 action('Cancel',closeDialog);
 const btn=action('',()=>{closeDialog();apply(protect.checked)},true);
 (protect.onchange=()=>{const changed=ids.filter(i=>labels[i]!==value&&(!protect.checked||!labels[i])).length;
  btn.textContent='Apply to '+num(changed);btn.disabled=!changed})();
}
function newClass(){
 const input=create('input');input.placeholder='e.g. Full';input.maxLength=32;
 dialog('New accepted class',create('p','Use letters, digits and underscores. Assigning a class accepts the selected particles.'),input);
 const go=action('Create and assign',()=>{
  const text=input.value.trim();
  if(!/^[A-Za-z][A-Za-z0-9_]{0,31}$/.test(text)||classes.some(t=>t.toLowerCase()===text.toLowerCase())||classes.length>=120){
   input.setCustomValidity('Choose a unique name beginning with a letter.');input.reportValidity();return;
  }
  classes.push(text);closeDialog();classOptions();queueSave();decide(classes.length+1);
 },true);
 input.oninput=()=>input.setCustomValidity('');
 input.onkeydown=e=>{if(e.key==='Enter')go.click()};input.focus();
}
function switchView(kind,temporary=false){
 imageAdjustments.set(view(),{contrast:$('contrast').value,lp:$('lp').value});
 source=kind;flip=temporary;
 updateImageWarnings();
 const next=imageAdjustments.get(view());
 $('contrast').value=next?.contrast??$('contrast').defaultValue;
 setLowpass(+(next?.lp??0));
 renderDisplay();
}
function setLowpass(value){
 const slider=$('lowpass'),select=$('lp');
 const text=value?value+' Å':'Off';
 const custom=select.querySelector('[data-custom]');
 if(custom&&+custom.value!==value)custom.remove();
 select.value=String(value);
 if(!select.value){
  const option=new Option(text,value,false,true);
  option.dataset.custom='';select.add(option);
 }
 slider.value=value||slider.min;
 slider.setAttribute('aria-valuetext',text);
}
function updateContrast(){
 const text=(+$('contrast').value).toFixed(1)+'×';
 $('contrastValue').textContent=text;
 $('contrast').setAttribute('aria-valuetext',text);
}
function highlightSource(){
 const kind=view();
 for(const button of document.querySelectorAll('[data-kind]')){
  const active=button.dataset.kind===kind;
  button.classList.toggle('active',active);
  button.setAttribute('aria-pressed',String(active));
 }
 $('displayKind').textContent=visibleType(kind);
 $('displayKind').hidden=data.sources.length<2;
 updateContrast();
}
function renderDisplay(){
 displayPreview.reset();setLowpass(+$('lp').value);
 highlightSource();invalidate();refreshStats();inspect();films();
}
function commitTones(){
 if(offline){renderDisplay();return}
 // Keep the preview attached to its own crop until the exact image decodes.
 for(const tile of tiles.values())crop(tile.querySelector('.photo'),+tile.dataset.row);
 for(const button of document.querySelectorAll('.film button'))crop(button,+button.dataset.particle);
 inspect();paint();
}
function download(text,name,type){
 const a=create('a'),url=URL.createObjectURL(new Blob([text],{type}));a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
}
async function downloadStar(ids){
 const response=await fetch('star',postRequest('star',{token:data.token,rows:ids}));
 if(!response.ok)throw new Error((await response.json()).error||'Could not export particles.');
 download(await response.blob(),data.starName+'_selected.star','text/plain');
}
async function csv(includeMeasurements){
 await writing;
 // Fetch the selected measurement bank independently of the last search.
 if(includeMeasurements&&data.radial.length&&radialKey!==statsKey()){
  await getMetric(data.radial[0]);
  // Export can finish a partial bank while the dialog holds its redraw.
  // Refresh the visible order and range without growing the selection.
  if(usesRadial()&&!rebuilding&&!live)await updateRows(true,{incremental:true});
 }
 const q=x=>'"'+String(typeof x==='number'&&!Number.isFinite(x)?'':x??'').replaceAll('"','""')+'"';
 const order=new Set([sortKey,...Object.keys(meta)]);order.delete(orderKey);
 if(data.partialClasses)order.delete(classKey);
 if(!scoresCurrent())order.delete(scoreKey);
 if(includeMeasurements&&radialKey===statsKey())for(const key of Object.keys(metricData))order.add(key);
 else for(const key of data.radial)order.delete(key);
 const keys=[...order],columns=keys.map(galleryColumn);
 const shifts=Object.keys(centers).length?['review_dx_A','review_dy_A']:[];
 // A complete review with measurements can exceed the browser's maximum
 // string length. Encode bounded batches and let Blob concatenate the bytes.
 const parts=[['source_row',(data.connected||data.livePreview)?'particle_uid':'preview_key','micrograph_uid','decision','class','example',...shifts,...keys].map(q).join(',')];
 const lines=[];
 for(let i=0;i<n;i++){
  const im=data.images[data.fields[i]],delta=shifts.map((_,j)=>centers[i]?(centers[i][j]-launchXY[i][j])*im.psize_A:0);
  lines.push([i+1,data.uids[i],im.uid,labels[i]>0?'accepted':labels[i]<0?'rejected':'undecided',
   classes[labels[i]-2]||'',positive.includes(i)?'positive':negative.includes(i)?'negative':'',...delta,...columns.map(column=>column?.[i])].map(q).join(','));
  if(lines.length===8192||i===n-1){
   parts.push(new Blob(['\n',lines.join('\n')]));
   lines.length=0;
  }
 }
 download(new Blob(parts),'particle_decisions.csv','text/csv');
}
// One bit per source row, independent of sort order and any active filters.
function selectedMask(){
 const packed=chosen instanceof GallerySelection;
 const bytes=packed?chosen.bits.slice():new Uint8Array(Math.ceil(n/8));
 for(const i of packed?chosen.extra:chosen)bytes[i>>>3]|=1<<(i&7);
 let text='';
 for(let i=0;i<bytes.length;i+=16384)text+=String.fromCharCode(...bytes.subarray(i,i+16384));
 return btoa(text);
}
function exportScope(){
 const limited=data.limitedFields!=null,fields=data.limitedFields??data.images.length;
 const box=create('div',undefined,'jobScope'+(limited?' limited':''));
 box.append(create('strong',(limited?'Limited':'Full')+' review · '+num(fields)+' micrograph'+(fields===1?'':'s')+' · '+num(n)+' particle'+(n===1?'':'s')));
 if(limited)box.append(create('div','All other micrographs and their particles are excluded.'));
 box.append(create('div',data.name,'quiet'));
 return box;
}
const originalRows='Outputs keep the original particle coordinates and metadata.';
function jobEditor(counts){
 $('body').append($('jobControls').content.cloneNode(true));
 const workspace=$('jobWorkspace'),preview=$('previewJob'),note=$('jobNote'),errorBox=$('jobError');
 const groups=$('jobGroups'),selection=$('jobSelected'),extra=$('jobClasses');
 extra.append(...classes.map((name,i)=>pair('↳ Accepted / '+name,num(counts[i+3]))));
 let selected=false,pending=false,generation=0;
 function valid(){
  preview.disabled=pending||(selected&&!chosen.size)||!workspace.value.trim();
 }
 function update(){
  generation++;errorBox.textContent='';
  selection.textContent='Selected particles ('+num(chosen.size)+')';
  for(const button of [groups,selection]){
   const active=button===(selected?selection:groups);
   button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));
  }
  extra.hidden=selected||!classes.length;
  const total=selected?[0,0,0]:counts;
  if(selected)for(const i of chosen)total[labels[i]<0?1:labels[i]>0?0:2]++;
  $('jobCounts').replaceChildren(...['Accepted','Rejected','Undecided'].map((k,i)=>pair(k,num(total[i]))));
  note.textContent=selected?(chosen.size?'Export selected particles and their matching micrographs, regardless of decision.':'Select particles in the gallery or use Select matches in Plots.'):
   'Export every decision group with its matching micrographs. Unreviewed particles go to undecided. Filters and selection do not limit these groups.';
  valid();
 }
 groups.onclick=()=>{selected=false;update()};
 selection.onclick=()=>{selected=true;update()};
 workspace.oninput=()=>{generation++;errorBox.textContent='';valid()};
 workspace.onkeydown=e=>{if(e.key==='Enter'&&!e.repeat)preview.click()};
 let displayed=selectedMask();
 checkExport=()=>{
  const next=selectedMask();
  if(next!==displayed){displayed=next;update()}
 };
 update();
 preview.onclick=async()=>{
  const target=workspace.value.trim(),request=generation,mask=selected?displayed:undefined;
  const active=()=>request===generation&&$('dialog').open&&workspace.isConnected;
  pending=true;valid();preview.textContent='Checking…';errorBox.textContent='';
  try{
   if(!/^[Ww]?[1-9][0-9]*$/.test(target))throw new Error('Enter a workspace such as W1.');
   queueSave();const saved=change;await writing;
   if(!active())return;
   if(saved!==change||saved!==savedChange)throw new Error('Save your review before publishing.');
   const plan=await api('prepare',{workspace:target,selection:mask});
   if(!active())return;
   if(selected&&(plan.counts.selected!==chosen.size||Object.keys(plan.counts).length!==1))
    throw new Error('The preview does not match your selection. Reload before exporting.');
   confirmJob(plan,mask,saved);
  }catch(e){if(active())errorBox.textContent=e.message}
  finally{pending=false;preview.textContent='Preview job';valid()}
 };
}
function outputCounts({counts,micrographs}){
 const box=create('div',undefined,'outputCounts'),table=create('table');
 const header=table.createTHead().insertRow(),body=table.createTBody();
 for(const title of ['Particles','Matching micrographs']){
  const cell=create('th',title);cell.scope='col';header.append(cell);
 }
 for(const [name,count] of Object.entries(counts)){
  const fields=micrographs?.[name];
  if(!Number.isInteger(fields)||fields<0||fields>Math.min(count,data.images.length)||(!fields&&count))
   throw new Error('The preview is missing matching micrograph counts. Reload before exporting.');
  const row=body.insertRow();
  row.insertCell().append(pair(name,num(count)));
  row.insertCell().append(pair('micrographs_'+name,num(fields)));
 }
 box.append(table);
 return box;
}
function confirmJob(plan,mask,saved){
 const selected=mask!==undefined;
 const outputs=outputCounts(plan);
 const warning=create('div',undefined,'jobWarning');warning.setAttribute('role','alert');
 dialog('Create External job in '+plan.workspace+'?',exportScope(),
  create('h3',selected?'Selected particles':'Reviewed groups'),outputs,
  create('p',selected?'Only the selected rows will be exported, including any rejected or undecided picks. Your decisions stay unchanged.':
    'Unreviewed particles in this review go to undecided.'+(classes.length?' Each review class is also included in accepted.':'')),
  create('p','Each micrograph appears once per matching output. '+originalRows),
  create('p','The job log will show sample crops beside their marked micrographs.'),warning);
 action('Back',()=>{
  exportDialog();$('jobWorkspace').value=plan.workspace;
  $(selected?'jobSelected':'jobGroups').click();
 });
 const run=action('Create job',async()=>{
  if(!current())return;
  checkExport=null;run.disabled=true;$('actions').replaceChildren(create('span','Publishing and verifying outputs…'));
  $('close').hidden=true;$('dialog').oncancel=e=>e.preventDefault();
  try{const r=await api('publish',{ticket:plan.ticket});
   dialog('Export verified',create('p','CryoSPARC '+r.job+' in '+plan.workspace+' is complete.'));action('Done',closeDialog,true)}
  catch(e){dialog('Check the workspace',create('p',e.message),create('p','Check for an existing job before trying again.'))}
  finally{$('close').hidden=false;$('dialog').oncancel=null}
 },true);
 function current(){
  if(saved!==change||saved!==savedChange||(selected&&mask!==selectedMask())){
   run.disabled=true;warning.textContent='Review or selection changed. Go back and preview this job again.';
  }
  return !run.disabled&&run.isConnected&&$('dialog').open;
 }
 checkExport=current;current();
}
function exportDialog(){
 const doc=documentState(), counts=[0,0,0,...classes.map(()=>0)];
 for(const v of labels){counts[v<0?1:v>0?0:2]++;if(v>1)counts[v+1]++}
 if(data.connected){
  dialog('Export review',exportScope());
  jobEditor(counts);
 }else dialog('Export review',data.livePreview?exportScope():create('p',data.name+'  ·  '+num(n)+' particles'),
   ...['Accepted','Rejected','Undecided',...classes.map(t=>'↳ Accepted / '+t)].map((t,i)=>pair(t,num(counts[i]))));
 if(Object.keys(centers).length)$('body').append(create('p','Session JSON saves your new centers. CSV includes X and Y shifts in Å from the initial review positions. '+(data.starName?'STAR':'CryoSPARC')+' subsets retain their original coordinates.'));
 if(scoreSettings&&!scoresCurrent())$('body').append(create('p','Previous scores are omitted because centers, examples or settings changed. Run Find similar again to include scores.'));
 const input=create('input');input.type='file';input.accept='.json';input.hidden=true;
 input.onchange=async()=>{
  if(!input.files[0])return;
  const file=JSON.parse(await input.files[0].text());
  if(!file?.doc||file.version!==1||!Array.isArray(file.particle_ids)||file.particle_ids.length!==n||
     file.particle_ids.some((id,i)=>id!==data.uids[i]))throw new Error('Choose a Session JSON for these particles in source order.');
  if(!confirm('Replace the current review with the decisions and examples in this file?'))return;
  restore(file.doc);analysisSettingsChanged();radialKey='';undo=[];redo=[];plots.reset();setShownClasses(relion?.all);dropScore();clearFilter();tab='all';classOptions();films();invalidate();queueSave();closeDialog();await rebuild();
 };
 $('body').append(input);
 const measure=create('input');measure.type='checkbox';measure.checked=radialKey===statsKey()||
   (prepStatsKey===statsKey()&&statsReady)||
   (statsKey()===bankKey()&&(scoresCurrent()||prepKey===bankKey()&&$('prepBar').value===n));
 if(data.radial.length){
  const line=create('label');line.className='exportMetrics';
  line.append(measure,'Include image measurements in CSV');
  $('body').append(line,create('p','Uses '+visibleType(doc.statsKind)+' at '+doc.diameter+' Å. Computing new measurements may take time on large datasets. Scores and measurements from unavailable images stay blank.'));
 }
 action('Load session',()=>input.click());
 const saveCsv=action('Decisions CSV',async()=>{
  saveCsv.disabled=true;
  try{await csv(measure.checked)}finally{saveCsv.disabled=false}
 });
 action('Session JSON',()=>download(JSON.stringify({doc,source:data.name,endpoints:data.endpoints,scoreSettings:scoresCurrent()?scoreSettings:null,scores:scoresCurrent()?meta[scoreKey]:undefined,
    particle_ids:data.uids,version:1}),'particle_review.json','application/json'),!data.connected&&!data.starName);
 if(data.starName){
  const ids=Array.from(chosen);
  $('body').append(pair('Selected for STAR',num(ids.length)),create('p','The download keeps the selected rows in source order, including their original coordinates, image references and optics. To export a range, use Select matches in Plots first.'));
  const button=action('Selected STAR',async()=>{
   button.disabled=true;
   try{await downloadStar(ids)}finally{button.disabled=false}
  },true);
  button.id='starSelected';button.disabled=!ids.length;
  return;
 }
 if(!data.connected){
  $('body').append(create('p',data.livePreview?'This CryoSPARC review is read only. Relaunch without --read-only to enable job export.':'Local preview. These decisions stay outside CryoSPARC. Open the original particle job in connected mode to publish its UID-matched subsets.'));
 }
}
function help(){
 dialog('Review shortcuts',...[
  ['Select / extend / add to selection','Click / Shift / ⌘ or Ctrl'],
  ['Move between tiles','Arrow keys'],['Select all filtered particles','⌘/Ctrl + A'],
  ['Accept / reject / undecided','A / X / U'],['Example / counterexample','P / N'],
  ['Refresh similarity','Enter'],['Hold to compare image sources','Space'],
  ['Toggle markers','H'],['Zoom to particle','Double-click tile'],
  ['Undo / redo','⌘/Ctrl + Z / Shift + Z']
 ].map(a=>pair(...a)),create('p','Use examples of the feature you want to find, including junk. Counterexamples teach the search what to avoid. Neither action changes a decision.'),
 create('p','Similarity and Statistics choose their micrographs independently. Both use crops 1.5 times the analysis diameter. Display controls only change how you see the images. Radial contrasts are in background standard deviations.'));
 const details=create('details');
 details.append(create('summary','How to read particle measurements'));
 for(const [key,text] of metricHints){
  if(!data.radial.includes(key)&&!data.keys.includes(key))continue;
  const line=create('p');line.append(create('strong',key+' '),text);details.append(line);
 }
 $('body').append(details);
 $('body').append(create('p','In Plots, drag across histogram bars or click the first bar and Shift-click the last to filter the gallery. In X–Y scatter, drag a box to filter or click a point to inspect a particle. Select matches selects the filtered rows. Pearson r describes all finite pairs before the plot range is applied.'));
 if(relion)$('body').append(create('p','Classes filters the imported RELION classes. Shift-click to isolate one, then click to add others. The colors identify the source class. Assign class changes your review decision and leaves the source class intact.'));
 if(data.overlay)$('body').append(create('p','Centers switches the primary crops and scoring between stored and aligned coordinates. Manual centers stay fixed. Overlays adds read-only picks on shared micrographs. Each set has its own shift selector. Only primary particles can be edited or exported.'));
 if(data.recenter)$('body').append(create('p','Click the new center in the enlarged crop, or drag a pick on the micrograph. Drag the background to pan. Esc cancels a drag. Undo restores the previous center. Each move updates the descriptor. Run Find similar to refresh an existing ranking.'));
 if(meta['Reference species'])$('body').append(create('p','Reference diameters include TPP2 500 Å, icosahedral 250 Å, octahedral 150 Å. The saved species labels are available for checking results and are excluded from the similarity calculation.'));
 action('Done',closeDialog,true);
}
function exampleDialog(){
 dialog('Try a sample search',create('p','Load five examples and ten simulated counterexamples from the first teaching split. The gallery will show only particles from separate micrographs. Your curation decisions stay unchanged.'),
  create('p','Each search uses the original image for scoring. Check the reference species below the micrograph to see which particles matched.'));
 for(const [key,preset] of Object.entries(data.presets)){
  const species=['vault','tpp2','ico','oct'].indexOf(key);
  action(names[species]+' · '+preset.diameter+' Å',async()=>{
   closeDialog();
   if(busy)return say('Wait until the current ranking finishes.');
   tab='all';plots.reset();clearFilter();dropScore();
   $('diameter').value=preset.diameter;$('source').value='raw';$('feedback').checked=true;
   $('scale').value=Math.max(.8,Math.min(3,Math.round(15*preset.diameter/data.diameter)/10));
   commit({before:stateMarks(),after:{positive:preset.positive,negative:preset.negative}});
   await getMetric('Reference species');
   await analyze(true);
   $('metric').value='Teaching field';$('min').value=$('max').value='0';valueRange();
   await rebuild();
  },key==='tpp2');
 }
}
on('examples',exampleDialog);
on('help',help);on('export',exportDialog);
on('display',()=>{$('displays').hidden=!$('displays').hidden;$('display').classList.toggle('active',!$('displays').hidden);$('display').setAttribute('aria-expanded',String(!$('displays').hidden))});
on('filter',()=>{$('filters').hidden=!$('filters').hidden;$('filter').setAttribute('aria-expanded',String(!$('filters').hidden));refreshStats()});
on('apply',()=>{
 if(!$('min').reportValidity()||!$('max').reportValidity())return;
 if(busy&&data.radial.includes($('metric').value)&&!plots.available())
  return say('These measurements will be available after scoring.');
 valueRange();return rebuild();
});
on('clearfilter',()=>{clearFilter();return rebuild()});
on('allagain',()=>{tab='all';plots.reset();setShownClasses(relion?.all);clearFilter();return rebuild()});
on('clearresult',()=>{plots.reset();setShownClasses(relion?.all);clearFilter();dropScore();tab='all';return rebuild(true)});
on('selectall',()=>chooseRange(1,rows.length));on('selectrange',()=>chooseRange(+$('lo').value,+$('hi').value));
for(const id of ['lo','hi'])$(id).oninput=()=>{if(live)live.rangeEdited=true};
on('deselect',()=>{keepSelection();chosen.clear();refreshStats();paint(true);drawField()});
on('direction',()=>{direction*=-1;return rebuild()});
$('sort').onchange=()=>{sortKey=$('sort').value;direction=sortKey===orderKey?1:-1;if(!filter)$('metric').value=sortKey;return rebuild()};
document.querySelectorAll('[data-tab]').forEach(t=>t.onclick=()=>{tab=t.dataset.tab;return rebuild()});
document.querySelectorAll('[data-kind]').forEach(b=>{
 b.hidden=!data.sources.includes(b.dataset.kind);b.onclick=()=>switchView(b.dataset.kind);
});
$('size').oninput=()=>{layout();reveal(focus)};
$('scale').oninput=updateCropWidth;
$('scale').onchange=renderDisplay;
for(const control of [$('contrast'),$('lowpass')]){
 let dragging=false;
 control.onpointerdown=()=>{dragging=true};
 control.onpointercancel=control.onpointerup=control.onlostpointercapture=()=>{
  dragging=false;if(displayPreview.editing)displayPreview.input(true);
 };
 control.onchange=control.oninput=e=>{
  if(control.id==='contrast')updateContrast();
  else setLowpass(control.value===control.min?0:+control.value);
  displayPreview.input(!dragging||e.type==='change');
 };
}
$('lp').onchange=()=>{
 setLowpass(+$('lp').value);displayPreview.input(false);displayPreview.finish();
};
on('resetview',()=>{$('size').value=128;$('scale').value=1.5;$('lp').value=0;$('contrast').value=1;$('showClass2d').checked=true;renderDisplay()});
on('positive',()=>mark(chosen,1));on('negative',()=>mark(chosen,-1));
on('resetmarks',()=>{if(positive.length+negative.length)mark(positive.concat(negative),0);dropScore();return rebuild(true)});
on('rank',async()=>{
 const oldField=$('metric').value;
 const keep=await analyze(true);
 $('metric').value=filter?(filter.key||oldField):scoreKey;
 await rebuild(keep);
});
on('accept',()=>decide(1));on('reject',()=>decide(-1));on('unset',()=>decide(0));
on('undo',()=>historyStep(true));on('redo',()=>historyStep(false));
$('assign').onchange=()=>{const choice=$('assign').value;$('assign').value='';if(choice==='new')newClass();else if(choice)decide(+choice)};
function stopFlip(){if(flip)switchView(source)}
window.addEventListener('blur',stopFlip);window.addEventListener('keyup',e=>{if(e.code==='Space')stopFlip()});
window.addEventListener('keydown',e=>{
 if(switching||!ready)return;
 if(e.key==='Escape'&&plots.cancel())return;
 if(e.defaultPrevented||e.isComposing||e.altKey||$('dialog').open||e.target.matches('input,select,textarea'))return;
 if(e.target.closest('button,a,summary')&&['Enter',' '].includes(e.key))return;
 if(drag){if(e.key==='Escape')cancelDrag();return}
 const key=e.key.toLowerCase(),command=e.ctrlKey||e.metaKey;
 if(command){
  if(key==='z'){e.preventDefault();historyStep(!e.shiftKey)}
  if(key==='a'){e.preventDefault();chooseRange(1,rows.length)}
  return;
 }
 if(e.code==='Space'&&data.sources.length>1){e.preventDefault();if(!flip)switchView(source,true);return}
 const step={arrowleft:-1,arrowright:1,arrowup:-columns,arrowdown:columns}[key];
 if(step){e.preventDefault();choose(rows[Math.max(0,Math.min(rows.length-1,rankAt[focus]+step))],e.shiftKey);return}
 const shortcut={a:'accept',x:'reject',u:'unset',p:'positive',n:'negative',h:'markers','?':'help',enter:'rank',escape:'deselect'}[key];
 if(shortcut&&!e.repeat){e.preventDefault();$(shortcut).click()}
});
function setInactive(value){
 for(const el of document.querySelectorAll('main,header,footer'))el.inert=value;
}
async function start(){
 setInactive(true);
 if(data.deferred){
  $('dataset').textContent='Loading '+num(n)+' particles…';
  $('saved').textContent='Opening review';
  const boot=await api('bootstrap',{});
  if(boot.uids.length!==n||boot.xy.length!==n||boot.fields.length!==n)throw new Error('Incomplete review. Reload this page.');
  Object.assign(data,boot);Object.assign(meta,boot.metrics);
  revision=boot.revision;launchXY=data.xy;
 }
 data.fields.forEach((field,i)=>byField[field].push(i));
 $('examples').hidden=!Object.keys(data.presets||{}).length;
 $('dataset').textContent=data.name;$('dataset').title=data.name;
 $('openReviews').hidden=!data.chooser;
 if(data.chooser==='/choose')$('openReviews').href='/choose';
 $('mode').textContent=data.starName?'RELION · STAR':data.connected||data.livePreview?
   'CryoSPARC'+(data.limitedFields!=null?' · limited':'')+(data.livePreview?' · read only':''):'Local preview';
 $('saved').textContent=offline?'Browser session':'Saved';
 const imageOptions=data.sources.map(k=>[k,visibleType(k)]);
 setOptions('source',imageOptions,data.initialKind||source);
 setOptions('statsSource',imageOptions,data.initialStats||'raw');
 setOptions('lp',[[0,'Off'],...[15,20,25,30,40,50,75,100,150,200].filter(x=>x>=data.low[0]&&x<=data.low[1]).map(x=>[x,x+' Å'])]);
 $('lowpass').min=Math.ceil(data.low[0])-1;$('lowpass').max=Math.floor(data.low[1]);setLowpass(0);
 const d=create(offline?'select':'input');d.id='diameter';d.setAttribute('aria-label','Scoring diameter in angstroms');
 $('diameterbox').append(d);
 if(offline)setOptions('diameter',data.diameters.slice().sort((a,b)=>a-b),data.diameter);
 else{d.type='number';d.value=data.diameter;d.min=data.diameter*.1;d.max=data.diameter*3;d.step='any'}
 if(offline){
  try{
   const saved=localStorage.getItem(storage)??localStorage.getItem('curator.v1.'+data.identity);
   restore(JSON.parse(saved));
  }catch{say('Could not restore this review. You can load a session JSON from Export.')}
 }else restore(data.doc);
 for(const kind of data.sources)rememberUnavailable(kind,data.unavailable?.[kind]);
 updateImageWarnings();
 savedCenters=centerKey;
 $('classOption').hidden=offline||!data.class2D;
 $('showClass2d').onchange=inspect;
 if(data.positionModes?.length){
  setOptions('positions',data.positionModes.map(key=>[key,modeNames[key]]),alignment);
  $('positionsPanel').hidden=false;$('positions').onchange=switchPositions;
 }
 for(const id of ['source','statsSource','diameter','feedback'])$(id).onchange=async()=>{
  if(!validD(+d.value)){d.value=data.diameter;say('Choose a diameter from '+d.min+' to '+d.max+' Å.')}
  analysisSettingsChanged();
  queueSave();refreshStats();drawField();
  if((id==='statsSource'||id==='diameter')&&usesRadial())await rebuild(true);
 };
 if(data.workers){
  $('workers').value=data.workers;$('workers').hidden=false;
  $('workers').onchange=changeWorkers;
 }
 scoreOptions();classOptions();watchPreparation();
 await setupRelionClasses();
 if(!offline){
  const initial=['Nearest neighbor (Å)',countKey,'Reference species'].filter(k=>data.keys.includes(k));
  await Promise.all(initial.map(getMetric));
 }
 highlightSource();films();await rebuild();
 ready=true;setInactive(false);
 new ResizeObserver(layout).observe(scroll);
 new ResizeObserver(drawField).observe($('viewport'));
 if(location.hash==='#plots')$('plots').click();
 if(data.overlay&&data.initialOverlays?.length){
  $('overlays').click();
  for(const job of data.initialOverlays){
   $('overlayJob').value=job;await $('overlayAdd').onclick();
  }
 }
}
start().catch(e=>{
 if(!ready){
  $('saved').textContent='Review unavailable';
  $('dataset').textContent=e.message+' Reload to retry.';
 }
 error(e);
});
