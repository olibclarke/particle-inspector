'use strict';
// The plot sees the gallery's current population before its own range filter.
// Keep row numbers all the way through so re-sorting never changes identity.
function createPlots(){
 const ramp=[theme['active-line'],theme.cyan,theme.amber].map(hex=>
  hex.slice(1).match(/../g).map(s=>parseInt(s,16)));
 const panel=$('plotPanel'),chart=$('plotCanvas'),overlay=$('plotOverlay'),tip=$('plotTip');
 const inputs=['plotXMin','plotXMax','plotYMin','plotYMax'].map($);
 const p={xy:false,x:null,y:null,frame:null,range:null};
 const visible=()=>!panel.hidden, axes=()=>[$('plotX').value,...(p.xy?[$('plotY').value]:[])];
 const clamp=(v,low,high)=>Math.min(high,Math.max(low,v));
 const numeric=(key,i)=>{
  const v=val(key,i);
  return typeof v==='boolean'?Number(v):v;
 };
 const nice=(v,digits=5)=>Number.isFinite(v)?String(+v.toPrecision(digits)):'—';
 function axisLabel(axis,value,digits=7){
  // Keep nearby values distinguishable even when the column has a large offset.
  const span=axis.max-axis.min;
  if(!span)return String(value);
  const extra=Math.ceil(Math.log10(Math.abs(value)/span))+3;
  return nice(value,clamp(extra,digits,17));
 }
 const pxAt=(axis,value,a,b)=>a+(value-axis.lo)/(axis.hi-axis.lo)*(b-a);
 const valueAt=(axis,fraction)=>axis.lo+fraction*(axis.hi-axis.lo);
 const mapX=v=>pxAt(p.x,v,p.frame.left,p.frame.right);
 const mapY=v=>pxAt(p.y,v,p.frame.bottom,p.frame.top);
 let sample=null,gesture=null,hover=null,drawPending=0,pending=false,edited=false,partial=null;
 const current=s=>s&&s.key===statsKey()&&s.centers===centerKey;
 const isReady=k=>k===orderKey||(k===scoreKey&&live?.scores)||
  (data.radial.includes(k)?radialKey===statsKey()&&!!metricData[k]||current(partial):!!meta[k]);
 p.uses=key=>visible()&&axes().includes(key)||p.range?.kx===key||p.range?.ky===key;
 p.options=keys=>{
  const x=$('plotX').value,y=$('plotY').value;
  const fallback=keys.includes('defocus_A')?'defocus_A':keys.find(k=>k!==orderKey)||orderKey;
  const first=keys.includes(x)?x:fallback;
  const second=keys.includes(y)?y:['Nearest neighbor (Å)','alignments3D/shift_A',...keys].find(k=>k!==first&&keys.includes(k));
  if((p.range||edited)&&(first!==x||p.xy&&second!==y))p.reset();
  setOptions('plotX',keys,first);
  setOptions('plotY',keys,second);
 };
 // Plots, gallery sorting and filters share one growing set of columns.
 // An empty slot is pending. A server null is a measured, missing value.
 p.discardMeasurements=()=>{clearTimeout(partial?.timer);partial=null};
 p.available=()=>radialKey===statsKey()?n:current(partial)?partial.count:0;
 p.measurementNote=()=>{
  if(!current(partial)||partial.count===n)return '';
  if(partial.failure)return partial.failure;
  return num(n-partial.count)+' pending · '+visibleType($('statsSource').value)+
   (partial.paused?' · Resume to continue':'');
 };
 function measurementColumns(){
  const result=Object.create(null);
  for(const key of data.radial)result[key]=new Array(n);
  return result;
 }
 function finish(s){
  if(s.count!==n)return;
  metricData=s.values;radialKey=s.key;p.discardMeasurements();
 }
 function readBatch(s){
  if(s.reading)return s.reading;
  const snapshot=change===savedChange&&centerKey!=='{}'?{}:{centers};
  s.reading=api('measurements',{kind:$('statsSource').value,diameter:diameter(),alignment,
   start:s.count,limit:s.count?131072:16384,...snapshot}).then(batch=>{
    if(s!==partial||!current(s))return;
    if(batch.start!==s.count){
     if(batch.start!==0)throw new Error('Unexpected measurement offset.');
     s.values=measurementColumns();s.count=0;s.changed=s.reset=true;
    }
    for(const key of data.radial){
     const values=s.values[key],chunk=batch.metrics[key];
     galleryWorker.invalidate(key);
     for(let j=0;j<batch.rows.length;j++)values[batch.rows[j]]=chunk[j];
    }
    s.count+=batch.rows.length;s.available=batch.done;
    if(batch.rows.length||s.failure||s.paused===undefined&&batch.paused)s.changed=true;
    s.paused??=batch.paused;
    s.failure='';
   }).finally(()=>{s.reading=null});
  return s.reading;
 }
 function schedule(s,delay=0){
  clearTimeout(s.timer);
  if(s===partial&&(s.probe||s.changed||s.count<s.available))
   s.timer=setTimeout(()=>p.advance(s.available),delay);
 }
 // Load a small first batch for immediate interaction, then use larger bounded
 // reads. While catching up, coalesce redraws without sleeping between requests.
 p.advance=async (done,foreground=false,paused)=>{
  const s=partial;
  if(!current(s)||!usesRadial()||document.hidden)return;
  if(paused!==undefined&&paused!==s.paused){
   s.paused=paused;
   if(galleryUsesMeasurements())refreshStats();
  }
  if(s.errors>=3)return;
  s.available=Math.max(done,s.available);
  // Another tab's explicit calculation can publish new checkpoints while
  // the background counter remains at the point it yielded the cache.
  if(foreground&&s.count<n&&performance.now()-(s.probed??-Infinity)>2000)s.probe=true;
  if(s.reading||s.updating)return;
  const held=()=>!ready||busy||switching||rebuilding||gesture||drag||plotPressed||$('dialog').open;
  if(held()){schedule(s,200);return}
  s.updating=true;
  try{
   if(s.probe||s.count<s.available){
    s.probe=false;s.probed=performance.now();
    await readBatch(s);
   }
   if(s!==partial||!current(s)||!usesRadial())return;
   if(s.changed&&!held()&&(s.count===s.available||performance.now()-(s.painted??0)>=350)){
    if(await updateRows(true,{incremental:true,reset:s.reset,current:()=>s===partial&&current(s)&&!held()})){
     s.changed=s.reset=false;s.painted=performance.now();finish(s);
    }
   }
   s.errors=0;
   schedule(s,held()?200:0);
  }catch(e){
   if(s===partial&&current(s)){
    s.errors=(s.errors||0)+1;
    s.failure=s.errors<3?'Measurement update failed · Retrying…':
     'Measurement update failed · '+(e.message||'Reload the review.');
    if(visible()&&axes().some(k=>data.radial.includes(k)))$('plotStats').textContent=s.failure;
    if(galleryUsesMeasurements())refreshStats();
    s.probe=true;
    if(s.errors<3)schedule(s,2000);
   }
  }finally{s.updating=false}
 };
 p.prepare=async stamp=>{
  if(partial&&(!current(partial)||radialKey===statsKey()))p.discardMeasurements();
  const keys=new Set([sortKey,filter?.key,p.range?.kx,p.range?.ky,...(visible()?axes():[])]);
  const metadata=[...keys].filter(k=>k&&!data.radial.includes(k)&&!isReady(k));
  const measurement=[...keys].find(k=>data.radial.includes(k));
  if(measurement&&radialKey!==statsKey()&&data.precompute&&!offline){
   // Render metadata immediately, even before the first measurement reply.
   const s=partial??={key:statsKey(),centers:centerKey,values:measurementColumns(),count:0,available:0,probe:true};
   if(s.errors>=3)s.errors=0;
   if(!s.updating)schedule(s);
  }
  await Promise.all(metadata.map(getMetric));
  if(stamp===version&&measurement&&radialKey!==statsKey()&&!live&&(!data.precompute||offline))
   await getMetric(measurement);
 };
 p.column=key=>current(partial)?partial.values[key]:undefined;
 p.request=()=>{
  const [kx,ky]=axes();
  if(!visible()||!isReady(kx)||ky&&!isReady(ky))return null;
  return {kx,ky,bins:+$('plotBins').value,growing:!!partial&&(data.radial.includes(kx)||data.radial.includes(ky)),
   width:Math.max(64,chart.clientWidth-64),height:Math.max(32,chart.clientHeight-32)};
 };
 p.present=(result,incremental=false)=>{
  if(!result||!visible())return;
  sample=result;
  const {size,waiting,total,kx,ky,r,identical}=sample,both=!!ky;
  p.x=sample.axisX??null;p.y=sample.axisY??null;
  // Live updates retain the numeric anchor even if the axis grows. A manual
  // change to the binning starts a fresh selection.
  const anchor=p.range?.anchor;
  if(!incremental&&anchor&&(!p.x||anchor.bins!==p.x.bins||anchor.lo!==p.x.lo||anchor.hi!==p.x.hi))
   delete p.range.anchor;
  const stats=[num(size)+(both?' pairs':' plotted')];
  if(waiting)stats.push(num(waiting)+' pending');
  if(data.radial.includes(kx)||data.radial.includes(ky))
   stats.push(visibleType($('statsSource').value)+' · '+diameter()+' Å');
  if(size+waiting<total)stats.push(num(total-size-waiting)+' missing');
  if(both){
   stats.push('Pearson r '+(Number.isFinite(r)?(Math.abs(r)<.0005?0:r).toFixed(3):'—'));
   if(size>0&&identical)stats.push('Identical values');
  }
  if((kx===scoreKey||ky===scoreKey)&&!live?.scores&&!scoresCurrent())stats.push('Previous scores');
  $('plotStats').textContent=stats.join('  ·  ');
  pending=false;gesture=null;if(!incremental)hover=null;tip.hidden=true;
  draw();
 };
 function interval(lo,hi,open=false){
  if(lo===-Infinity&&hi===Infinity)return 'any finite value';
  if(lo===hi)return String(lo);
  if(lo===-Infinity)return (open?'< ':'≤ ')+hi;
  if(hi===Infinity)return '≥ '+lo;
  const compact=nice(lo,7)!==nice(hi,7);
  return (compact?nice(lo,7):lo)+(open?' to < ':' to ')+(compact?nice(hi,7):hi);
 }
 p.summary=()=>{
  const r=p.range;
  if(!r)return '';
  return r.kx+' '+interval(r.x0,r.x1,r.open)+(r.ky?' · '+r.ky+' '+interval(r.y0,r.y1):'');
 };
 function setup(el,w,h){
  const ratio=Math.min(2,window.devicePixelRatio||1);
  el.width=Math.round(w*ratio);el.height=Math.round(h*ratio);
  const c=el.getContext('2d');
  c.scale(ratio,ratio);c.font='11px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';
  return c;
 }
 function ticks(axis,steps){
  if(axis.min===axis.max)return [axis.min];
  const step=(axis.hi-axis.lo)/steps,unit=10**Math.floor(Math.log10(step));
  const spacing=[1,2,2.5,5,10].find(t=>t*unit>=step)*unit;
  const gap=axis.discrete?Math.max(1,Math.ceil(spacing)):spacing;
  const first=Math.ceil(axis.lo/gap),result=[];
  for(let k=0;k<=steps+1;k++){
   const tick=(first+k)*gap;
   if(!Number.isFinite(tick)||tick>axis.hi)break;
   result.push(tick);
  }
  return result;
 }
 function draw(){
  if(!visible())return;
  const w=chart.clientWidth,h=chart.clientHeight;
  if(w<110||h<45){p.frame=null;return}
  const c=setup(chart,w,h);
  setup(overlay,w,h);
  if(!sample||!sample.size){
   $('plotFocus').textContent='';
   p.frame=null;c.fillStyle=theme.muted;c.textAlign='center';
   const waiting=sample?.waiting||data.radial.includes(filter?.key)&&p.measurementNote();
   c.fillText(pending?'Loading values…':waiting?'Waiting for measurements…':
    sample?'No finite values in this group':'Could not load values',w/2,h/2);
   controls();return;
  }
  const top=10,bottom=h-22,right=w-22;
  const peak=p.xy?0:Math.max(...p.x.counts);
  const yt=p.xy?ticks(p.y,4):[...new Set([0,Math.round(peak/2),peak])];
  const yLabel=v=>p.xy?axisLabel(p.y,v,5):String(v);
  const left=Math.min(w*.45,Math.max(38,...yt.map(v=>c.measureText(yLabel(v)).width+12)));
  p.frame={left,right,top,bottom};
  const width=right-left,height=bottom-top;
  c.fillStyle=theme.input;c.fillRect(left,top,width,height);
  c.fillStyle=theme.muted;c.textAlign='right';c.textBaseline='middle';
  for(const v of yt){
   const y=p.xy?mapY(v):bottom-height*v/peak;
   c.fillText(yLabel(v),left-7,y,left-9);
   c.fillStyle=theme.line;c.fillRect(left,Math.round(y),width,1);c.fillStyle=theme.muted;
  }
  c.textAlign='center';
  let lastEdge=-Infinity;
  for(const v of ticks(p.x,Math.max(2,Math.floor(width/80)))){
   const x=mapX(v),label=axisLabel(p.x,v,6),half=c.measureText(label).width/2;
   const at=clamp(x,half,w-half);
   if(at-half<lastEdge+6)continue;
   c.fillText(label,at,bottom+13);lastEdge=at+half;
   if(p.xy){c.fillStyle=theme.inset;c.fillRect(Math.round(x),top,1,height);c.fillStyle=theme.muted}
  }
  if(p.xy)scatter(c);
  else{
   const bw=width/p.x.bins,bar=Math.min(65,Math.max(1,bw-Math.min(2,bw*.14)));
   const classBars=relion?.colored&&sample.kx===classKey&&p.x.discrete;
   p.x.counts.forEach((count,j)=>{
    if(count){
     c.fillStyle=classBars?relion.colors.get(p.x.min+j):theme.accent;
     const bh=Math.max(1,height*count/peak);
     c.fillRect(left+(j+.5)*bw-bar/2,bottom-bh,bar,bh);
    }
   });
  }
  controls();paintOverlay();
 }
 function scatter(c){
  const {w,h,counts:grid,peak}=sample.grid;
  const {left,top,right,bottom}=p.frame;
  const dx=(right-left)/w,dy=(bottom-top)/h;
  const palette=[];
  for(let j=0;j<64;j++){
   const t=j/63;
   const a=t<.6?ramp[0]:ramp[1],b=t<.6?ramp[1]:ramp[2];
   const u=t<.6?t/.6:(t-.6)/.4;
   palette.push('rgb('+a.map((v,i)=>Math.round(v+(b[i]-v)*u)).join(',')+')');
  }
  for(let j=0;j<grid.length;j++){
   if(!grid[j])continue;
   c.fillStyle=palette[peak===1?36:Math.round(63*Math.log(grid[j])/Math.log(peak))];
   const col=j%w,row=Math.floor(j/w);
   const x=Math.round(left+col*dx),y=Math.round(top+row*dy);
   c.fillRect(x,y,Math.round(left+(col+1)*dx)-x,Math.round(top+(row+1)*dy)-y);
  }
 }
 function controls(){
  $('plots').classList.toggle('active',visible()||!!p.range);
  $('plots').setAttribute('aria-expanded',String(visible()));
  $('dropBrush').hidden=!p.range||visible();
  const unavailable=pending||!sample?.size;
  $('plotSelect').disabled=unavailable||rebuilding||edited||!p.range||!rows.length;
  $('plotSelect').title=sample?.waiting?'Select current matches. Later matches stay unselected.':'Select all matching particles';
  $('plotApply').disabled=unavailable;
  $('plotClear').disabled=!p.range&&!edited;
  if(!gesture)$('plotHint').textContent=unavailable?'':edited?'Apply limits to update matches':
   p.range?num(rows.length)+' matches'+(p.range.anchor?' · Shift-click to extend':''):
   p.xy?'Drag a box or click a point':'Click or drag across bars';
 }
 function histogramRange(a,b,anchor){
  const {left,right}=p.frame,{bins,edges,discrete}=p.x;
  const bin=x=>clamp(Math.floor((x-left)*bins/(right-left)),0,bins-1);
  const index=anchor?bin(mapX(anchor.value)):bin(a);
  anchor={value:anchor?.value??valueAt(p.x,(index+.5)/bins),bins,lo:p.x.lo,hi:p.x.hi};
  const end=bin(b),first=Math.min(index,end),last=Math.max(index,end);
  return {kx:sample.kx,x0:discrete?p.x.min+first:edges[first],
   x1:discrete?p.x.min+last:edges[last+1],open:!discrete&&last<bins-1,first,last,anchor};
 }
 function dragRange(){
  const {start,end}=gesture;
  if(!p.xy)return histogramRange(start.x,end.x,gesture.anchor);
  const {left,right,bottom,top}=p.frame;
  const x=t=>valueAt(p.x,(t-left)/(right-left)),y=t=>valueAt(p.y,(bottom-t)/(bottom-top));
  return {kx:sample.kx,ky:sample.ky,x0:x(Math.min(start.x,end.x)),x1:x(Math.max(start.x,end.x)),
   y0:y(Math.max(start.y,end.y)),y1:y(Math.min(start.y,end.y))};
 }
 function shade(c,r){
  const {left,right,top,bottom}=p.frame;
  // A fractional range may cover no integer bars. Shade whole bins only.
  const lo=p.x.discrete?Math.ceil(r.x0)-.5:r.x0;
  const hi=!p.x.discrete?r.x1:r.open?Math.ceil(r.x1)-.5:Math.floor(r.x1)+.5;
  const x0=clamp(mapX(lo),left,right),x1=clamp(mapX(hi),left,right);
  const y0=r.ky?clamp(mapY(r.y1),top,bottom):top,y1=r.ky?clamp(mapY(r.y0),top,bottom):bottom;
  c.fillStyle='#050a12ac';
  if(hi<lo){c.fillRect(left,top,right-left,bottom-top);return}
  c.beginPath();c.rect(left,top,right-left,bottom-top);c.rect(x0,y0,x1-x0,y1-y0);c.fill('evenodd');
  c.strokeStyle=theme.cyan;c.lineWidth=1.5;
  c.strokeRect(x0,y0,x1-x0,y1-y0);
 }
 // Inspect neighboring buckets for hover. Count the interiors directly when
 // brushing but test boundary points against the original unrounded values.
 function scatterQuery(point,r){
  const {left,right,top,bottom}=p.frame,{w,h,counts,heads,next,id}=sample.grid;
  const col=x=>Math.floor((x-left)/(right-left)*w),row=y=>Math.floor((y-top)/(bottom-top)*h);
  const x0=col(r?mapX(r.x0):point.x-9),x1=col(r?mapX(r.x1):point.x+9);
  const y0=row(r?mapY(r.y1):point.y-9),y1=row(r?mapY(r.y0):point.y+9);
  let count=0,best=-1,limit=9*9;
  for(let y=Math.max(0,y0-1);y<=Math.min(h-1,y1+1);y++){
   for(let x=Math.max(0,x0-1);x<=Math.min(w-1,x1+1);x++){
    const k=y*w+x;
    if(!counts[k])continue;
    if(r&&x>x0&&x<x1&&y>y0&&y<y1){count+=counts[k];continue}
    for(let j=heads[k];j>=0;j=next[j]){
     const i=id[j],a=numeric(sample.kx,i),b=numeric(sample.ky,i);
     if(r){
      if(a>=r.x0&&a<=r.x1&&b>=r.y0&&b<=r.y1)count++;
     }else if(rankAt[i]>=0){
      const dx=mapX(a)-point.x,dy=mapY(b)-point.y,d=dx*dx+dy*dy;
      if(d<limit||d===limit&&j<best){limit=d;best=j}
     }
    }
   }
  }
  return r?count:best<0?-1:id[best];
 }
 const values=i=>'#'+(i+1)+'  ·  X '+axisLabel(p.x,numeric(sample.kx,i))+(p.xy?'  ·  Y '+axisLabel(p.y,numeric(sample.ky,i)):'');
 function ring(c,i,color){
  c.strokeStyle=color;c.lineWidth=2;
  c.beginPath();c.arc(mapX(numeric(sample.kx,i)),mapY(numeric(sample.ky,i)),5,0,2*Math.PI);c.stroke();
 }
 function paintOverlay(){
  if(!visible()||!p.frame)return;
  const c=overlay.getContext('2d'),{top,bottom,left,right}=p.frame;
  c.clearRect(0,0,overlay.clientWidth,overlay.clientHeight);
  tip.hidden=true;
  const r=gesture?dragRange():p.range;
  if(r)shade(c,r);
  const focused=rankAt[focus]>=0&&Number.isFinite(numeric(sample.kx,focus))&&
   (!p.xy||Number.isFinite(numeric(sample.ky,focus)));
  $('plotFocus').textContent=focused?values(focus):'';
  if(focused){
   if(p.xy)ring(c,focus,theme.yellow);
   else{
    const x=mapX(numeric(sample.kx,focus));
    c.fillStyle=theme.yellow;c.fillRect(x-1,top,2,bottom-top);
    c.beginPath();c.moveTo(x-5,top-5);c.lineTo(x+5,top-5);c.lineTo(x,top+3);c.fill();
   }
  }
  if(gesture){
   let count=p.xy?scatterQuery(null,r):0;
   if(!p.xy)for(let j=r.first;j<=r.last;j++)count+=p.x.counts[j];
   $('plotHint').textContent=num(count)+' in range';
   tip.textContent=interval(r.x0,r.x1,r.open)+(r.ky?'  ×  '+interval(r.y0,r.y1):'')+'  ·  '+num(count);
  }else if(hover){
   if(p.xy){
    const i=scatterQuery(hover);
    if(i<0)return;
    ring(c,i,'#fff');tip.textContent=values(i);
   }else{
    const bar=histogramRange(hover.x,hover.x),bw=(right-left)/p.x.bins;
    c.fillStyle='#ffffff20';c.fillRect(left+bw*bar.first,top,bw,bottom-top);
    tip.textContent=interval(bar.x0,bar.x1,bar.open)+'  ·  '+num(p.x.counts[bar.first])+' particles';
   }
  }else return;
  const point=gesture?gesture.end:hover;
  tip.hidden=false;
  tip.style.left=px(clamp(point.x+12,0,chart.clientWidth-tip.offsetWidth));
  tip.style.top=px(point.y<tip.offsetHeight+10?point.y+9:point.y-tip.offsetHeight-9);
 }
 function queueOverlay(){
  if(!drawPending)drawPending=requestAnimationFrame(()=>{drawPending=0;paintOverlay()});
 }
 p.setPending=controls;
 p.sync=()=>{controls();if(visible())paintOverlay()};
 function point(e,inside){
  const rect=chart.getBoundingClientRect(),{top,bottom,left,right}=p.frame;
  const x=e.clientX-rect.left,y=e.clientY-rect.top;
  if(inside&&(x<left||x>right||y<top||y>bottom))return null;
  return {x:clamp(x,left,right),y:clamp(y,top,bottom)};
 }
 p.cancel=()=>{
  if(!gesture)return false;
  gesture=hover=null;p.sync();return true;
 };
 chart.onpointerdown=e=>{
  if(!p.frame||!e.isPrimary||e.button!==0||pending)return;
  const start=point(e,true);
  if(!start)return;
  chart.focus({preventScroll:true});chart.setPointerCapture(e.pointerId);e.preventDefault();
  const anchor=e.shiftKey&&!edited?p.range?.anchor:undefined;
  gesture={start,end:start,id:e.pointerId,anchor};hover=null;queueOverlay();
 };
 chart.onpointermove=e=>{
  if(!p.frame||!e.isPrimary)return;
  if(gesture)gesture.end=point(e,false);
  else hover=point(e,true);
  queueOverlay();
 };
 chart.onpointerleave=()=>{hover=null;queueOverlay()};
 chart.onpointercancel=chart.onlostpointercapture=p.cancel;
 window.addEventListener('blur',p.cancel);
 chart.onpointerup=e=>{
  if(!gesture||gesture.id!==e.pointerId)return;
  gesture.end=point(e,false);
  const {start,end}=gesture,r=dragRange();
  gesture=null;
  if(p.xy&&Math.hypot(end.x-start.x,end.y-start.y)<4){
   const i=scatterQuery(end);
   if(i>=0)choose(i);else p.sync();
   return;
  }
  return apply(r);
 };
 let exclusive=false;
 function upperBound(open){
  exclusive=!!open;
  $('plotXJoin').textContent=open?'to <':'–';
  inputs[1].setAttribute('aria-label',open?'X maximum (exclusive)':'X maximum');
 }
 function setRange(r){
  p.range=r;edited=false;upperBound(r?.open);
  const bounds=r?[r.x0,r.x1,r.y0,r.y1]:[];
  inputs.forEach((el,j)=>{
   el.value=Number.isFinite(bounds[j])?String(bounds[j]):'';
   el.title=(j===1&&r?.open?'Exclusive upper bound · ':'')+el.value;
  });
 }
 p.reset=()=>{p.cancel();setRange(null)};
 function apply(r){
  setRange(r);hover=null;
  return rebuild();
 }
 on('plotApply',()=>{
  for(const el of inputs)if(!el.reportValidity())return;
  const [x0,x1,y0,y1]=inputs.map((el,j)=>el.value===''?(j%2?Infinity:-Infinity):Number(el.value));
  if(x0>x1||p.xy&&y0>y1)return say('Minimum exceeds maximum.');
  if(inputs.every(el=>!el.value))return apply(null);
  const [kx,ky]=axes();
  return apply({kx,ky,x0,x1,y0,y1,open:exclusive});
 });
 for(const el of inputs){
  el.oninput=()=>{el.title='';edited=true;if(el===inputs[1])upperBound(false);controls()};
  el.onkeydown=e=>{if(e.key==='Enter')$('plotApply').click()};
 }
 on('dropBrush',()=>apply(null));on('plotClear',()=>apply(null));
 on('plotSelect',()=>chooseRange(1,rows.length));
 async function reload(){
  gesture=hover=sample=p.frame=p.x=p.y=null;tip.hidden=true;
  pending=true;$('plotFocus').textContent='';$('plotStats').textContent='Loading values…';
  draw();controls();
  const operation=rebuild(true),stamp=version;
  try{await operation}
  catch(e){
   if(stamp!==version||!visible())return;
   pending=false;$('plotStats').textContent='Could not load values';draw();throw e;
  }
 }
 function changeAxes(){
  p.reset();
  return reload();
 }
 function mode(xy){
  if(p.xy===xy)return;
  p.xy=xy;panel.classList.toggle('xy',xy);
  for(const id of ['plotYLabel','plotYLimits','plotDensity'])$(id).hidden=!xy;
  $('binsLabel').hidden=xy;
  for(const id of ['histogram','scatter']){
   const active=xy===(id==='scatter');
   $(id).classList.toggle('active',active);$(id).setAttribute('aria-pressed',String(active));
  }
  return changeAxes();
 }
 $('plotX').onchange=$('plotY').onchange=changeAxes;
 $('plotBins').onchange=reload;
 on('histogram',()=>mode(false));on('scatter',()=>mode(true));
 function toggle(){
  panel.hidden=visible();
  if(visible())return reload();
  p.cancel();pending=false;sample=hover=p.frame=null;tip.hidden=true;controls();
 }
 on('plots',toggle);on('plotClose',toggle);
 p.redraw=draw;
 new ResizeObserver(()=>{
  // A brush belongs to its original pixel frame. Discard it on reflow.
  gesture=hover=null;tip.hidden=true;draw();
 }).observe($('plotArea'));
 return p;
}
