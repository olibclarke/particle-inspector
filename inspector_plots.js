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
  const column=partial?.values[key];
  const v=column?column[i]:val(key,i);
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
 p.uses=key=>(visible()||p.range)&&axes().includes(key);
 p.options=keys=>{
  const x=$('plotX').value,y=$('plotY').value;
  const fallback=keys.includes('defocus_A')?'defocus_A':keys.find(k=>k!==orderKey)||orderKey;
  const first=keys.includes(x)?x:fallback;
  const second=keys.includes(y)?y:['Nearest neighbor (Å)','alignments3D/shift_A',...keys].find(k=>k!==first&&keys.includes(k));
  if((p.range||edited)&&(first!==x||p.xy&&second!==y))p.reset();
  setOptions('plotX',keys,first);
  setOptions('plotY',keys,second);
 };
 // Only plots use the growing prefix. Sort, explicit filters and CSV export
 // continue to require complete columns. An empty slot means unmeasured,
 // while a server null is a measured row with a missing value.
 p.discardMeasurements=()=>{clearTimeout(partial?.timer);partial=null};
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
   start:s.count,...snapshot}).then(batch=>{
    if(s!==partial||!current(s))return;
    if(batch.start!==s.count){
     if(batch.start!==0)throw new Error('Unexpected measurement offset.');
     s.values=measurementColumns();s.count=0;s.changed=true;
    }
    for(const key of data.radial){
     const values=s.values[key],chunk=batch.metrics[key];
     for(let j=0;j<batch.rows.length;j++)values[batch.rows[j]]=chunk[j];
    }
    s.count+=batch.rows.length;s.available=batch.done;s.paused=batch.paused;
    if(batch.rows.length)s.changed=true;
   }).finally(()=>{s.reading=null});
  return s.reading;
 }
 function schedule(s){
  clearTimeout(s.timer);
  if(s===partial&&(s.changed||s.count<s.available))
   s.timer=setTimeout(()=>p.advance(s.available),200);
 }
 // Reuse the preparation poll. Catch up in bounded requests if the plot was
 // opened late, and never redraw under a pressed pointer or a live ranking.
 p.advance=async done=>{
  const s=partial;
  if(!current(s)||s.reading||!data.radial.some(p.uses)||document.hidden)return;
  s.available=Math.max(done,s.available);
  const held=()=>!ready||busy||switching||rebuilding||pending||gesture||drag||plotPressed||$('dialog').open;
  if(held()){schedule(s);return}
  try{
   if(s.count<done)await readBatch(s);
   if(s!==partial||!current(s)||!data.radial.some(p.uses))return;
   if(s.changed&&!held()){
    s.changed=false;finish(s);
    if(p.range)updateRows(true,true);
    else{collect(rows,true);p.sync()}
   }
   schedule(s);
  }catch(e){
   if(s===partial&&current(s))$('plotStats').textContent='Measurement update failed · Retrying…';
  }
 };
 p.prepare=async stamp=>{
  if(partial&&(!current(partial)||radialKey===statsKey()))p.discardMeasurements();
  if(!visible()&&!p.range)return;
  const keys=axes(),measurement=keys.find(k=>data.radial.includes(k));
  for(const key of keys){
   if(stamp!==version)return;
   if(!data.radial.includes(key)&&!isReady(key))await getMetric(key);
  }
  if(stamp!==version||!measurement||radialKey===statsKey()||live)return;
  if(!data.precompute||offline||radialLoad)return getMetric(measurement);
  const s=partial??={key:statsKey(),centers:centerKey,values:measurementColumns(),count:0,available:0};
  if(s.count===0)await readBatch(s);
  if(stamp!==version||s!==partial||!current(s))return;
  if(!s.count&&s.paused){
   // Keep explicit, on-demand measurements for --no-precompute reviews.
   p.discardMeasurements();return getMetric(measurement);
  }
  s.changed=false;finish(s);schedule(s);
 };
 function domain(min,max,pad){
  const delta=min===max?(Math.abs(min)*.03||.5):(max-min)*pad;
  return {lo:min-delta,hi:max+delta,min,max};
 }
 function histogram(min,max,integers,count){
  const request=+$('plotBins').value;
  // Place low-cardinality integer values at the centers of their bars.
  const discrete=integers&&max-min+1<=(request||48)&&Math.max(Math.abs(min),Math.abs(max))<2**52;
  const bins=min===max?1:discrete?max-min+1:request||clamp(Math.ceil(Math.sqrt(count)),10,48);
  const axis=discrete?{lo:min-.5,hi:max+.5,min,max}:domain(min,max,0);
  const edges=Array.from({length:bins+1},(_,j)=>j===bins?axis.hi:valueAt(axis,j/bins));
  const counts=new Uint32Array(bins);
  for(let j=0;j<count;j++){
   const v=sample.x[j];
   let b=clamp(Math.floor((v-axis.lo)/(axis.hi-axis.lo)*bins),0,bins-1);
   // Use the exact same floating-point comparisons at each edge as the brush.
   if(b>0&&v<edges[b])b--;
   if(b<bins-1&&v>=edges[b+1])b++;
   counts[b]++;
  }
  return {...axis,bins,edges,counts,discrete};
 }
 function collect(ids,incremental=false){
  const [kx,ky]=axes(),both=p.xy;
  const x=new Float64Array(ids.length),y=both?new Float64Array(ids.length):null,id=new Int32Array(ids.length);
  let size=0,waiting=0,xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity,integer=true;
  const growing=partial&&(data.radial.includes(kx)||data.radial.includes(ky));
  let mx=0,my=0,xx=0,yy=0,xy=0,identical=true;
  for(const i of ids){
   const a=numeric(kx,i),b=both?numeric(ky,i):0;
   if(growing&&(a===undefined||b===undefined)){waiting++;continue}
   if(!Number.isFinite(a)||!Number.isFinite(b))continue;
   id[size]=i;x[size]=a;
   xmin=Math.min(xmin,a);xmax=Math.max(xmax,a);integer=integer&&Number.isInteger(a);
   if(both){
    if(a!==b)identical=false;
    y[size]=b;ymin=Math.min(ymin,b);ymax=Math.max(ymax,b);
    // One-pass covariance on finite pairs in the unbrushed population.
    const dx=a-mx,dy=b-my;
    mx+=dx/(size+1);my+=dy/(size+1);
    xx+=dx*(a-mx);yy+=dy*(b-my);xy+=dx*(b-my);
   }
   size++;
  }
  const r=xx>0&&yy>0?clamp(xy/Math.sqrt(xx)/Math.sqrt(yy),-1,1):NaN;
  sample={x,y,id,size,kx,ky,waiting};
  p.x=!size?null:both?domain(xmin,xmax,.03):histogram(xmin,xmax,integer,size);
  // Live updates retain the numeric anchor even if the axis grows. A manual
  // change to the binning starts a fresh selection.
  const anchor=p.range?.anchor;
  if(!incremental&&anchor&&(!p.x||anchor.bins!==p.x.bins||anchor.lo!==p.x.lo||anchor.hi!==p.x.hi))
   delete p.range.anchor;
  p.y=both&&size?domain(ymin,ymax,.03):null;
  const stats=[num(size)+(both?' pairs':' plotted')];
  if(waiting)stats.push(num(waiting)+' pending');
  if(data.radial.includes(kx)||data.radial.includes(ky))
   stats.push(visibleType($('statsSource').value)+' · '+diameter()+' Å');
  if(size+waiting<ids.length)stats.push(num(ids.length-size-waiting)+' missing');
  if(both){
   stats.push('Pearson r '+(Number.isFinite(r)?(Math.abs(r)<.0005?0:r).toFixed(3):'—'));
   if(size>0&&identical)stats.push('Identical values');
  }
  if((kx===scoreKey||ky===scoreKey)&&!live?.scores&&!scoresCurrent())stats.push('Previous scores');
  $('plotStats').textContent=stats.join('  ·  ');
  pending=false;gesture=null;if(!incremental)hover=null;tip.hidden=true;
  draw();
 }
 function matches(r,x,y){
  return Number.isFinite(x)&&x>=r.x0&&(r.open?x<r.x1:x<=r.x1)&&
         (!r.ky||Number.isFinite(y)&&y>=r.y0&&y<=r.y1);
 }
 p.filter=(ids,incremental)=>{
  if(visible()&&axes().every(isReady))collect(ids,incremental);
  const r=p.range;
  if(!r)return ids;
  return ids.filter(i=>matches(r,numeric(r.kx,i),r.ky?numeric(r.ky,i):0));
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
   c.fillText(pending?'Loading values…':sample?.waiting?'Waiting for measurements…':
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
  // All pairs contribute. Accumulate overlaps at screen resolution so dense
  // clouds retain visible structure without drawing a DOM element per point.
  const cell=sample.size>15000?2:3;
  const {left,top,right,bottom}=p.frame;
  const w=Math.ceil((right-left)/cell),h=Math.ceil((bottom-top)/cell);
  const grid=new Uint32Array(w*h);
  let peak=0;
  for(let j=0;j<sample.size;j++){
   const col=Math.floor((mapX(sample.x[j])-left)/cell),row=Math.floor((mapY(sample.y[j])-top)/cell);
   peak=Math.max(peak,++grid[row*w+col]);
  }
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
   c.fillRect(left+(j%w)*cell,top+Math.floor(j/w)*cell,cell,cell);
  }
 }
 function controls(){
  $('plots').classList.toggle('active',visible()||!!p.range);
  $('plots').setAttribute('aria-expanded',String(visible()));
  $('dropBrush').hidden=!p.range||visible();
  const unavailable=pending||!sample?.size;
  $('plotSelect').disabled=unavailable||edited||!p.range||!rows.length;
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
 function nearest(point){
  const {left,right,top,bottom}=p.frame;
  const sx=(right-left)/(p.x.hi-p.x.lo),sy=(top-bottom)/(p.y.hi-p.y.lo);
  let best=-1,limit=9*9;
  for(let j=0;j<sample.size;j++){
   const dx=(sample.x[j]-p.x.lo)*sx+left-point.x;
   if(dx*dx>=limit)continue;
   const dy=(sample.y[j]-p.y.lo)*sy+bottom-point.y;
   const distance=dx*dx+dy*dy;
   if(distance<limit&&rankAt[sample.id[j]]>=0){best=sample.id[j];limit=distance}
  }
  return best;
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
   let count=0;
   for(let j=0;j<sample.size;j++)if(matches(r,sample.x[j],sample.y?.[j]))count++;
   $('plotHint').textContent=num(count)+' in range';
   tip.textContent=interval(r.x0,r.x1,r.open)+(r.ky?'  ×  '+interval(r.y0,r.y1):'')+'  ·  '+num(count);
  }else if(hover){
   if(p.xy){
    const i=nearest(hover);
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
   const i=nearest(end);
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
  p.cancel();sample=hover=p.frame=null;tip.hidden=true;controls();
 }
 on('plots',toggle);on('plotClose',toggle);
 p.redraw=draw;
 new ResizeObserver(()=>{
  // A brush belongs to its original pixel frame. Discard it on reflow.
  gesture=hover=null;tip.hidden=true;draw();
 }).observe($('plotArea'));
 return p;
}
