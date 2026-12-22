'use strict';
// Self-contained so the live page and its inline worker use identical numeric
// comparisons. Filtering, sorting and plotting always refer to source rows.
function galleryComputation(q,cache){
 const {n,ids,columns,tab,labels,filter,skip,classKey,shown,orderKey,sortKey,direction,plot,range}=q;
 const reader=key=>{
  if(key===orderKey)return i=>i+1;
  const col=columns.get(key);
  // Transport distinguishes a pending measurement from a measured null.
  return i=>{
   const v=col?.[i];
   return v===undefined?Infinity:v===null?NaN:+v;
  };
 };
 const readClass=shown&&reader(classKey),readFilter=filter?.key&&reader(filter.key);
 const input=new Int32Array(ids?ids.length:n);
 let size=0;
 for(let j=0;j<input.length;j++){
  const i=ids?ids[j]:j;
  if(labels){
   const l=labels[i];
   if(tab==='yes'&&l<=0||tab==='no'&&l!==-1||tab==='maybe'&&l!==0||filter?.cls&&l!==filter.cls)continue;
  }
  if(skip?.has(i))continue;
  if(shown){
   const c=readClass(i);
   if(!shown.has(Number.isFinite(c)?c:null))continue;
  }
  if(readFilter){
   const v=readFilter(i);
   if(!Number.isFinite(v)||v<(filter.low??-Infinity)||v>(filter.high??Infinity))continue;
  }
  input[size++]=i;
 }

 function domain(min,max,pad){
  const delta=min===max?(Math.abs(min)*.03||.5):(max-min)*pad;
  return {lo:min-delta,hi:max+delta,min,max};
 }
 function histogram(min,max,integers,count,read){
  const request=plot.bins;
  const discrete=integers&&max-min+1<=(request||48)&&Math.max(Math.abs(min),Math.abs(max))<2**52;
  const bins=min===max?1:discrete?max-min+1:request||Math.min(48,Math.max(10,Math.ceil(Math.sqrt(count))));
  const axis=discrete?{lo:min-.5,hi:max+.5,min,max}:domain(min,max,0);
  const edges=Array.from({length:bins+1},(_,j)=>j===bins?axis.hi:axis.lo+(axis.hi-axis.lo)*(j/bins));
  const counts=new Uint32Array(bins);
  for(let j=0;j<size;j++){
   const v=read(input[j]);
   if(!Number.isFinite(v))continue;
   let b=Math.max(0,Math.min(bins-1,Math.floor((v-axis.lo)/(axis.hi-axis.lo)*bins)));
   // Match the exact floating-point comparisons used by the brush.
   if(b>0&&v<edges[b])b--;
   if(b<bins-1&&v>=edges[b+1])b++;
   counts[b]++;
  }
  return {...axis,bins,edges,counts,discrete};
 }
 function collect(){
  const {kx,ky}=plot;
  // Read the cached columns directly on both passes. Keep only source IDs,
  // not a second pair of full-size floating point arrays per plot update.
  const x=reader(kx),y=ky&&reader(ky),id=ky?new Int32Array(size):null;
  let count=0,waiting=0,xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity,integer=true;
  let mx=0,my=0,xx=0,yy=0,xy=0,identical=true;
  for(let j=0;j<size;j++){
   const i=input[j],a=x(i),b=ky?y(i):0;
   if(plot.growing&&(a===Infinity||b===Infinity)){waiting++;continue}
   if(!Number.isFinite(a)||!Number.isFinite(b))continue;
   xmin=Math.min(xmin,a);xmax=Math.max(xmax,a);integer=integer&&Number.isInteger(a);
   if(ky){
    id[count]=i;ymin=Math.min(ymin,b);ymax=Math.max(ymax,b);
    if(a!==b)identical=false;
    const dx=a-mx,dy=b-my;
    mx+=dx/(count+1);my+=dy/(count+1);
    xx+=dx*(a-mx);yy+=dy*(b-my);xy+=dx*(b-my);
   }
   count++;
  }
  const r=xx>0&&yy>0?Math.max(-1,Math.min(1,xy/Math.sqrt(xx)/Math.sqrt(yy))):NaN;
  const sample={size:count,total:size,waiting,kx,ky,r,identical};
  if(!count)return sample;
  if(!ky){
   sample.axisX=histogram(xmin,xmax,integer,count,x);
   return sample;
  }
  const ax=sample.axisX=domain(xmin,xmax,.03),ay=sample.axisY=domain(ymin,ymax,.03);
  // Keep a compact per-cell index. Hover and the brush only need to visit
  // individual points inside nearby cells or on the boundary of a rectangle.
  const cell=count>15000?2:3;
  const w=Math.max(1,Math.ceil(plot.width/cell)),h=Math.max(1,Math.ceil(plot.height/cell));
  const counts=new Uint32Array(w*h),heads=new Int32Array(w*h).fill(-1),next=new Int32Array(count);
  let peak=0;
  for(let j=count-1;j>=0;j--){
   const i=id[j];
   const col=Math.floor((x(i)-ax.lo)/(ax.hi-ax.lo)*w),row=Math.floor((ay.hi-y(i))/(ay.hi-ay.lo)*h);
   const k=Math.min(h-1,row)*w+Math.min(w-1,col);
   peak=Math.max(peak,++counts[k]);
   next[j]=heads[k];heads[k]=j;
  }
  sample.grid={w,h,counts,peak,heads,next,id:count<size/4?id.slice(0,count):id};
  return sample;
 }
 // A plot reports the full population before applying its own brush.
 const sample=plot?collect():null;
 if(q.plotOnly)return {sample};
 if(range){
  const x=reader(range.kx),y=range.ky&&reader(range.ky);
  let kept=0;
  for(let j=0;j<size;j++){
   const i=input[j],a=x(i);
   if(!Number.isFinite(a)||a<range.x0||(range.open?a>=range.x1:a>range.x1))continue;
   if(range.ky){
    const b=y(i);
    if(!Number.isFinite(b)||b<range.y0||b>range.y1)continue;
   }
   input[kept++]=i;
  }
  size=kept;
 }
 // Small results and selection snapshots need not pin the full input.
 const rows=size<input.length/4?input.slice(0,size):input.subarray(0,size);
 // Provisional hits arrive pre-ranked and are much smaller than n.
 if(ids)return {rows:Array.from(rows),sample};
 const rank=new Int32Array(n).fill(-1),mask=new Uint8Array(Math.ceil(n/8));
 for(const i of rows)mask[i>>>3]|=1<<(i&7);
 if(sortKey===orderKey){
  if(direction<0)rows.reverse();
  cache.order=cache.col=null;
 }else{
  const col=columns.get(sortKey);
  if(cache.order&&cache.col===col&&cache.direction===direction){
   let j=0;
   for(const i of cache.order)if(mask[i>>>3]&(1<<(i&7)))rows[j++]=i;
  }else{
   cache.order=cache.col=null;
   rows.sort((a,b)=>{
    // Sparse arrays have holes, transferred columns encode those as
    // Infinity. Keep pending and missing rows last in either direction.
    const x=col[a],y=col[b],mx=x==null||!Number.isFinite(+x),my=y==null||!Number.isFinite(+y);
    return mx?(my?a-b:1):my?-1:direction*(x-y)||a-b;
   });
   // A full permutation can service later brushes without sorting again.
   if(size===n)Object.assign(cache,{col,direction,order:rows.slice()});
  }
 }
 for(let j=0;j<size;j++)rank[rows[j]]=j;
 return {rows,rank,mask,sample};
}

function galleryThread(){
 const cache={};
 let previous=new Map();
 self.onmessage=({data})=>{
  const {columns}=data;
  for(const [k,col] of columns)if(!col)columns.set(k,previous.get(k));
  previous=columns;
  const result=galleryComputation(data,cache);
  const buffers=data.plotOnly?[]:[result.rows.buffer,result.rank.buffer,result.mask.buffer];
  if(result.sample?.grid){
   const {counts,id,heads,next}=result.sample.grid;
   buffers.push(counts.buffer,id.buffer,heads.buffer,next.buffer);
  }
  self.postMessage(result,buffers);
 };
}

function createGalleryWorker(n){
 // Keep the synchronous path for small reviews, live hits and environments
 // that disallow workers. Never transfer ownership of a gallery column.
 let enabled=n>=100000&&typeof Worker==='function',worker,active,queued;
 const sent=new Map(),localCache={};
 function local(query){
  const out=galleryComputation(query,localCache);
  if(!query.ids&&!query.plotOnly&&n<100000)out.rows=Array.from(out.rows);
  return out;
 }
 function fallback(){
  enabled=false;worker?.terminate();sent.clear();
  const job=queued??active;
  if(queued)active.resolve(null);
  active=queued=null;
  if(job){
   try{job.resolve(local(job.query))}catch(e){job.reject(e)}
  }
 }
 function start(job){
  active=job;
  try{
   if(!worker){
    const code="'use strict';\n"+galleryComputation.toString()+'\n('+galleryThread.toString()+')()';
    const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
    try{worker=new Worker(url)}finally{URL.revokeObjectURL(url)}
    worker.onerror=e=>{e.preventDefault();fallback()};
    worker.onmessageerror=fallback;
    worker.onmessage=e=>{
     if(!active)return;
     active.resolve(e.data);active=null;
     if(queued){const next=queued;queued=null;start(next)}
    };
   }
   const columns=new Map(),buffers=[];
   for(const key of sent.keys())if(!job.query.columns.has(key))sent.delete(key);
   for(const [key,a] of job.query.columns){
    if(sent.get(key)===a){columns.set(key,null);continue}
    const col=new Float64Array(n);
    for(let i=0;i<n;i++)col[i]=a[i]===undefined?Infinity:a[i]===null?NaN:a[i];
    sent.set(key,a);columns.set(key,col);buffers.push(col.buffer);
   }
   worker.postMessage({...job.query,columns},buffers);
  }catch{fallback()}
 }
 function run(query){
  if(query.ids||!enabled)return local(query);
  // Limit memory and work during repeated changes. Only the newest request
  // can still be applied after a pending sort or filter finishes.
  return new Promise((resolve,reject)=>{
   if(!active)start({query,resolve,reject});
   else{queued?.resolve(null);queued={query,resolve,reject}}
  });
 }
 return {run,invalidate(key){sent.delete(key);localCache.order=localCache.col=null}};
}

// A large selection is a fixed snapshot of source rows in gallery order.
// Rebuilding or sorting the gallery can safely replace its own row array.
// Sparse toggles preserve Set insertion order, including delete-then-add.
class GallerySelection{
 constructor(ids,bits,n){
  this.ids=ids;this.size=ids.length;this.extra=new Set();
  this.bits=bits?.slice()??new Uint8Array(Math.ceil(n/8));
  if(!bits)for(const i of ids)this.bits[i>>>3]|=1<<(i&7);
 }
 original(i){return !!(this.bits[i>>>3]&(1<<(i&7)))}
 has(i){return this.original(i)||this.extra.has(i)}
 add(i){if(!this.has(i)){this.extra.add(i);this.size++}}
 delete(i){
  if(!this.has(i))return;
  this.bits[i>>>3]&=~(1<<(i&7));this.extra.delete(i);this.size--;
 }
 retain(mask){
  for(let j=0;j<this.bits.length;j++){
   let lost=this.bits[j]&~mask[j];
   this.bits[j]&=mask[j];
   while(lost){lost&=lost-1;this.size--}
  }
  for(const i of this.extra)if(!(mask[i>>>3]&(1<<(i&7))))this.delete(i);
 }
 clear(){this.size=0;this.ids=[];this.bits.fill(0);this.extra.clear()}
 *[Symbol.iterator](){
  for(const i of this.ids)if(this.original(i))yield i;
  yield* this.extra;
 }
}
