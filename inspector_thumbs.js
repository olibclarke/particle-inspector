'use strict';
function decodeThumbnails(buffer,count){
 // Each length belongs to the next requested row. An empty slot is a single
 // failed crop. A broken frame invalidates the batch rather than shifting IDs.
 const view=new DataView(buffer),images=[];
 let offset=0;
 for(let i=0;i<count;i++){
  if(offset+4>buffer.byteLength)throw new Error('Missing thumbnail length');
  const size=view.getUint32(offset,true);offset+=4;
  if(size>buffer.byteLength-offset)throw new Error('Truncated thumbnail');
  images.push(size?new Blob([new Uint8Array(buffer,offset,size)],{type:'image/png'}):null);
  offset+=size;
 }
 if(offset!==buffer.byteLength)throw new Error('Unexpected thumbnail data');
 return images;
}

function createThumbnailLoader(limit,token){
 const cache=createImageCache(96*1024*1024,8192),pending=new Map();
 let running=0,scheduled=false,visible=new Set(),timer,lastTop=0,forward=true;
 function schedule(){
  if(scheduled)return;
  scheduled=true;
  queueMicrotask(pump);
 }
 function request(spec,client){
  const blob=cache.get(spec.key);
  if(blob){if(client)client.show(blob);return}
  let job=pending.get(spec.key);
  if(!job){
   job={...spec,clients:[],active:false,prefetch:false};
   pending.set(spec.key,job);
  }
  if(client)job.clients.push(client);
  else job.prefetch=true;
  schedule();
 }
 function viewport(rows,top,bottom,first,end,columns,makeSpec){
  visible=new Set(rows.slice(top,bottom));
  if(top!==lastTop)forward=top>lastTop;
  lastTop=top;
  clearTimeout(timer);
  for(const job of pending.values())job.prefetch=false;
  // Wait for scrolling to settle before extending the one-row DOM buffer.
  // No detached rows or speculative requests survive in the queue on a jump.
  timer=setTimeout(()=>{
   if(document.hidden)return;
   const count=Math.min(2*columns,2*limit);
   const ahead=forward?rows.slice(end,end+count):rows.slice(Math.max(0,first-count),first).reverse();
   for(const row of ahead)request(makeSpec(row));
  },100);
  if(pending.size)schedule();
 }
 function pump(){
  scheduled=false;
  const queued=[];
  for(const [key,job] of pending){
   job.clients=job.clients.filter(c=>c.marker.isConnected);
   if(job.active)continue;
   if(!job.clients.length&&!job.prefetch){pending.delete(key);continue}
   // Magnified and dialog crops first, followed by visible rows, the buffer
   // and film strips. Speculation may occupy only one of two request slots.
   job.priority=!job.clients.length?3:job.clients.some(c=>c.urgent)?0:visible.has(job.item[0])?1:2;
   queued.push(job);
  }
  queued.sort((a,b)=>a.priority-b.priority);
  while(queued.length&&running<2){
   const head=queued[0];
   if(head.priority===3&&running)break;
   const batch=[];
   for(let i=0;i<queued.length&&batch.length<limit;){
    const job=queued[i];
    if(job.group!==head.group||job.priority===3&&head.priority!==3){i++;continue}
    queued.splice(i,1);job.active=true;batch.push(job);
   }
   running++;
   send(batch);
  }
 }
 async function send(batch){
  let images;
  try{
   const response=await fetch('/tiles',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({token,...batch[0].settings,items:batch.map(job=>job.item)})});
   if(!response.ok)throw new Error('Thumbnail request failed ('+response.status+')');
   images=decodeThumbnails(await response.arrayBuffer(),batch.length);
  }catch(error){
   console.warn(error);
  }
  try{
   batch.forEach((job,i)=>{
    pending.delete(job.key);
    const blob=images?.[i];
    if(blob)cache.put(job.key,blob,blob.size);
    for(const client of job.clients)if(client.marker.isConnected)client.show(blob);
   });
  }finally{
   running--;schedule();
  }
 }
 return {request,viewport,cache,get pending(){return pending.size}};
}
