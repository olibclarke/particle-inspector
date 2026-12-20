'use strict';
// Comparisons live only in this browser tab. Their indices are local to the
// supplied coordinates and never enter the review's row or selection arrays.
function createOverlays(){
 if(data.overlay!==true)return {draw(){},sync(){},primaryVisible:()=>true};
 const panel=$('overlayPanel'),toggle=$('overlays'),layers=[];
 const modes={stored:'Stored','2D':'2D shift','3D':'3D shift'};
 const colors=[theme.amber,'#ed98ff',theme.blue,'#bbf578','#ff92b6','#b0a3ff'];
 toggle.hidden=false;
 toggle.setAttribute('aria-controls','overlayPanel');
 panel.innerHTML=`
  <div class="bar overlayTools">
   <strong>Compare picks</strong>
   <input id="overlayJob" type="text" placeholder="J15:particles" aria-label="CryoSPARC particle job or output" autocomplete="off" spellcheck="false">
   <button id="overlayAdd">Add overlay</button>
   <span class="quiet">Read-only on the micrograph · H toggles all picks</span>
   <button id="overlayShow" hidden>Show hidden markers</button>
   <span class="space"></span><button id="overlayClose" aria-label="Collapse overlays">×</button>
  </div>
  <div id="overlayStatus" class="quiet" role="status" hidden></div>
  <div id="overlayList"></div>`;
 const input=$('overlayJob'),add=$('overlayAdd'),list=$('overlayList'),status=$('overlayStatus');
 // Layer checkboxes retain their state while the global H switch is off.
 const show=$('overlayShow');
 show.onclick=()=>$('markers').click();
 const markerState=()=>{show.hidden=markers};
 new MutationObserver(markerState).observe($('markers'),{attributes:true,attributeFilter:['class']});
 markerState();
 function message(text,error=false){
  status.textContent=text;status.hidden=!text;status.classList.toggle('error',error);
  if(error&&panel.hidden)say(text);
 }
 function row(name,color,main=false){
  const el=create('div',undefined,'bar overlayRow'+(main?' primary':''));
  el.style.setProperty('--overlay-color',color);
  const label=create('label'),eye=create('input',undefined,'overlayVisible');
  eye.type='checkbox';eye.checked=true;
  if(main)eye.id='primaryVisible';
  eye.onchange=refresh;
  const title=create('span',name,'overlayName');
  title.title=name;
  label.append(eye,title);
  const mode=create(main?'span':'select',undefined,'overlayMode');
  const count=create('span',undefined,'overlayCount quiet');
  el.append(label,mode,count,create('span',undefined,'space'));
  list.append(el);
  return {el,eye,mode,count};
 }
 const primary=row(data.endpoints.particles,'#ffffff',true);
 const primaryVisible=()=>primary.eye.checked;
 function sync(f){
  primary.mode.textContent='Review · '+modes[alignment];
  const count=length=>'M'+(f+1)+' · '+num(length)+' here · ';
  primary.count.textContent=count(byField[f].length)+num(n)+' in review';
  for(const layer of layers){
   const {index,matched,total}=layer.source;
   layer.count.textContent=count(index[f]?.length||0)+num(matched)+' of '+num(total)+' on review fields';
  }
 }
 function refresh(){
  toggle.textContent='Overlays'+(layers.length?' '+num(layers.length):'');
  toggle.setAttribute('aria-expanded',String(!panel.hidden));
  toggle.classList.toggle('active',!panel.hidden||!!layers.length||!primaryVisible());
  sync(data.fields[focus]);drawField();
 }
 function collapse(){panel.hidden=!panel.hidden;refresh()}
 toggle.setAttribute('aria-expanded','false');
 on('overlays',collapse);on('overlayClose',collapse);

 async function load(job){
  // Reuse coordinates when contrasting two modes from the same job.
  const cached=layers.find(l=>l.source.name===job||l.source.job===job);
  if(cached)return cached.source;
  const {name,total,fields,positions}=await api('overlay',{job});
  if(!fields.length)throw new Error('No picks from '+name+' match the loaded micrographs.');
  const available=Object.keys(modes).filter(key=>positions[key]?.length===fields.length);
  if(!available.length)throw new Error('No complete coordinates for '+name+'.');
  const index=[];
  fields.forEach((f,i)=>{
   if(!index[f])index[f]=[];
   index[f].push(i);
  });
  return {job,name,total,index,matched:fields.length,positions,available};
 }
 function insert(source){
  let slot=0;
  while(layers.some(l=>l.slot===slot))slot++;
  const color=colors[slot]||'hsl('+Math.round(slot*137.508%360)+' 90% 74%)';
  const layer={...row(source.name,color),color,source,slot};
  const {mode,el}=layer;
  mode.setAttribute('aria-label','Coordinates for '+source.name);
  // Stored is first unless the grid only admits a shifted coordinate set.
  for(const key of source.available)mode.add(new Option(modes[key],key));
  mode.value=source.available[0];mode.onchange=drawField;
  const remove=create('button','×','overlayRemove');
  remove.title='Remove '+source.name;
  remove.setAttribute('aria-label',remove.title);
  remove.onclick=()=>{
   layers.splice(layers.indexOf(layer),1);
   el.remove();refresh();
  };
  el.append(remove);
  layers.push(layer);
  refresh();list.scrollTop=list.scrollHeight;
 }
 on('overlayAdd',async()=>{
  if(add.disabled)return;
  const job=input.value.trim();
  if(!job){message('Enter a particle job such as J15:particles.',true);input.focus();return}
  input.readOnly=add.disabled=true;message('Loading picks…');
  try{
   const source=await load(job);
   insert(source);input.value='';message('');
  }catch(e){message(e.message,true)}
  finally{input.readOnly=add.disabled=false}
 });
 // Keyboard activation of an overlay button must not also run Find similar.
 panel.onkeydown=toggle.onkeydown=e=>{if(e.key==='Enter'||e.key===' ')e.stopPropagation()};
 input.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing){e.preventDefault();add.click()}};

 function draw(ctx,t,f,radius){
  const shown=layers.filter(l=>l.eye.checked&&l.source.index[f]);
  if(!shown.length)return;
  // Interleave the dashed outlines on the actual diameter. Leave one
  // segment per repeat clear so exactly coincident primary picks stay visible.
  const slots=shown.length+1,circumference=2*Math.PI*radius;
  const repeats=Math.max(1,Math.round(circumference/(5*slots)));
  const dash=circumference/(repeats*slots);
  ctx.save();ctx.globalAlpha=1;ctx.setLineDash([dash,dash*(slots-1)]);
  shown.forEach(({source,mode,color},j)=>{
   const xy=source.positions[mode.value];
   ctx.lineDashOffset=-j*dash;
   ctx.beginPath();
   for(const i of source.index[f]){
    const [x,y]=xy[i];
    const cx=t.x+(x+.5)*t.factor,cy=t.y+(y+.5)*t.factor;
    ctx.moveTo(cx+radius,cy);ctx.arc(cx,cy,radius,0,Math.PI*2);
   }
   ctx.lineWidth=3;ctx.strokeStyle='#08111ea0';ctx.stroke();
   ctx.lineWidth=1.8;ctx.strokeStyle=color;ctx.stroke();
  });
  ctx.restore();
 }
 return {draw,sync,primaryVisible};
}
