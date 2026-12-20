'use strict';
// One WebGL context for the micrograph and all visible crops. The atlas is
// assembled from decoded PNGs already in the UI. No readPixels or data URLs.
function createToneAtlas(lost){
 const output=document.createElement('canvas');
 const gl=output.getContext('webgl2',{alpha:false,antialias:false,depth:false,stencil:false});
 if(!gl)throw Error('WebGL2 unavailable');
 output.addEventListener('webglcontextlost',lost);
 const program=gl.createProgram();
 function shader(type,code){
  const s=gl.createShader(type);
  gl.shaderSource(s,code);gl.compileShader(s);gl.attachShader(program,s);gl.deleteShader(s);
 }
 shader(gl.VERTEX_SHADER,`#version 300 es
 out vec2 coord;
 void main(){
   coord=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
   gl_Position=vec4(coord*2.-1.,0.,1.);
 }`);
 // Undo teach_display.render's atan roll-off before filtering, then reapply
 // the requested contrast. Clamp samples to each image's own pixel centers.
 // The two passes use at most 13 taps each, even at very large blur radii.
 shader(gl.FRAGMENT_SHADER,`#version 300 es
 precision highp float;
 uniform sampler2D src;
 uniform vec4 rect;
 uniform vec2 axis;
 uniform float gain,weight[7];
 uniform bool intermediate;
 in vec2 coord;
 out vec4 color;
 const float slope=3.23026664; // 255*pi/(2*124)
 float signal(vec2 p){
   float v=texture(src,clamp(p,rect.xy+.5,rect.xy+rect.zw-.5)/vec2(textureSize(src,0))).r;
   return tan(clamp((v-.5)*slope,-1.564,1.564));
 }
 void main(){
   vec2 p=rect.xy+rect.zw*vec2(coord.x,intermediate?coord.y:1.-coord.y);
   float z=signal(p);
   if(axis!=vec2(0.)){
     z*=weight[0];
     for(int i=1;i<=6;i++){
       vec2 d=float(i)*axis;
       z+=weight[i]*(signal(p+d)+signal(p-d));
     }
   }
   color=vec4(vec3(.5+atan(z*gain)/slope),1.);
 }`);
 gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error('Display shader unavailable');
 gl.useProgram(program);
 const uniform=name=>gl.getUniformLocation(program,name);
 const rect=uniform('rect'),axis=uniform('axis'),gain=uniform('gain'),weight=uniform('weight[0]'),intermediate=uniform('intermediate');
 gl.disable(gl.DITHER);
 // Keep one reusable atlas, including on large desktops with tiny tiles.
 // Two R8 planes and RGBA output use at most 36 MiB of pixel storage.
 const max=Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE),gl.getParameter(gl.MAX_RENDERBUFFER_SIZE),
                    ...gl.getParameter(gl.MAX_VIEWPORT_DIMS));
 const widthLimit=Math.min(max,2048),heightLimit=Math.min(max,3072);
 let input,scratch,temp,previous=[];
 const ids=new WeakMap();
 let serial=0;
 gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);
 gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
 function allocate(tex,w,h){
  gl.bindTexture(gl.TEXTURE_2D,tex);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,w,h,0,gl.RED,gl.UNSIGNED_BYTE,null);
 }
 function release(){
  if(!input)return;
  gl.deleteFramebuffer(temp);gl.deleteTexture(input);gl.deleteTexture(scratch);
  input=scratch=temp=null;previous=[];
  output.width=output.height=1;
 }
 function render(targets,settings){
  let x=0,y=0,row=0,w=0,h=0;
  let parts=[];
  const batches=[parts];
  // Field first, then equal-sized thumbnails. Only a change of source pixels
  // requires an upload. A pan, zoom or slider adjustment reuses the texture.
  for(const target of targets){
   // Contrast-only drags must start with the server-normalized LP image.
   const base=target.current.lp===settings.lp?target.current:target.base;
   const {img,lp,contrast}=base,width=img.naturalWidth,height=img.naturalHeight;
   if(x+width>widthLimit){x=0;y+=row;row=0}
   if(y+height>heightLimit){x=y=row=0;parts=[];batches.push(parts)}
   // Retaining an Image here would retain a detached gallery row on scroll.
   if(!ids.has(img))ids.set(img,++serial);
   // Gaussian variances add. The half-amplitude resolution used by
   // teach_display.lowpass corresponds to sigma=sqrt(ln(2)/(2*pi²))*R.
   const sigma=.187390625*Math.sqrt(Math.max(0,settings.lp**2-lp**2))*width/target.widthA;
   parts.push({target,img,id:ids.get(img),x,y,width,height,sigma,ratio:settings.contrast/contrast});
   x+=width;w=Math.max(w,x);row=Math.max(row,height);h=Math.max(h,y+row);
  }
  if(!w||!h)return;
  if(!input){
   input=gl.createTexture();scratch=gl.createTexture();temp=gl.createFramebuffer();
  }
  if(!previous.length||w>output.width||h>output.height){
   w=Math.max(w,output.width);h=Math.max(h,output.height);
   output.width=w;output.height=h;
   allocate(input,w,h);allocate(scratch,w,h);
   gl.bindFramebuffer(gl.FRAMEBUFFER,temp);
   gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,scratch,0);
   if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('Missing WebGL target');
   previous=[];
  }
  for(const batch of batches)draw(batch,output.height);
 }
 function draw(parts,h){
  gl.bindTexture(gl.TEXTURE_2D,input);
  let changed=false;
  parts.forEach(({x,y,img,id},i)=>{
   if(previous[i]?.id===id&&previous[i].x===x&&previous[i].y===y)return;
   gl.texSubImage2D(gl.TEXTURE_2D,0,x,y,gl.RED,gl.UNSIGNED_BYTE,img);
   changed=true;
  });
  if(changed&&gl.getError()!==gl.NO_ERROR)throw Error('Display texture unavailable');
  previous=parts.map(({id,x,y})=>({id,x,y}));
  const weights=new Float32Array(7);
  function pass({x,y,width,height,sigma,ratio},first){
   const step=sigma<.3?0:Math.max(1,sigma*.5);
   if(step){
    let sum=weights[0]=1;
    for(let j=1;j<=6;j++)sum+=2*(weights[j]=Math.exp(-.5*(j*step/sigma)**2));
    for(let j=0;j<=6;j++)weights[j]/=sum;
    gl.uniform1fv(weight,weights);
   }
   gl.uniform2f(axis,first?step:0,first?0:step);
   gl.uniform4f(rect,x,y,width,height);
   gl.uniform1f(gain,first?1:ratio);
   gl.viewport(x,first?y:h-y-height,width,height);
   gl.drawArrays(gl.TRIANGLES,0,3);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER,temp);
  gl.uniform1i(intermediate,1);
  for(const p of parts)if(p.sigma>=.3)pass(p,true);
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  gl.uniform1i(intermediate,0);
  for(const p of parts){
   gl.bindTexture(gl.TEXTURE_2D,p.sigma>=.3?scratch:input);
   pass(p,false);
  }
  for(const {target,x,y,width,height} of parts){
   const c=target.surface;
   if(c.width!==width||c.height!==height){c.width=width;c.height=height}
   c.getContext('2d',{alpha:false}).drawImage(output,x,y,width,height,0,0,width,height);
  }
 }
 render.release=release;
 render.supports=img=>img.naturalWidth<=widthLimit&&img.naturalHeight<=heightLimit;
 return render;
}

// Keep transport settings fixed while dragging, including speculative rows.
// A surface belongs to exactly one source, position and crop width. Reuse
// the least-filtered decoded image for that view until its identity changes.
function createDisplayPreview(field,offline,drawField,commit){
 const status=document.getElementById('displayStatus');
 const shown=new Set();
 let targets=new WeakMap();
 let settings={lp:0,contrast:1},editing=false,atlas,disabled=offline,frame=0,timer;
 function read(){
  return {lp:+document.getElementById('lp').value,contrast:+document.getElementById('contrast').value};
 }
 function update(){
  // Scrolling, filtering and live hit updates may detach crops before their
  // requested replacements complete. Do not retain their canvas or image.
  for(const t of shown)if(t!==targets.get(field)&&!t.surface.isConnected)clear(t);
  const state=editing?(disabled||(!frame&&!shown.size)?'fallback':'preview'):shown.size?'pending':'idle';
  if(status.dataset.state===state)return;
  status.dataset.state=state;
  status.textContent=({preview:'Preview',pending:'Updating…',fallback:'On release',idle:''})[state];
 }
 function clear(target){
  if(!target?.surface)return;
  const c=target.surface;
  c.remove();c.width=c.height=0;
  target.surface=null;shown.delete(target);
 }
 function removeAll(){
  if(frame){cancelAnimationFrame(frame);frame=0}
  for(const t of shown)clear(t);
  atlas?.release();
  drawField();update();
 }
 function fallback(){
  disabled=true;removeAll();atlas=null;targets=new WeakMap();
 }
 function prepare(box,key){
  const target=targets.get(box);
  if(target&&target.key!==key){clear(target);targets.delete(box);update()}
  return targets.get(box)?.surface;
 }
 function loaded(box,key,img,widthA,rendered=settings){
  if(disabled||!box.isConnected)return;
  const target=targets.get(box)||{key};
  if(target.key!==key)return;
  // The server normally caps fields at 1800 px. A larger source must not
  // displace the gallery, poison the context, or pin a giant image in memory.
  if(Math.max(img.naturalWidth,img.naturalHeight)>2048){prepare(box,null);return}
  const current={img,lp:rendered.lp,contrast:rendered.contrast};
  if(!target.base||target.base.lp>=current.lp)target.base=current;
  target.current=current;target.widthA=widthA;
  targets.set(box,target);
  if(editing)schedule();else clear(target);
  update();
 }
 function paint(){
  frame=0;
  if(!editing||disabled)return;
  try{
   atlas??=createToneAtlas(fallback);
   const parts=[];
   const next=read();
   for(const box of [field,...document.querySelectorAll('#magnify,.photo,.film button')]){
    const t=targets.get(box);
    if(!t)continue;
    // A tile loaded after filtering may have no sharper source. Do not
    // invent high frequencies. Keep its current pixels until the response.
    if(t.base.lp>next.lp||!atlas.supports(t.current.img)||!atlas.supports(t.base.img)){clear(t);continue}
    if(!t.surface){
     const c=t.surface=document.createElement('canvas');
     c.className='tonePreview';c.setAttribute('aria-hidden','true');
     if(box!==field)box.append(c);
     shown.add(t);
    }
    parts.push(t);
   }
   atlas(parts,next);
   update();
   drawField();
  }catch{fallback()}
 }
 function schedule(){
  if(!frame&&!disabled)frame=requestAnimationFrame(paint);
 }
 function reset(){
  clearTimeout(timer);editing=false;settings=read();
  removeAll();
 }
 function finish(){
  clearTimeout(timer);
  if(!editing)return;
  if(frame){cancelAnimationFrame(frame);paint()}
  // Each 2D surface has its own copy. Keep it visible while the exact
  // request runs, and immediately release the WebGL storage and upload IDs.
  atlas?.release();
  settings=read();editing=false;update();commit();
 }
 function input(settle){
  clearTimeout(timer);
  const next=read();
  editing=settings.lp!==next.lp||settings.contrast!==next.contrast;
  if(!editing){removeAll();return}
  schedule();update();
  if(settle)timer=setTimeout(finish,180);
 }
 return {prepare,loaded,input,finish,reset,update,
  get settings(){return settings},
  get editing(){return editing},
  fieldImage:()=>targets.get(field)?.surface};
}
