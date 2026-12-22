'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('data').textContent);
$('data').remove();
const form=$('chooser'),project=$('project'),list=$('project-list');
const jobs={particles:'Particles',micrographs:'Aligned micrographs',denoised:'Denoised micrographs',metrics:'Particle metrics'};
const jobKeys=Object.keys(jobs);
const count=n=>n.toLocaleString('en-US');
const node=(tag,text)=>{const el=document.createElement(tag);el.textContent=text;return el};
const internal=url=>url==='/'||typeof url==='string'&&/^\/review\/[0-9a-f]{24}\/$/.test(url);
for(const key of ['project',...jobKeys,'diameter','alignment','preview_fields','review_name']){
 const value=data.defaults[key];
 if(value!=null)$(key).value=value;
}
$('read_only').checked=data.read_only||data.defaults.read_only;
$('read_only').disabled=data.read_only;

async function post(operation,payload={}){
 const response=await fetch('/'+operation,{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({token:data.token,...payload})});
 const reply=await response.json();
 if(!response.ok||reply.error)throw new Error(reply.error||'Request failed. Check the server and retry.');
 return reply;
}

// A failed project lookup must leave manual project IDs usable.
let projects=[],notice='',highlight=-1;
function projectNote(){
 const selected=projects.find(p=>p.project===project.value.trim().toUpperCase());
 $('projectNote').textContent=selected?.title||notice;
}
function hideProjects(){
 list.hidden=true;
 project.setAttribute('aria-expanded','false');
 project.removeAttribute('aria-activedescendant');
 highlight=-1;
}
function chooseProject(id){
 project.value=id;
 project.setCustomValidity('');
 projectNote();hideProjects();invalidate();
 $('particles').focus();
}
function showProjects(query=''){
 hideProjects();
 list.replaceChildren();
 list.dataset.query=query;
 const term=query.trim().toLowerCase();
 for(const p of projects){
  const text=p.title?p.project+' · '+p.title:p.project;
  if(!text.toLowerCase().includes(term))continue;
  const item=node('div',text);
  item.id='project-option-'+p.project;
  item.setAttribute('role','option');
  item.onmousedown=e=>e.preventDefault();
  item.onclick=()=>chooseProject(p.project);
  list.append(item);
 }
 if(!list.childElementCount)list.append(node('small',notice||'No match. You can still enter a project ID.'));
 list.hidden=false;
 project.setAttribute('aria-expanded','true');
}
async function refreshProjects(){
 $('reloadProjects').disabled=true;
 projects=[];notice='Loading projects…';projectNote();
 if(!list.hidden)showProjects(list.dataset.query);
 try{
  const answer=await post('projects');
  projects=answer.projects;
  notice=projects.length?'':'No projects listed. Enter a project ID.';
 }catch{
  notice='Project list unavailable. Enter an ID or try Refresh.';
 }
 $('reloadProjects').disabled=false;
 projectNote();
 if(!list.hidden)showProjects(list.dataset.query);
}
$('reloadProjects').onclick=refreshProjects;
$('show-projects').onclick=()=>{
 project.focus();
 if(list.hidden)showProjects();else hideProjects();
};
project.oninput=()=>{
 if(/^p\d+$/i.test(project.value))project.value=project.value.toUpperCase();
 projectNote();showProjects(project.value);
};
project.onkeydown=e=>{
 if(e.isComposing)return;
 if(e.key==='Escape'&&!list.hidden){e.preventDefault();hideProjects();return}
 if(e.key==='Enter'&&!list.hidden){
  const options=list.querySelectorAll('[role=option]');
  if(highlight>=0||options.length===1&&!/^p?\d+$/i.test(project.value.trim())){
   e.preventDefault();options[Math.max(0,highlight)].click();return;
  }
  hideProjects();
 }
 if(!['ArrowDown','ArrowUp'].includes(e.key))return;
 e.preventDefault();
 if(list.hidden)showProjects(project.value);
 const choices=list.querySelectorAll('[role=option]');
 if(!choices.length)return;
 if(highlight>=0)choices[highlight].setAttribute('aria-selected','false');
 highlight=e.key==='ArrowDown'?(highlight+1)%choices.length:highlight<=0?choices.length-1:highlight-1;
 choices[highlight].setAttribute('aria-selected','true');
 project.setAttribute('aria-activedescendant',choices[highlight].id);
 choices[highlight].scrollIntoView({block:'nearest'});
};
$('project-field').onfocusout=e=>{if(!$('project-field').contains(e.relatedTarget))hideProjects()};
document.addEventListener('pointerdown',e=>{if(!$('project-field').contains(e.target))hideProjects()});

function settings(){
 const values={project:project.value.trim().toUpperCase(),alignment:$('alignment').value,
  diameter:$('diameter').valueAsNumber,preview_fields:$('preview_fields').valueAsNumber||null,
  read_only:$('read_only').checked,review_name:$('review_name').value.trim()};
 for(const key of jobKeys)values[key]=$(key).value.trim();
 return values;
}
function status(message,busy=false){
 $('sourceStatus').classList.toggle('busy',busy);
 $('sourceStatus').textContent=message;
 $('sourceError').textContent='';
}
function fail(error){
 status('');
 $('sourceError').textContent=error.message;
}
let version=0,checked=null;
function invalidate(){
 version++;checked=null;
 $('checkSource').disabled=false;
 $('checkSource').classList.add('action');
 $('openReview').disabled=true;
 $('openReview').classList.remove('action');
 for(const key of jobKeys)$('choices-'+key).replaceChildren();
 status('Check compatible outputs before loading images.');
}
function outputChanged(){
 if(!checked)return;
 const waiting=Object.keys(checked.outputs).some(key=>!$('output-'+key).value);
 const limit=checked.settings.preview_fields;
 const scope=limit?'First '+count(limit)+' occupied micrograph'+(limit===1?'':'s'):'All occupied micrographs';
 status(waiting?'Choose the compatible output for each job.':'Sources checked · '+scope);
 $('openReview').disabled=waiting;
 $('openReview').classList.toggle('action',!waiting);
}
form.oninput=e=>{
 if(!e.target.closest('.output')){
  e.target.setCustomValidity('');
  invalidate();
 }
};
function showOutputs(values,outputs){
 for(const key of jobKeys){
  if(!values[key])continue;
  const choices=outputs[key];
  if(!choices?.length)throw new Error('No compatible output for '+jobs[key]+'.');
  const select=document.createElement('select');
  select.required=choices.length>1;
  select.id='output-'+key;
  select.setAttribute('aria-label',jobs[key]+' output');
  if(choices.length>1)select.add(new Option('Choose output…',''));
  for(const {endpoint,count:n} of choices){
   const text=endpoint+(n==null?'':' · '+count(n)+' rows');
   select.add(new Option(text,endpoint));
  }
  if(choices.some(c=>c.endpoint===values[key]))select.value=values[key];
  select.onchange=outputChanged;
  $('choices-'+key).replaceChildren(select);
 }
 checked={settings:values,outputs};
 $('checkSource').classList.remove('action');
 outputChanged();
}
form.onsubmit=async e=>{
 e.preventDefault();
 hideProjects();
 if($('checkSource').disabled)return;
 invalidate();
 const values=settings();
 if(!/^P?[1-9]\d*$/.test(values.project))project.setCustomValidity('Choose a project or enter an ID such as P1.');
 if(values.diameter<=0)$('diameter').setCustomValidity('Enter a positive diameter in Å.');
 if(!form.reportValidity())return;
 const request=version;
 $('checkSource').disabled=true;
 status('Checking job outputs…',true);
 try{
  const answer=await post('check-source',{settings:values});
  if(version!==request)return;
  showOutputs(values,answer.outputs);
 }catch(error){if(version===request){invalidate();fail(error)}}
 finally{if(version===request)$('checkSource').disabled=false}
};
$('openReview').onclick=async()=>{
 if(!checked||$('openReview').disabled||!form.reportValidity())return;
 const values=settings();
 if(JSON.stringify(values)!==JSON.stringify(checked.settings)){invalidate();return}
 const revisions={};
 for(const [key,choices] of Object.entries(checked.outputs)){
  const endpoint=values[key]=$('output-'+key).value;
  revisions[key]=choices.find(choice=>choice.endpoint===endpoint)?.revision;
 }
 $('inputs').disabled=true;
 $('openReview').disabled=$('checkSource').disabled=true;
 status('Loading particles and checking the first crops…',true);
 try{
  const {url}=await post('open-review',{settings:values,revisions});
  if(!internal(url))throw new Error('Invalid review address.');
  location.assign(url);
 }catch(error){
  $('inputs').disabled=false;
  $('openReview').disabled=$('checkSource').disabled=false;
  fail(error);
 }
};

function reviewCount(){
 const total=$('reviewList').childElementCount;
 $('reviews').hidden=$('reviewLink').hidden=!total;
 $('reviewLink').textContent='Active reviews ('+total+')';
}
function reviewRow(review){
 if(!internal(review.url))return;
 const row=document.createElement('div'),details=document.createElement('div');
 row.className='review';
 details.append(node('strong',review.name),node('p',count(review.particles)+' particles · '+
  count(review.fields)+' micrographs'+(review.read_only?' · Read-only':'')));
 const resume=node('a','Resume');
 resume.href=review.url;
 row.append(details,resume);
 $('reviewList').append(row);
 if(review.url==='/')return;
 const close=node('button','Close');
 close.onclick=async()=>{
  if(!confirm('Close '+review.name+' for all tabs? Saved decisions will be kept.'))return;
  close.disabled=true;
  $('reviewError').textContent='';
  try{
   const result=await post('close-review',{id:review.id});
   if(!result.closed)throw new Error('Could not close the review.');
   row.remove();reviewCount();
  }catch(error){$('reviewError').textContent=error.message;close.disabled=false}
 };
 row.append(close);
}
for(const review of data.reviews)reviewRow(review);
reviewCount();invalidate();refreshProjects();
window.addEventListener('pageshow',event=>{if(event.persisted)location.reload()});
