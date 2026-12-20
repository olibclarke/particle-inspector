'use strict';
// PC01 pairs a UTF-8 control header with little-endian numerical buffers.
// Restore normal arrays for the existing gallery, optional values and JSON exports.
const inspectorWire=(()=>{
 const mime='application/vnd.particle-inspector.v1', magic=0x31304350;
 const littleEndian=new Uint8Array(new Uint16Array([1]).buffer)[0]===1;
 const kinds=new Map(Object.entries({u1:Uint8Array,i1:Int8Array,u2:Uint16Array,i4:Int32Array,
  f4:Float32Array,f8:Float64Array,bool:Uint8Array,uid:BigUint64Array,xy5:Int32Array,xy64:Float64Array}));
 function decode(buffer){
  const view=new DataView(buffer);
  if(buffer.byteLength<8||view.getUint32(0,true)!==magic)throw new Error('Invalid data response.');
  const size=view.getUint32(4,true),start=8+Math.ceil(size/8)*8;
  if(!size||start>buffer.byteLength)throw new Error('Truncated data response.');
  const header=new TextDecoder('utf-8',{fatal:true}).decode(new Uint8Array(buffer,8,size));
  return JSON.parse(header,(_,v)=>{
   if(!Array.isArray(v?.$pc)||Object.keys(v).length!==1)return v;
   const [offset,kind,count]=v.$pc,Type=kinds.get(kind);
   if(!Type||!Number.isSafeInteger(offset)||offset<0||offset%8||!Number.isSafeInteger(count)||count<0||
      start+offset+count*Type.BYTES_PER_ELEMENT>buffer.byteLength)throw new Error('Invalid numerical array.');
   const width=Type.BYTES_PER_ELEMENT;
   if(!littleEndian&&width>1){
    const raw=new Uint8Array(buffer,start+offset,count*width);
    for(let i=0;i<raw.length;i+=width)raw.subarray(i,i+width).reverse();
   }
   const a=new Type(buffer,start+offset,count);
   if(kind==='uid')return Array.from(a,String);
   if(kind==='bool')return Array.from(a,Boolean);
   if(kind==='xy5'||kind==='xy64'){
    if(count%2)throw new Error('Incomplete coordinates.');
    const scale=kind==='xy5'?100000:1,pairs=new Array(count/2);
    for(let j=0;j<pairs.length;j++)pairs[j]=[a[j*2]/scale,a[j*2+1]/scale];
    return pairs;
   }
   const out=new Array(count);
   for(let i=0;i<count;i++)out[i]=Number.isFinite(a[i])?a[i]:null;
   return out;
  });
 }
 function post(path,payload,binary){
  const headers={'Content-Type':'application/json'};
  let tail;
  if(binary&&path==='save'&&payload.patch?.packedLabels instanceof Uint8Array){
   const {packedLabels,...patch}=payload.patch;
   tail=packedLabels;payload={...payload,patch};
  }else if(binary&&path==='star'&&payload.rows.length>=256){
   const {rows,...settings}=payload;
   const values=new DataView(new ArrayBuffer(rows.length*4));
   rows.forEach((i,j)=>{
    if(!Number.isInteger(i)||i<0||i>0xffffffff)throw new Error('Invalid particle row.');
    values.setUint32(j*4,i,true);
   });
   tail=values;payload=settings;
  }
  const json=JSON.stringify(payload);
  if(!tail)return {method:'POST',headers,body:json};
  const head=new TextEncoder().encode(json),prefix=new DataView(new ArrayBuffer(8));
  prefix.setUint32(0,magic,true);prefix.setUint32(4,head.byteLength,true);
  headers['Content-Type']=mime;
  return {method:'POST',headers,body:new Blob([prefix,head,tail],{type:mime})};
 }
 async function read(response){
  if(response.headers.get('Content-Type')?.split(';')[0]===mime)return decode(await response.arrayBuffer());
  const value=await response.json();
  if(!response.ok)throw new Error(value.error||'Request failed');
  return value;
 }
 return {mime,read,decode,post};
})();
