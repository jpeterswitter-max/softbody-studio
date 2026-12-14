// Single-use worker. The UI can cancel a solve without leaving a half-advanced pair.
async function solve({bytes, bodies, settings}, emit) {
  const {instance} = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports;
  function failure(){
    const start=wasm.studio_error();
    if(!start) return new Error('Unable to initialize solver');
    const memory=new Uint8Array(wasm.memory.buffer);
    return new Error(new TextDecoder().decode(memory.subarray(start,memory.indexOf(0,start))));
  }
  const encoded=bodies.flatMap(b=>[b.nodes_mm.length,b.tetrahedra.length,...b.nodes_mm.flat(),...b.tetrahedra.flat()]);
  const ptr=wasm.studio_input(encoded.length);
  if(!ptr)throw new Error('Mesh exceeds worker capacity');
  new Float64Array(wasm.memory.buffer,ptr,encoded.length).set(encoded);
  const {upper,lower,mu,press,travel,steps}=settings;
  if(wasm.studio_start(upper,lower,mu,press,travel,steps)!==0)throw failure();
  const z=Math.min(...bodies[0].nodes_mm.map(p=>p[2]));
  const probes=bodies[0].nodes_mm.flatMap((p,i)=>p[2]===z?[i]:[]);
  const width=bodies.reduce((sum,b)=>sum+3*b.nodes_mm.length+b.tetrahedra.length,3*probes.length);
  for(let i=0;i<=160;i++){
    const count=i?5:1;
    const pos=wasm.studio_step(count);
    if(!pos)throw failure();
    const buffer=new Float64Array(wasm.memory.buffer,pos,count*7+width);
    let cursor=0;
    function take(n){
      const data=Array.from(buffer.subarray(cursor,cursor+n));cursor+=n;
      return data;
    }
    const trace=Array.from({length:count},(_,j)=>[.002*(i*5-count+1+j),...take(7)]);
    const [time_s,normal_n,shear_n,gap_mm,active,remapped,travel_mm,press_mm]=trace.at(-1);
    const parts=bodies.map(b=>({
      x:b.nodes_mm.map(()=>take(3)),vm:take(b.tetrahedra.length)
    }));
    const f=probes.map(()=>take(3));
    emit({i,trace,probes,frame:{time_s,normal_n,shear_n,gap_mm,active,remapped,travel_mm,press_mm,parts,f}});
  }
}
if(typeof module!=='undefined')module.exports=solve;
else self.onmessage=e=>solve(e.data,r=>postMessage(r)).catch(error=>postMessage({error:error.message}));
