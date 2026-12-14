// node benchmarks/test_studio.cjs studio [sliding-pad/trace.csv]
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {createHash} = require('node:crypto');
const solve = require('./studio_engine.js');
const folder = process.argv[2] || 'studio';
const page = readFileSync(join(folder, 'Softbody-Studio.html'), 'utf8');
const [,binary,hash,mesh] = page.match(/const binary='([^']+)',solverHash='([^']+)',defaults=(.*);/);
const bodies = JSON.parse(mesh);
const bytes = Buffer.from(binary, 'base64');
assert.equal(createHash('sha256').update(bytes).digest('hex'), hash);
for (const file of ['studio_engine.js','studio_app.js','pad_renderer.js']) {
  const source = readFileSync(join(__dirname,file),'utf8').replaceAll('\r\n','\n');
  assert.ok(page.replaceAll('\r\n','\n').includes(source), file+' is stale');
}
const native = process.argv[3] && readFileSync(process.argv[3], 'utf8').trim()
  .split('\n').slice(1).map(line=>line.split(',').map(Number));

async function run(mu,steps){
  const settings = {upper:120,lower:60,mu,press:10,travel:60,steps};
  const trace = [];
  let count = 0;
  await solve({bytes,bodies,settings}, msg=>{
    assert.equal(msg.i,count++);
    trace.push(...msg.trace);
    const {parts,f,normal_n,shear_n,time_s} = msg.frame;
    assert.ok(Math.abs(time_s-msg.i/100)<1e-12);
    assert.equal(f.length,16);
    assert.ok(Math.abs(f.reduce((sum,v)=>sum-v[2],0)-normal_n)<1e-9);
    assert.ok(Math.abs(f.reduce((sum,v)=>sum+v[0],0)-shear_n)<1e-9);
    parts.forEach(({x,vm},i)=>{
      assert.equal(x.length,bodies[i].nodes_mm.length);
      assert.equal(vm.length,bodies[i].tetrahedra.length);
      assert.ok(vm.every(v=>v>=0 && Number.isFinite(v)));
    });
  });
  assert.equal(count,161);
  assert.equal(trace.length,801);
  assert.ok(Math.abs(trace.at(-1)[1])<1e-9);
  assert.ok(trace.some(r=>r[1]>20));
  assert.ok(trace.every(r=>Math.abs(r[2])<=mu*r[1]+1e-8));
  const ref = native && native.filter(r=>r[0]===mu && r[1]===2/steps);
  if(ref)assert.equal(ref.length,trace.length);
  let error = 0;
  trace.forEach((r,i)=>{
    assert.ok(r.every(Number.isFinite));
    if(!ref)return;
    const expected = ref[i];
    error = Math.max(error,Math.abs(r[1]-expected[5]),Math.abs(r[2]-expected[6]));
    for(const [j,k] of [[0,2],[6,3],[7,4],[3,8],[4,7]]){
      assert.ok(Math.abs(r[j]-expected[k])<1e-8,'sample '+i+' column '+j);
    }
  });
  assert.ok(error<1e-8);
  console.log({mu,steps,peak:Math.max(...trace.map(r=>r[1])),maxForceErrorN:ref?error:null});
}
(async()=>{
  for(const mu of [0.35,0])for(const steps of [4,8])await run(mu,steps);
})().catch(error=>{console.error(error);process.exitCode=1});
