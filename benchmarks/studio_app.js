// A pending run owns its own data. Only complete, validated runs can be exported.
const controls=[
  ['upper','上垫杨氏模量 · kPa',30,200,1],['lower','下垫杨氏模量 · kPa',30,200,1],
  ['mu','摩擦系数',0,.6,.01],['press','压入量 · mm',0,12,.1],['travel','横移量 · mm',0,60,1]
];
const presets=[[120,60,.35,10,60],[120,60,0,10,60],[50,100,.15,8,45],[120,60,.35,10,0]];
let upper=defaults[0], steps=4, last=null, pending=null, worker=null, drag=null, anim=0, startClock=0, painted=0;
const fixed=(x,d=2)=>Number(x).toFixed(d);
const bytes=Uint8Array.from(atob(binary),c=>c.charCodeAt(0));
const workerUrl=URL.createObjectURL(new Blob([$('worker').textContent],{type:'text/javascript'}));

function meshInfo(mesh){
  const x=mesh.nodes_mm, cells=mesh.tetrahedra;
  if(!Array.isArray(x)||x.length<4||x.length>1000||!Array.isArray(cells)||!cells.length||cells.length>3000)
    throw Error('需要 nodes_mm 和 tetrahedra。上限为 1000 个节点、3000 个四面体。');
  for(const p of x){
    if(!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite)||Math.abs(p[0])>70||Math.abs(p[1])>37||p[2]<4||p[2]>70)
      throw Error('节点坐标须位于 X ±70、Y ±37、Z 4–70 mm 范围内。');
  }
  const probes=x.flatMap((p,i)=>p[2]===4?[i]:[]);
  const z=Math.max(...x.map(p=>p[2]));
  if(probes.length<3||probes.length>100||z===4||x.filter(p=>p[2]===z).length<3)
    throw Error('底面 Z=4 mm 需 3–100 个采样点，顶面至少需要 3 个驱动节点。');
  return {probes,faces:surface(mesh)};
}
function surface({nodes_mm:x,tetrahedra:cells}){
  const diff=(a,b)=>a.map((n,i)=>n-b[i]), faces=new Map(), used=new Set(),seen=new Set();
  cells.forEach((t,id)=>{
    if(!Array.isArray(t)||t.length!==4||new Set(t).size!==4||t.some(i=>!Number.isInteger(i)||i<0||i>=x.length))
      throw Error('四面体索引无效，节点从 0 开始编号。');
    const key=t.slice().sort((a,b)=>a-b).join();
    if(seen.has(key))throw Error('存在重复单元。');
    seen.add(key);t.forEach(j=>used.add(j));
    for(const opposite of t){
      const f=t.filter(i=>i!==opposite), k=f.slice().sort((a,b)=>a-b).join();
      if(faces.has(k)){
        if(!faces.get(k))throw Error('同一面属于三个以上单元。');
        faces.set(k,null);continue;
      }
      const [a,b,c]=f.map(i=>x[i]),u=diff(b,a),v=diff(c,a),w=diff(x[opposite],a);
      const volume=u[0]*(v[1]*w[2]-v[2]*w[1])+u[1]*(v[2]*w[0]-v[0]*w[2])+u[2]*(v[0]*w[1]-v[1]*w[0]);
      if(Math.abs(volume)<1e-8)throw Error('检测到零体积单元。');
      if(volume>0)f.reverse();
      faces.set(k,[...f,id]);
    }
  });
  if(used.size!==x.length)throw Error('存在未连接的节点。');
  return [...faces.values()].filter(Boolean);
}
const baseFaces=surface(defaults[1]);
function settings(){return {...Object.fromEntries(controls.map(([id])=>[id,+$(id).value])),steps}}
function dirty(){
  if(worker)return;
  $('check').disabled=true;
  $('notice').textContent=last?'设置已修改，画面和导出仍为上次完整结果。':'请开始求解。';
  $('progress').value=0;
}
function setValue(id,value){
  const slider=$(id+'Slider');slider.value=value;
  $(id).value=slider.value;
}
for(const [id,name,min,max,step] of controls){
  const target=$(id==='travel'||id==='press'?'motion':'materials');
  target.insertAdjacentHTML('beforeend','<label for="'+id+'">'+name+'<input type="number" class="number" id="'+id+'" min="'+min+'" max="'+max+'" step="'+step+'"></label><input aria-label="'+name+'" type="range" id="'+id+'Slider" min="'+min+'" max="'+max+'" step="'+step+'">');
  $(id+'Slider').oninput=e=>{setValue(id,e.target.value);$('preset').value='4';dirty()};
  $(id).oninput=()=>{$('preset').value='4';dirty()};
  $(id).onchange=e=>setValue(id,e.target.value===''?min:e.target.value);
}
function preset(i){$('preset').value=String(i);controls.forEach(([id],j)=>setValue(id,presets[i][j]));dirty()}
function setSteps(n){steps=n;$('fast').setAttribute('aria-pressed',n===4);$('fine').setAttribute('aria-pressed',n===8);dirty()}
function modelName(){return (upper===defaults[0]?'内置':'导入')+' · '+upper.nodes_mm.length+' 节点 / '+upper.tetrahedra.length+' 单元'}
$('preset').onchange=e=>preset(+e.target.value);
$('fast').onclick=()=>setSteps(4);$('fine').onclick=()=>setSteps(8);
$('reset').onclick=()=>{upper=defaults[0];$('model').textContent=modelName();setSteps(4);preset(0);$('err').hidden=true};
function message(s){$('err').hidden=!s;$('err').textContent=s}
function download(file,content,type){
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([content],{type}));link.download=file;link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),5000);
}
$('sample').onclick=()=>download('upper-pad.json',JSON.stringify(upper,null,2),'application/json');
$('import').onclick=()=>$('file').click();
$('file').onchange=async e=>{
  const file=e.target.files[0];e.target.value='';
  if(!file)return;
  try{
    if(file.size>1000000)throw Error('网格文件超过 1 MB。');
    const {nodes_mm,tetrahedra}=JSON.parse(await file.text());
    const mesh={nodes_mm,tetrahedra};meshInfo(mesh);
    if(worker)throw Error('请在求解完成后重新导入。');
    upper=mesh;$('model').textContent=modelName();message('');dirty();
  }catch(err){message('导入失败，原模型已保留。'+err.message)}
};
const names=['time_s','normal_n','shear_x_n','min_gap_mm','active','remapped','travel_mm','press_mm'];
$('csv').onclick=()=>{
  const {upper,lower,mu,press,travel,steps}=last.settings;
  const values=[upper,lower,mu,press,travel,steps];
  const lines=[[...names,'upper_kpa','lower_kpa','mu','max_press_mm','max_travel_mm','substeps'].join(','),...last.trace.map(r=>[...r,...values].join(','))];
  download('contact-trace.csv',lines.join('\r\n'),'text/csv');
};
$('json').onclick=()=>download('contact-run.json',JSON.stringify({
  schema:1,synthetic:true,wasm_sha256:solverHash,solver:'XPBD',elasticity:'stable_neo_hookean',
  poisson:0.25,density_kg_m3:1000,gravity_m_s2:0,damping_s_inv:35,iterations:8,dt_s:.002,
  settings_units:{upper:'kPa',lower:'kPa',press:'mm',travel:'mm',steps:'substeps per frame'},
  fields_units:{x:'mm',vm:'kPa',f:'N on lower pad'},trace_columns:names,...last
}),'application/json');

// Only include selected scalar fields. Imported mesh contents and file names stay local.
function feedbackReport(run){
  const p=run.settings,s=run.summary,m=run.bodies[0],t=run.step_check;
  return [
    '# Softbody Studio · Preview 1',
    '',
    '请先审阅并删除敏感参数，再粘贴到项目 Issues。此文件不会自动上传。',
    'Review before sharing. Only the last completed run is summarized.',
    '',
    '- 使用场景 / Task',
    '- 操作与预期 / Steps and expected result',
    '- 实际结果或阻碍 / Observed result or blocker',
    '- 系统与浏览器 / OS and browser',
    '- 最想改进的一件事 / Most useful improvement',
    '',
    '## 上次完整工况 / Last completed run',
    '',
    '- Synthetic data, XPBD, stable Neo-Hookean, 8 iterations',
    '- Upper pad '+(m===defaults[0]?'built-in':'imported')+', '+m.nodes_mm.length+' nodes, '+m.tetrahedra.length+' tetrahedra',
    '- E upper / lower (kPa) '+p.upper+' / '+p.lower+', μ '+p.mu,
    '- Press / travel (mm) '+p.press+' / '+p.travel+', substep (ms) '+2/p.steps,
    '- Peak normal / mean sliding X (N) '+fixed(s.peak_n,5)+' / '+fixed(s.mean_slide_x_n,5),
    '- Max frame-end penetration (µm) '+fixed(s.max_end_penetration_um,5),
    t?'- Step check RMS normal / X (N) '+fixed(t.normal_rms_n,5)+' / '+fixed(t.shear_x_rms_n,5):'- Step check not run',
    '- Wasm SHA-256 '+solverHash,''
  ].join('\n');
}
$('feedback').onclick=()=>download('studio-feedback.md',feedbackReport(last),'text/markdown;charset=utf-8');
function lock(busy){
  for(const el of document.querySelectorAll('aside input,aside button,aside select'))el.disabled=busy&&el.id!=='cancel';
  $('run').hidden=busy;$('cancel').hidden=!busy;
  for(const id of ['play','slider','csv','json','feedback'])$(id).disabled=busy||!last;
  $('move').disabled=busy;
  $('check').disabled=busy||!sameCase(last,settings())||steps!==last.settings.steps;
  $('status').textContent=busy?'● 本机求解中':last?'● 本机求解完成':'本机就绪';
}
function sameCase(run,p){
  return !!run && run.bodies[0]===upper && controls.every(([key])=>run.settings[key]===p[key]);
}
function compareSteps(a,b){
  const [coarse,fine]=a.settings.steps===4?[a,b]:[b,a];
  const rms=j=>Math.sqrt(a.trace.reduce((s,r,i)=>s+(r[j]-b.trace[i][j])**2,0)/a.trace.length);
  return {peak_delta_n:fine.summary.peak_n-coarse.summary.peak_n,
    normal_rms_n:rms(1),shear_x_rms_n:rms(2),previous_steps:a.settings.steps,previous_trace:a.trace};
}
$('check').onclick=()=>{
  if(worker||!sameCase(last,settings()))return;
  setSteps(last.settings.steps===4?8:4);begin();
};
function stop(reason){
  if(worker)worker.terminate();
  worker=null;pending=null;
  if(sameCase(last,settings()))setSteps(last.settings.steps);
  lock(false);
  $('progress').value=0;
  if(last){data=last;frame=70;show()}
  else {data=null;cv.getContext('2d').clearRect(0,0,cv.width,cv.height);chart.getContext('2d').clearRect(0,0,chart.width,chart.height);
    hits=[];for(const id of ['normal','shear','stress','active','phase','time','findings','compare','state'])$(id).textContent='—';}
  $('notice').textContent=last?'已恢复上一次完整结果。':'未生成可导出结果。';
  message(reason);
}
function begin(){
  if(worker)return;
  pause();message('');
  try{
    const {probes,faces}=meshInfo(upper),opts=settings();
    if(probes.some(i=>upper.nodes_mm[i][0]+opts.travel>70))throw Error('横移将超出下垫右侧，请缩短位移或调整上垫。');
    pending={settings:opts,bodies:[upper,defaults[1]],boundary:[faces,baseFaces],trace:[],
             scenes:[{frames:[],probes}],summary:null};
    const candidate=pending,started=performance.now();
    worker=new Worker(workerUrl);lock(true);
    $('progress').value=0;$('notice').textContent='正在初始化 Rust 求解器…';
    worker.onerror=e=>{if(pending===candidate)stop('求解器运行失败。'+e.message)};
    worker.onmessage=event=>{
      if(pending!==candidate)return;
      const m=event.data;
      if(m.error){stop('工况未通过求解检查。可减小位移或缩小子步。'+m.error);return}
      pending.trace.push(...m.trace);pending.scenes[0].frames.push(m.frame);
      data=pending;frame=m.i;$('progress').value=frame+1;
      if(frame!==160){
        if(!frame||performance.now()-painted>45){
          $('notice').textContent='已计算 '+(frame*5+1)+' / 801 帧';show();painted=performance.now();
        }
        return;
      }
      const trace=pending.trace;
      const peak=Math.max(...trace.map(v=>v[1])), penetration=Math.max(0,...trace.map(v=>-v[3]))*1000;
      const mean=trace.slice(300,401).reduce((a,v)=>a+v[2],0)/101;
      if(trace.length!==801||pending.scenes[0].frames.length!==161||trace.some(r=>!r.every(Number.isFinite))){
        stop('采样不完整，已撤销该次结果。');return;
      }
      const previous=last?.summary;
      pending.summary={peak_n:peak,max_end_penetration_um:penetration,mean_slide_x_n:mean,release_n:trace.at(-1)[1]};
      if(sameCase(last,opts)&&opts.steps!==last.settings.steps)pending.step_check=compareSteps(last,pending);
      pending.comparison=previous?'较上一工况，峰值法向力变化 '+fixed(peak-previous.peak_n)+' N，横移段平均切向力变化 '+fixed(mean-previous.mean_slide_x_n)+' N。':'点击步长复核，用另一物理子步重算并对比力曲线。';
      const elapsed=(performance.now()-started)/1000;
      last=pending;pending=null;worker.terminate();worker=null;lock(false);
      $('notice').textContent='求解耗时 '+fixed(elapsed)+' s · 801 帧 · '+fixed(2/opts.steps)+' ms 子步';
      frame=70;show();
    };
    worker.postMessage({bytes,bodies:pending.bodies,settings:opts});
  }catch(err){stop(err.message)}
}
$('run').onclick=begin;$('cancel').onclick=()=>stop('');
function graph(){
  const [g,w,h]=prepare(chart),rows=data.trace;
  const reference=data.step_check?.previous_trace,all=reference?rows.concat(reference):rows;
  const hi=Math.max(10,Math.ceil(Math.max(...all.map(r=>r[1]))/10)*10);
  const lo=Math.min(0,Math.floor(Math.min(...all.map(r=>r[2]))));
  const x=t=>33+t/1.6*(w-48),y=v=>h-23-(h-34)*(v-lo)/(hi-lo);
  g.font='11px Consolas';g.fillStyle='#a9bfce';g.textAlign='right';
  for(const v of [0,hi/2,hi]){line(g,[33,y(v)],[w-15,y(v)],'#31495b');g.fillText(v,27,y(v)+4)}
  g.textAlign='center';for(const t of [0,.4,.8,1.2,1.6])g.fillText(t+'s',x(t),h-4);
  const t=frame/100;line(g,[x(t),5],[x(t),h-20],'#cedde5');
  for(const [j,c] of [[1,'#55e2cf'],[2,'#ffba71']]){
    if(reference){
      g.save();g.setLineDash([5,4]);g.globalAlpha=.75;g.strokeStyle=c;
      g.beginPath();reference.forEach(r=>g.lineTo(x(r[0]),y(r[j])));g.stroke();g.restore();
    }
    g.beginPath();rows.forEach(r=>g.lineTo(x(r[0]),y(r[j])));g.strokeStyle=c;g.lineWidth=2;g.stroke();
    g.beginPath();g.arc(x(t),y(rows[frame*5][j]),3,0,Math.PI*2);g.fillStyle=c;g.fill();
  }
}
function show(){
  if(!data)return;
  const r=data.scenes[0].frames[frame],p=data.settings,s=data.summary;
  $('slider').value=frame;$('time').textContent=fixed(r.time_s)+' s';
  $('phase').textContent=frame<20?'压入':frame<40?'保持':frame<100?'横移':frame<120?'静置':frame<140?'抬起':'释放';
  $('normal').textContent=fixed(r.normal_n);$('shear').textContent=fixed(r.shear_n);
  $('stress').textContent=fixed(Math.max(...r.parts.flatMap(q=>q.vm)));
  $('active').textContent=r.active+' / '+r.f.length;
  $('state').textContent=s?'完成 · μ '+p.mu:'求解中';
  $('findings').textContent=s?(s.peak_n<1e-6?'全程未检测到接触力。':'法向峰值 '+fixed(s.peak_n)+' N，0.6–0.8 s 平均切向力 '+fixed(s.mean_slide_x_n)+' N。')+
    '最大帧末穿透 '+fixed(s.max_end_penetration_um)+' µm。'+(s.release_n<1e-6?'卸载后接触力归零。':'卸载后仍有接触力。'):
    '横移 '+fixed(r.travel_mm,1)+' mm，已有 '+r.remapped+' 个采样点相对初始配对换面。';
  const test=data.step_check;
  $('compare').textContent=!s?'计算结束后可以导出完整结果。':!test?data.comparison:
    '虚线为 '+fixed(2/test.previous_steps)+' ms。细步减粗步，法向峰值差 '+fixed(test.peak_delta_n,3)+' N。法向 / 切向均方根差 '+fixed(test.normal_rms_n,3)+' / '+fixed(test.shear_x_rms_n,3)+' N。';
  $('tip').style.display='none';render();graph();
}
function pause(){cancelAnimationFrame(anim);anim=0;$('play').textContent='▶ 播放'}
function play(t){
  frame=clamp(Math.floor((t-startClock)*Number($('speed').value)/10),0,160);show();
  if(frame===160)pause();else anim=requestAnimationFrame(play);
}
$('play').onclick=()=>{if(anim)return pause();if(frame===160)frame=0;
  $('speed').onchange();$('play').textContent='Ⅱ 暂停';anim=requestAnimationFrame(play)};
$('speed').onchange=()=>{startClock=performance.now()-10*frame/Number($('speed').value)};
$('slider').oninput=e=>{pause();frame=Number(e.target.value);show()};
chart.onclick=e=>{if(worker||!data)return;pause();frame=clamp(Math.round((e.offsetX-33)*160/(chart.clientWidth-48)),0,160);show()};
for(const id of ['mesh','arrows','split','move'])$(id).onclick=()=>{
  $(id).setAttribute('aria-pressed',String(!enabled(id)));show();
  if(id==='move'){cv.style.cursor=enabled(id)?'move':'grab';$('notice').textContent=enabled(id)?'向右增加横移，向下增加压入，松开后求解。':'拖动旋转，滚轮缩放。'}
};
$('home').onclick=()=>{yaw=.55;pitch=.54;zoom=1;show()};$('top').onclick=()=>{yaw=0;pitch=1.5707;zoom=1;show()};
cv.onpointerdown=e=>{
  if(enabled('move')&&worker)return;
  cv.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,yaw,pitch,move:enabled('move'),p:settings()};
  $('tip').style.display='none';
};
cv.onpointerup=()=>{const load=drag?.move&&drag.changed;drag=null;if(load)begin()};
cv.onlostpointercapture=()=>drag=null;cv.onpointerleave=()=>$('tip').style.display='none';
cv.onpointermove=e=>{
  if(drag){
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(drag.move){
      if(Math.abs(dx)+Math.abs(dy)<3)return;
      setValue('travel',drag.p.travel+dx*.18);setValue('press',drag.p.press+dy*.045);
      drag.changed=true;$('preset').value='4';
      $('tip').textContent='压入 '+$('press').value+' mm  /  横移 '+$('travel').value+' mm';
      $('tip').style.cssText='display:block;left:20px;top:64px';return;
    }
    yaw=drag.yaw+dx*.009;pitch=clamp(drag.pitch+dy*.008,.12,1.5707);if(data)render();return;
  }
  const x=e.offsetX,y=e.offsetY,tip=$('tip');tip.style.display='none';
  for(let j=hits.length-1;j>=0;j--){
    const {a,b,c,id,k,v}=hits[j];
    if(cross(a,b,x,y)<=0&&cross(b,c,x,y)<=0&&cross(c,a,x,y)<=0){
      tip.textContent=(k?'下垫':'上垫')+'  #'+id+'　'+fixed(v,3)+' kPa';
      tip.style.cssText='display:block;left:'+Math.min(x+12,cv.clientWidth-202)+'px;top:'+Math.max(0,y-48)+'px';break;
    }
  }
};
cv.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.55,3);show()};
new ResizeObserver(show).observe(cv);
$('model').textContent=modelName();preset(0);begin();
