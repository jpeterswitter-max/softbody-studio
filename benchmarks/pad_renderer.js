const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const palette=[[37,82,181],[23,143,227],[35,207,189],[190,228,105],[255,186,66],[239,85,67]];
function color(stress){
 const x=clamp(stress/6,0,5),i=Math.min(4,Math.floor(x));
 return 'rgb('+palette[i].map((v,j)=>Math.round(v+(palette[i+1][j]-v)*(x-i))).join(',')+')';
}
function prepare(c){
 const w=c.clientWidth,h=c.clientHeight,d=Math.min(devicePixelRatio||1,2);
 if(c.width!==Math.round(w*d)||c.height!==Math.round(h*d)){c.width=Math.round(w*d);c.height=Math.round(h*d)}
 const g=c.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);
 return [g,w,h];
}
function line(g,a,b,col,width=1){
 g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.strokeStyle=col;g.lineWidth=width;g.stroke();
}
function arrow(g,a,b,col,width=2){
 const angle=Math.atan2(b[1]-a[1],b[0]-a[0]);
 line(g,a,b,col,width);g.beginPath();g.moveTo(b[0],b[1]);
 for(const t of [-.5,.5])g.lineTo(b[0]-8*Math.cos(angle+t),b[1]-8*Math.sin(angle+t));
 g.fillStyle=col;g.closePath();g.fill();
}
const cross=(a,b,x,y)=>(b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]);
function render(){
 const [g,w,h]=prepare(cv),s=data.scenes[scene],r=s.frames[frame];
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 const lift=enabled('split')?26:0,scale=zoom*Math.min(w/183,(h-80)/(lift+132));
 function project([x,y,z],shift=0){
  const depth=sy*x-cy*y,up=z+shift-lift/2;
  return [w/2+scale*(cy*x+sy*y),h*.49+scale*(sp*depth-cp*up),depth*cp+up*sp];
 }
 g.save();
 for(let i=-170;i<=170;i+=10){
  const col=i%50===0?'#365b7359':'#34526743';
  line(g,project([i,-160,-28.3]),project([i,160,-28.3]),col);
  line(g,project([-160,i,-28.3]),project([160,i,-28.3]),col);
 }
 g.restore();hits=[];
 const coords=r.parts.map((p,i)=>p.x.map(x=>project(x,i?0:lift)));
 for(const k of [1,0]){
  const tris=[];
  for(const [i,j,l,id] of data.boundary[k]){
   const [a,b,c]=[coords[k][i],coords[k][j],coords[k][l]];
   if(cross(a,b,c[0],c[1])>=0)continue;
   tris.push({a,b,c,id,k,d:a[2]+b[2]+c[2],v:r.parts[k].vm[id]});
  }
  tris.sort((a,b)=>a.d-b.d);
  for(const t of tris){
   const {a,b,c}=t;hits.push(t);g.beginPath();g.moveTo(...a.slice(0,2));g.lineTo(...b.slice(0,2));g.lineTo(...c.slice(0,2));g.closePath();
   g.lineJoin='round';g.fillStyle=color(t.v);g.strokeStyle=g.fillStyle;g.lineWidth=1;g.stroke();g.fill();
   if(enabled('mesh')){g.strokeStyle='#07193186';g.lineWidth=.85;g.stroke()}
  }
 }
 if(enabled('arrows'))r.f.forEach((f,i)=>{
  if(-f[2]<1e-6)return;
  const p=r.parts[0].x[s.probes[i]],a=project(p),b=project(p.map((v,j)=>v+7*f[j]));
  g.beginPath();g.arc(a[0],a[1],3.2,0,Math.PI*2);g.fillStyle='#fff';g.fill();
  arrow(g,a,b,'#06182a',4.5);arrow(g,a,b,'#fff8cd',2);
 });
 const origin=[w-62,h-51];g.font='bold 12px Consolas';g.textAlign='center';
 for(const [name,v,col] of [['X',[cy,sp*sy],'#ff947c'],['Y',[sy,-sp*cy],'#74e6ab'],['Z',[0,-cp],'#82c5ff']]){
  const point=n=>origin.map((x,i)=>x+n*v[i]);arrow(g,origin,point(30),col,1.7);
  g.fillStyle=col;g.fillText(name,...point(40).map((x,i)=>x+4*i));
 }
}
