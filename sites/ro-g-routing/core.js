// Toy RO-S core (event-driven, router-side waiting lists). Shared by the page and node tuning.
const FLEETS={cpu:{devs:[["C1",90,22],["C2",143,10.3],["C3",100,28.9]],churn:"C3"},gpu:{devs:[["T4",3308,118],["L4A",875,15.25],["L4B",879,15.6]],churn:"L4B"},mixed:{devs:[["T4",3308,118],["C2",143,10.3],["C3",100,28.9]],churn:"C3"}};
const CLASSES=[{name:"chat",w:.40,p:[30,200],L:[5,60]},{name:"explain",w:.25,p:[100,600],L:[100,300]},{name:"generate",w:.15,p:[50,300],L:[400,1024]},{name:"document",w:.20,p:[800,2000],L:[20,150]}];
const RTT=.05,BETA=.25,K=16,H=20,Q=4,MAXOV=1,N=60,LOAD=1.0;
const rng=(seed)=>{let s=(seed%2147483646)+1;return()=>(s=s*16807%2147483647)/2147483647};
const normal=(r)=>Math.sqrt(-2*Math.log(r()+1e-12))*Math.cos(2*Math.PI*r());
const pickClass=(r)=>{let u=r(),i=0;while(i<CLASSES.length-1&&(u-=CLASSES[i].w)>0)i++;return CLASSES[i]};
const uni=(r,[a,b])=>Math.round(a+(b-a)*r());
const svc=(d,p,L)=>p/d[1]+L/d[2]+RTT;
const mean=(a)=>a.reduce((s,x)=>s+x,0)/a.length;
function makeRequest(r,id,at){const c=pickClass(r),p=uni(r,c.p),L=uni(r,c.L);const Lhat=Math.min(1024,Math.max(1,Math.round(L*Math.exp(.45*normal(r)))));return{id,at,cls:c.name,p,L,Lhat}}
function capacity(devs){const r=rng(99),xs=Array.from({length:2000},(_,i)=>makeRequest(r,i,0));return devs.reduce((s,d)=>s+1/mean(xs.map((x)=>svc(d,x.p,x.L))),0)}
function makeTrace(fleet,seed){const r=rng(seed),rate=LOAD*capacity(FLEETS[fleet].devs);let t=0;return{rate,reqs:Array.from({length:N},(_,i)=>{t+=-Math.log(1-r())/rate;return makeRequest(r,i,t)})}}
function availability(fleet,sc){const all=FLEETS[fleet].devs.map((d)=>d[0]),ch=FLEETS[fleet].churn,half=N/2;return(i)=>(sc==="join"&&i<half)||(sc==="leave"&&i>=half)?all.filter((x)=>x!==ch):all}
// waiting-list position: minimize c_new^q + sum overtaken [(r+s)^q - r^q], at most MAXOV overtaken; returns squared-cost delta
function insertion(run,ests,ages,s,q=Q,m=MAXOV){
  const base=[0];for(const e of ests)base.push(base[base.length-1]+e);
  const resp=ests.map((_,j)=>ages[j]+run+base[j+1]);
  let best=null,pos=ests.length,bestSq=null,tq=0,tsq=0;const lowest=Math.max(0,ests.length-m);
  for(let p=ests.length;p>=lowest;p--){
    if(p<ests.length){tq+=(resp[p]+s)**q-resp[p]**q;tsq+=(resp[p]+s)**2-resp[p]**2}
    const c=(run+base[p]+s)**q+tq;
    if(best===null||c<best-1e-9){best=c;pos=p;bestSq=(run+base[p]+s)**2+tsq}
  }
  return{pos,delta:bestSq-(run+base[ests.length]+s)**2};
}
function rollout(D,cands,names,wait,snew,rate,seed,keep){
  const r=rng(seed);
  const futures=Array.from({length:K},()=>{let t=0;return Array.from({length:H},(_,h)=>{t+=-Math.log(1-r())/rate;const q=makeRequest(r,h,t);return{t,sizes:D.map((d)=>svc(d,q.p,q.Lhat))}})});
  const costs={},traces={};
  for(const w of cands){const d0=names.indexOf(w),all=[];
    for(const[k,fut]of futures.entries()){const B=names.map((n)=>wait[n]);B[d0]+=snew[w];let cost=B[d0]**2;const placed=[{h:-1,j:d0,start:wait[w],end:B[d0]}];
      for(const[h,f]of fut.entries()){let j=0,c=Infinity;for(let x=0;x<D.length;x++){const cx=Math.max(B[x]-f.t,0)+f.sizes[x];if(cx<c){c=cx;j=x}}placed.push({h,j,start:Math.max(B[j],f.t),end:f.t+c});B[j]=f.t+c;cost+=c*c}
      all.push(cost);if(keep&&k===0)traces[w]=placed}
    costs[w]=all}
  return{costs,traces};
}
function simulate(fleet,policy,trace,sc,seed,keep=false){
  const devs=FLEETS[fleet].devs,D=(n)=>devs.find((d)=>d[0]===n),all=devs.map((d)=>d[0]),avail=availability(fleet,sc);
  const jobs=trace.reqs.map((r)=>({...r})),running={},pending={},decisions=[];
  all.forEach((n)=>{running[n]=null;pending[n]=[]});
  const est=(n,k)=>svc(D(n),jobs[k].p,jobs[k].Lhat);
  const start=(n,k,t)=>{const s=svc(D(n),jobs[k].p,jobs[k].L);jobs[k].start=t;jobs[k].end=t+s;running[n]={k,start:t,end:t+s}};
  const advance=(t)=>{for(const n of all){while(running[n]&&running[n].end<=t){const f=running[n].end;if(pending[n].length)start(n,pending[n].shift(),f);else running[n]=null}}};
  for(let i=0;i<jobs.length;i++){
    const now=jobs[i].at;advance(now);const names=avail(i),wait={},snew={},state={};
    for(const n of names){const run=running[n]?Math.max(0,est(n,running[n].k)-(now-running[n].start)):0;const ests=pending[n].map((k)=>est(n,k)),ages=pending[n].map((k)=>now-jobs[k].at);
      state[n]={run,ests,ages,ids:pending[n].slice(),head:running[n]?running[n].k:null};wait[n]=run+ests.reduce((a,b)=>a+b,0);snew[n]=est(n,i)}
    const comp=Object.fromEntries(names.map((n)=>[n,wait[n]+snew[n]]));
    const ect=names.reduce((a,b)=>(comp[a]<=comp[b]?a:b));
    let pick=ect,pos=null,cands=[ect],ro=null,ins={};
    if(policy!=="ect"){
      const best=Math.min(...names.map((n)=>comp[n]));cands=names.filter((n)=>comp[n]<=(1+BETA)*best);
      const cost={};
      if(cands.length>1){ro=rollout(names.map(D),cands,names,wait,snew,trace.rate,seed*1000+i,keep);for(const w of cands)cost[w]=mean(ro.costs[w])}else cost[cands[0]]=0;
      if(policy==="ros")for(const w of cands){ins[w]=insertion(state[w].run,state[w].ests,state[w].ages,snew[w]);cost[w]+=ins[w].delta}
      pick=cands.reduce((a,b)=>(cost[a]<=cost[b]?a:b));
      if(policy==="ros")pos=ins[pick].pos;
    }
    const overtook=pos!==null&&pos<pending[pick].length;
    if(keep)decisions.push({i,names,wait,snew,comp,ect,cands,pick,ro,ins,state,overtook,pos});
    jobs[i].dev=pick;jobs[i].overtook=overtook;
    if(!running[pick])start(pick,i,now);else if(pos===null||pos>=pending[pick].length)pending[pick].push(i);else pending[pick].splice(pos,0,i);
  }
  advance(Infinity);
  return keep?{jobs,decisions}:jobs;
}
function summary(jobs){const e=jobs.map((j)=>j.end-j.at).sort((a,b)=>a-b),q=(p)=>e[Math.min(e.length-1,Math.ceil(p*e.length)-1)];return{mean:mean(e),p95:q(.95),max:e[e.length-1]}}
if(typeof module!=="undefined")module.exports={FLEETS,makeTrace,simulate,summary,insertion,N};
