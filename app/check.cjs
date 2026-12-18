const assert=require('node:assert/strict');
const html=require('node:fs').readFileSync(process.argv[2],'utf8');
const data=html.split('application/json">')[1].split('</script>')[0];
const code=html.split('<script>')[1].split('</script>')[0];
const check=String.raw`
assert.deepEqual(Object.keys(copy.fr).sort(),Object.keys(copy.en).sort());
for(const m of html.matchAll(/data-t="(\w+)"/g))assert(copy.fr[m[1]]);
let temporal=0,pixel=0,excluded=0,maxDelta=0;
let paired=0,linearSum=0,cubicSum=0;
for(const name of names){
 for(const key of ['fixed','auto',...(frames[name].grid?['grid','weighted']:[]),...Object.keys(frames[name].local)]){
  const local=!['grid','weighted','fixed','auto'].includes(key);
  const {gt,rec,seen,aux,r,cap,err}=decode(name,key,local,false);
  if(key==='auto'){
   const pair=compareRows({gt,seen,r,err});
   if(r.score===null)assert.equal(pair,null);
   else{
    assert(pair.cap>0);
    for(let i=0;i<N;i++)if(seen[i])assert.equal(pair.linear[i],gt[i]);
    paired++;linearSum+=pair.score;cubicSum+=r.score;
    if(process.env.EXPORT_LINEAR)console.log(name,pair.score);
   }
  }
  let min=65535,max=0,mse=0,n=0,hits=0;
  for(let i=0;i<N;i++){
   min=Math.min(min,gt[i]);max=Math.max(max,gt[i]);
   if(seen[i])assert.equal(rec[i],gt[i]);
   else{
    n++;mse+=err[i]**2;
    if(err[i]<=aux[i])hits++;
   }
  }
  if(!local){
   const pilot=decode(name,key,false,true);
   assert.equal(pilot.sample.reduce((a,b)=>a+b),r.first.length*300);
   assert.deepEqual(pilot.rec,rec);
   if(r.digest)assert.equal(crypto.createHash('sha256').update(Buffer.from(rec.buffer)).digest('hex'),r.digest,name+' '+key);
   if(r.before){
    const pre=decode(name,key,false,'before');
    assert.equal(pre.sample.reduce((a,b)=>a+b),r.before.length*300);
    assert.deepEqual(pre.rec,rec);
   }
  }
  if(r.score===null){excluded++;continue}
  assert(cap>0);
  const diff=Math.abs(10*Math.log10((max-min)**2*n/mse)-r.score);
  maxDelta=Math.max(maxDelta,diff);
  assert(diff<0.0001,name+key+' '+diff);
  if(local){
   assert.equal(hits/n,r.coverage);
   pixel++;
  }else temporal++;
 }
}
assert.deepEqual([temporal,pixel,excluded],[1058,112,28]);
assert.equal(paired,382);
assert(Math.abs(linearSum/paired-42.79292491)<1e-5);
assert(Math.abs(cubicSum/paired-43.557731)<1e-5);
console.log({temporal,pixel,excluded,maxDelta});
`;
new Function('document','assert','html','crypto',code.split('const $=')[0]+check)({getElementById:()=>({textContent:data})},assert,html,require('crypto'));
const controls={};
const mock=()=>({setAttribute(){},style:{setProperty(){}},append(){},replaceChildren(){},firstChild:{},lastChild:{},querySelector(){return mock()},getContext(){return {createImageData(){return {data:new Uint8Array(240000)}},putImageData(){}}}});
const doc={getElementById:id=>controls[id]??=mock(),documentElement:{},querySelectorAll:()=>[],createElement:mock};
doc.getElementById('data').textContent=data;
new Function('document','Option','assert',code+`
assert.equal(view.r.rows.length,111);
$('compare').onclick();assert(comparing&&view.pair);
$('next').onclick();assert.notEqual(name,example);$('prev').onclick();assert.equal(name,example);
assert.equal(plots[2].fig.lastChild.innerHTML,plots[3].fig.lastChild.innerHTML);
$('frame').onchange({target:{value:names.find(n=>frames[n].auto.score===null)}});
assert.equal(view.pair,null);assert(plots[3].fig.hidden);
$('example').onclick();$('local').onclick();assert(!comparing&&local);
$('compare').onclick();assert(!local&&comparing&&name===example);
$('time').onclick();assert(!comparing&&!local);

$('phase').onchange({target:{value:'before'}});
assert.equal(view.sample.reduce((a,b)=>a+b),106*300);
$('method').onchange({target:{value:'fixed'}});
assert(view.r.score>=40); // below 40 dB with linear interpolation, above with denoised PCHIP
$('cohort').onchange({target:{value:'june_test'}});
$('method').onchange({target:{value:'weighted'}});
const failures=new Set();
for(let i=0;i<4;i++){$('miss').onclick();assert(view.r.score<40);failures.add(name)}
assert.equal(failures.size,2); // weighted frames below 40 dB: 5 with linear interpolation, 2 now
$('method').onchange({target:{value:'grid'}});
$('phase').onchange({target:{value:'first'}});
assert.equal(lang,'en');$('lang').onclick();assert.equal(lang,'fr');
$('local').onclick();assert(local);
$('method').onchange({target:{value:'runs'}});
plots[0].c.onkeydown({key:'ArrowRight',preventDefault(){}});
assert.equal(x,151);
$('time').onclick();assert(!local);
$('example').onclick();assert.equal(name,example);assert.equal(arm,'auto');console.log('controls OK');
`)(doc,function(){},assert);
