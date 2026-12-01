const {report,loans,charts}=window.CG;
const $=id=>document.getElementById(id), money=x=>x.toLocaleString('en-US',{style:'currency',currency:'USD',maximumFractionDigits:0}), pct=x=>(100*x).toFixed(1)+'%';
const cards=(id,items)=>$(id).innerHTML=items.map(([k,v])=>`<div class="metric"><span>${k}</span><strong>${v}</strong></div>`).join('');
$('mode').textContent='DATA MODE: '+report.mode.toUpperCase()+' | Educational results';
cards('metrics',[['Champion',report.model],['Test ROC-AUC',report.test.roc_auc.toFixed(3)],['Test KS',report.test.ks.toFixed(3)],['Test Brier',report.test.brier.toFixed(3)]]);
const controls=[['threshold','Maximum PD',report.threshold,0,1],['lgd','Loss given default',.45,0,1],['margin','Pre-loss margin',.08,0,.3]];
$('controls').innerHTML=controls.map(([id,label,v,min,max])=>`<label>${label} <b id="${id}Val"></b><input id="${id}" type="range" min="${min}" max="${max}" step=".01" value="${v}"></label>`).join('');
function calc(t,l,m){let n=0,e=0,loss=0;for(const [p,a] of loans){if(p<=t){n++;e+=a;loss+=p*a*l}}return {n,e,loss,profit:e*m-loss}}
function update(){const [t,l,m]=controls.map(([id])=>{let v=+$ (id).value;$(id+'Val').textContent=pct(v);return v});const a=calc(t,l,m);cards('live',[['Approval rate',pct(a.n/loans.length)],['Exposure',money(a.e)],['Expected loss',money(a.loss)],['Expected profit',money(a.profit)]]);
const g=Array.from({length:101},(_,i)=>calc(i/100,l,m).profit),lo=Math.min(0,...g),hi=Math.max(1,...g),y=v=>210-180*(v-lo)/(hi-lo),best=g.indexOf(Math.max(...g));
$('curve').innerHTML=`<text x="45" y="18" font-size="13" fill="currentColor">Expected profit / USD</text><path d="M45 30V210H580" fill="none" stroke="#aab8c4"/><polyline fill="none" stroke="#147c80" stroke-width="3" points="${g.map((v,i)=>`${45+i*5.35},${y(v)}`).join(' ')}"/><line x1="${45+t*535}" x2="${45+t*535}" y1="30" y2="210" stroke="#b97838" stroke-dasharray="4"/><text x="45" y="235" font-size="12">0%</text><text x="550" y="235" font-size="12">100%</text><text x="50" y="45" font-size="12">${money(hi)}</text><text x="50" y="205" font-size="12">${money(lo)}</text>`;
$('opt').textContent='Best validation grid threshold: '+best+'% | '+money(g[best]);}
controls.forEach(([id])=>$(id).addEventListener('input',update));update();
function gallery(){let q=$('filter').value.toLowerCase();$('gallery').innerHTML=charts.filter(n=>n.includes(q)).map(n=>`<figure><a href="charts/${n}"><img loading="lazy" src="charts/${n}" alt="${n}"></a><figcaption>${n.replace('.png','').replaceAll('_',' ')}</figcaption></figure>`).join('')}
$('filter').addEventListener('input',gallery);gallery();
