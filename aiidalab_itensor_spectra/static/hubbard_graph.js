function render({model, el}) {
  el.classList.add('hubbard-graph-editor');
  el.innerHTML=`<style>
  .hubbard-graph-editor{font:14px system-ui;color:#234354;width:100%}
  .hubbard-graph-editor .hb-tools,.hubbard-graph-editor .hb-fields{display:flex;gap:7px;flex-wrap:wrap;align-items:center;margin:8px 0}
  .hubbard-graph-editor button,.hubbard-graph-editor input,.hubbard-graph-editor select{font:inherit;border:1px solid #bfced8;border-radius:5px;background:white;padding:7px}
  .hubbard-graph-editor button{cursor:pointer}.hubbard-graph-editor button:disabled{opacity:.5;cursor:default}
  .hubbard-graph-editor label{display:flex;gap:5px;align-items:center}.hubbard-graph-editor input[type=number]{width:83px}
  .hubbard-graph-editor svg{width:100%;height:360px;background:#f5f9fb;border:1px solid #cbd8df;border-radius:10px;touch-action:none}
  .hubbard-graph-editor .hb-help{color:#526b79;font-size:12px}
  </style><div class="hb-tools"><button data-action="add">Add orbital</button><button data-action="connect">Connect two orbitals</button><button data-action="arrange">Arrange graph</button><button data-action="delete">Delete selected</button><button data-action="undo">Undo</button><label><input type="checkbox" class="hb-auto" checked>Arrange when adding bonds</label></div>
  <svg viewBox="0 0 800 360" aria-label="Hubbard orbital graph" role="img"></svg>
  <div class="hb-fields"><label>Orbital <select class="hb-site"></select></label><label>U (eV)<input class="hb-u" type="number" step="any"></label><label>ε (eV)<input class="hb-epsilon" type="number" step="any"></label><label>Pair <select class="hb-edge"></select></label><label>t (eV)<input class="hb-t" type="number" step="any"></label><label>V (eV)<input class="hb-v" type="number" step="any"></label></div>
  <p class="hb-help">Each dot is an orbital: empty, ↑, ↓ or ↑↓. Solid lines carry hopping t; dashed lines carry V only. Hopping is −t(c†ᵢcⱼ + c†ⱼcᵢ), for each spin. V multiplies nᵢnⱼ once per pair. Drag dots to move them; drawing positions do not change parameters or MPS order. Review electron number after adding or deleting orbitals.</p>`;
  const $=s=>el.querySelector(s),svg=$('svg'),clone=x=>structuredClone(x),history=[];
  let graph=null,site=0,pair=null,connecting=false,first=null,drag=null;
  const readonly=()=>model.get('read_only');
  function physical(g){return JSON.stringify([g?.sites,g?.hoppings,g?.interactions,g?.electrons,g?.two_sz]);}
  function remember(){history.push(clone(graph));if(history.length>40)history.shift();}
  function commit(){delete graph.reference;model.set('value',clone(graph));model.save_changes();draw();}
  function node(tag,attrs,text){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;svg.append(n);return n;}
  function pairs(){const result=new Map();for(const [group,key]of [['hoppings','t_eV'],['interactions','V_eV']])for(const e of graph[group]){const k=`${e.i},${e.j}`;if(!result.has(k))result.set(k,{i:e.i,j:e.j,t_eV:0,V_eV:0});result.get(k)[key]=e[key];}return [...result.values()];}
  function savePair(i,j,t,v){for(const[group,key,value]of [['hoppings','t_eV',t],['interactions','V_eV',v]]){const e=graph[group].find(e=>e.i===i&&e.j===j);if(e)e[key]=value;else if(value!==0)graph[group].push({i,j,[key]:value});}graph.hoppings.sort((a,b)=>a.i-b.i||a.j-b.j);graph.interactions.sort((a,b)=>a.i-b.i||a.j-b.j);}
  function point(event){const p=svg.createSVGPoint();p.x=event.clientX;p.y=event.clientY;return p.matrixTransform(svg.getScreenCTM().inverse());}
  function draw(){
    if(!graph)return;svg.replaceChildren();const p=graph.site_positions;
    const width=Math.max(800,...p.map(x=>x[0]+65)),height=Math.max(360,...p.map(x=>x[1]+70));svg.setAttribute('viewBox',`0 0 ${width} ${height}`);svg.style.height=`${Math.min(640,height)}px`;
    site=Math.max(0,Math.min(site,graph.sites.length-1));const edges=pairs(),boxes=[];
    function overlap(a,b){return Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));}
    const nodes=p.map(a=>({x:a[0]-35,y:a[1]-30,w:70,h:82}));
    for(const e of edges){const a=p[e.i-1],b=p[e.j-1],key=`${e.i},${e.j}`,selected=pair===key;
      const hit=node('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:'transparent','stroke-width':20});
      node('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:selected?'#de7d24':'#6b8696','stroke-width':selected?4:2.5,'stroke-dasharray':e.t_eV===0?'6 4':'','pointer-events':'none'});
      const label=`t=${Number(e.t_eV.toPrecision(3))}`+(e.V_eV?` V=${Number(e.V_eV.toPrecision(3))}`:''),w=label.length*7+10,dx=b[0]-a[0],dy=b[1]-a[1],length=Math.hypot(dx,dy)||1;
      let best=null,score=Infinity;
      for(const f of [.5,.35,.65])for(const o of [18,-18,38,-38,58,-58]){const x=Math.max(w/2+5,Math.min(width-w/2-5,a[0]+f*dx-dy/length*o)),y=Math.max(15,Math.min(height-15,a[1]+f*dy+dx/length*o)),box={x:x-w/2,y:y-10,w,h:20};const s=nodes.reduce((s,n)=>s+100*overlap(box,n),0)+boxes.reduce((s,n)=>s+50*overlap(box,n),0)+Math.abs(o);if(s<score){best={x,y,box};score=s;}}
      boxes.push(best.box);node('rect',{x:best.box.x,y:best.box.y,width:w,height:20,rx:3,fill:'#f5f9fb','fill-opacity':.95,'pointer-events':'none'});
      const text=node('text',{x:best.x,y:best.y+4,'text-anchor':'middle',fill:'#3c596b','font-size':11},label);
      const choose=event=>{event.stopPropagation();if(!readonly()){pair=key;draw();}};hit.addEventListener('click',choose);text.addEventListener('click',choose);
    }
    p.forEach((a,i)=>{const circle=node('circle',{cx:a[0],cy:a[1],r:26,fill:site===i?'#136c85':'white',stroke:first===i?'#de7d24':'#136c85','stroke-width':2.5});node('text',{x:a[0],y:a[1]+4,'text-anchor':'middle',fill:site===i?'white':'#174658','font-size':12,'pointer-events':'none'},`U=${Number(graph.sites[i].U_eV.toPrecision(3))}`);node('text',{x:a[0],y:a[1]+44,'text-anchor':'middle',fill:'#526b79','font-size':12,'pointer-events':'none'},`site ${i+1}`);
      circle.addEventListener('pointerdown',event=>{if(readonly())return;event.preventDefault();if(connecting){if(first===null){first=i;}else if(first!==i){const ends=[first+1,i+1].sort((a,b)=>a-b);const exists=pairs().some(e=>e.i===ends[0]&&e.j===ends[1]);if(!exists){remember();savePair(...ends,1,0);}pair=ends.join(',');connecting=false;first=null;if(!exists)commit();}draw();return;}site=i;pair=null;drag={i,changed:false};svg.setPointerCapture(event.pointerId);draw();});});
    $('.hb-site').replaceChildren(...graph.sites.map((_,i)=>new Option(String(i+1),String(i))));$('.hb-site').value=String(site);$('.hb-u').value=graph.sites[site].U_eV;$('.hb-epsilon').value=graph.sites[site].epsilon_eV;
    $('.hb-edge').replaceChildren(new Option('Select a line',''),...edges.map(e=>new Option(`${e.i}–${e.j}`,`${e.i},${e.j}`)));$('.hb-edge').value=pair??'';const selected=edges.find(e=>`${e.i},${e.j}`===pair);$('.hb-t').value=selected?.t_eV??'';$('.hb-v').value=selected?.V_eV??'';
    for(const selector of ['.hb-u','.hb-epsilon','.hb-site','.hb-edge','.hb-auto'])$(selector).disabled=readonly();for(const selector of ['.hb-t','.hb-v'])$(selector).disabled=readonly()||!selected;
    el.querySelectorAll('button').forEach(b=>b.disabled=readonly());$('[data-action=undo]').disabled=readonly()||!history.length;$('[data-action=connect]').textContent=connecting?'Click two orbitals…':'Connect two orbitals';$('.hb-auto').checked=model.get('auto_arrange');
  }
  svg.addEventListener('pointermove',event=>{if(!drag)return;if(!drag.changed){remember();drag.changed=true;}const p=point(event);graph.site_positions[drag.i]=[Math.max(35,Math.min(svg.viewBox.baseVal.width-35,p.x)),Math.max(35,Math.min(svg.viewBox.baseVal.height-60,p.y))];draw();});
  const finish=()=>{if(drag){const changed=drag.changed;drag=null;if(changed){model.set('value',clone(graph));model.save_changes();}}};svg.addEventListener('pointerup',finish);svg.addEventListener('pointercancel',finish);
  $('.hb-site').addEventListener('change',event=>{site=Number(event.target.value);pair=null;draw();});$('.hb-edge').addEventListener('change',event=>{pair=event.target.value||null;draw();});
  for(const[selector,key]of [['.hb-u','U_eV'],['.hb-epsilon','epsilon_eV']])$(selector).addEventListener('change',event=>{const value=Number(event.target.value);if(!Number.isFinite(value))return;remember();graph.sites[site][key]=value;commit();});
  for(const selector of ['.hb-t','.hb-v'])$(selector).addEventListener('change',()=>{const t=Number($('.hb-t').value),v=Number($('.hb-v').value);if(!pair||!Number.isFinite(t)||!Number.isFinite(v))return;remember();savePair(...pair.split(',').map(Number),t,v);commit();});
  $('.hb-auto').addEventListener('change',event=>{model.set('auto_arrange',event.target.checked);model.save_changes();});
  el.querySelectorAll('[data-action]').forEach(button=>button.addEventListener('click',()=>{switch(button.dataset.action){
    case 'add':if(graph.sites.length>=128)return;remember();graph.sites.push({U_eV:graph.sites[0].U_eV,epsilon_eV:0});graph.site_positions.push([100+(graph.sites.length*75)%600,80+(graph.sites.length%3)*90]);site=graph.sites.length-1;pair=null;commit();break;
    case 'connect':connecting=!connecting;first=null;draw();break;
    case 'arrange':remember();model.set('layout_request',(model.get('layout_request')||0)+1);model.save_changes();break;
    case 'delete':if(!pair&&graph.sites.length<=2)return;remember();if(pair){for(const group of ['hoppings','interactions'])graph[group]=graph[group].filter(e=>`${e.i},${e.j}`!==pair);pair=null;}else{const label=site+1;graph.sites.splice(site,1);graph.site_positions.splice(site,1);for(const group of ['hoppings','interactions'])graph[group]=graph[group].filter(e=>e.i!==label&&e.j!==label).map(e=>({...e,i:e.i>label?e.i-1:e.i,j:e.j>label?e.j-1:e.j}));site=Math.max(0,site-1);}commit();break;
    case 'undo':if(history.length){graph=history.pop();model.set('value',clone(graph));model.save_changes();draw();}break;
  }}));
  function update(){const incoming=clone(model.get('value'));if(graph&&physical(incoming)!==physical(graph)){history.length=0;connecting=false;first=null;pair=null;drag=null;}graph=incoming;draw();}
  model.on('change:value',update);model.on('change:read_only',draw);model.on('change:auto_arrange',draw);update();
  return()=>{model.off('change:value',update);model.off('change:read_only',draw);model.off('change:auto_arrange',draw);};
}
export default {render};
