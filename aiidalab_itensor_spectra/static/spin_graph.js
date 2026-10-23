// No remote JavaScript dependencies. The widget state is a plain, exportable graph.
function render({ model, el }) {
  const clone = x => JSON.parse(JSON.stringify(x));
  let graph, selected = 0, edgeIndex = -1, connecting = false, first = null, drag = null;
  const history = [];
  el.classList.add('spin-graph-editor');
  el.innerHTML = `<style>
  .spin-graph-editor{font:14px system-ui;color:#20394a;max-width:980px}
  .spin-graph-editor button,.spin-graph-editor input,.spin-graph-editor select{font:inherit;padding:6px 10px;border:1px solid #becbd2;border-radius:5px;background:white;color:#20394a}
  .spin-graph-editor button{cursor:pointer}.spin-graph-editor button:disabled{opacity:.45;cursor:default}
  .spin-graph-editor .sg-toolbar{display:flex;gap:7px;flex-wrap:wrap;margin:7px 0}
  .spin-graph-editor svg{width:100%;height:340px;border:1px solid #cbd8df;border-radius:10px;background:#f5f9fb;touch-action:none}
  .spin-graph-editor .sg-fields{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:8px 0}
  .spin-graph-editor input{width:85px}.spin-graph-editor label{display:flex;align-items:center;gap:5px}
  .spin-graph-editor .sg-auto-layout{font-size:12px}.spin-graph-editor .sg-auto-layout input{width:auto}
  .spin-graph-editor .sg-help{font-size:12px;color:#526b79;margin:6px 0}
  .spin-graph-editor .sg-message{color:#a03324;min-height:20px}
  </style>
  <div class="sg-toolbar"><button data-action="add">Add spin</button><button data-action="connect">Connect two spins</button><button data-action="arrange">Arrange graph</button><button data-action="delete">Delete selected</button><button data-action="undo">Undo</button><button data-action="save">Export graph JSON</button><label class="sg-auto-layout"><input type="checkbox">Arrange when adding bonds</label></div>
  <svg viewBox="0 0 800 340" aria-label="Spin graph drawing" role="img"></svg>
  <div class="sg-fields"><label>Site <select class="sg-site"></select></label><label>Spin S <input class="sg-spin" aria-label="Site spin" placeholder="e.g. 1/2"></label><label>Connection <select class="sg-edge"></select></label><label>J (meV) <input class="sg-j" aria-label="Exchange coupling" type="number" step="any"></label></div>
  <div class="sg-help">Drag dots or use Arrange graph to improve spacing. Arrangement changes the drawing only; site labels and MPS order stay the same. Connect: click two dots. Click a line to edit J. J &gt; 0 is antiferromagnetic; J &lt; 0 is ferromagnetic. Crossing lines do not create a site.</div>
  <div class="sg-message" role="status"></div>`;
  const $ = s => el.querySelector(s), svg=$('svg'), siteField=$('.sg-site'), spinField=$('.sg-spin'), edgeField=$('.sg-edge'), jField=$('.sg-j'), message=$('.sg-message');
  const readOnly = () => model.get('read_only');
  const point = e => {const p=svg.createSVGPoint();p.x=e.clientX;p.y=e.clientY;return p.matrixTransform(svg.getScreenCTM().inverse());};
  const number = value => {if(value.trim()==='')return null;const p=value.trim().split('/');if(p.length>2)return null;const n=Number(p[0])/(p.length===2?Number(p[1]):1);return Number.isFinite(n)?n:null;};
  function svgElement(tag, attrs, text) {const node=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);if(text!==undefined)node.textContent=text;svg.append(node);return node;}
  function remember(){history.push(clone(graph));if(history.length>30)history.shift();}
  function commit(){model.set('value',clone(graph));model.save_changes();draw();}
  function selectSite(i){selected=i;edgeIndex=-1;model.set('selected_site',i+1);model.save_changes();draw();}
  function draw(){
    if(!graph)return;svg.replaceChildren();
    if(!graph.site_positions || graph.site_positions.length!==graph.site_spins.length){const cols=Math.min(graph.site_spins.length,10);graph.site_positions=graph.site_spins.map((_,i)=>[60+(Math.floor(i/cols)%2?cols-1-i%cols:i%cols)*680/Math.max(1,cols-1),55+Math.floor(i/cols)*110]);}
    const positions=graph.site_positions;
    const height=Math.max(340,...positions.map(p=>p[1]+60));
    const width=Math.max(800,...positions.map(p=>p[0]+65));
    svg.setAttribute('viewBox',`0 0 ${width} ${height}`);svg.style.height=`${Math.min(640,height)}px`;
    selected=Math.max(0,Math.min(selected,graph.site_spins.length-1));
    const nodeBoxes=positions.map(p=>({x:p[0]-35,y:p[1]-30,w:70,h:82})),labelBoxes=[];
    const overlap=(a,b)=>Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));
    graph.exchange_edges.forEach((edge,k)=>{const a=positions[edge.i-1],b=positions[edge.j-1];if(!a||!b)return;
      const hit=svgElement('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:'transparent','stroke-width':18});
      svgElement('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:k===edgeIndex?'#de7d24':'#6b8696','stroke-width':k===edgeIndex?4:2.5,'pointer-events':'none'});
      const dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy)||1,nx=-dy/len,ny=dx/len;
      const label=`J=${edge.J_meV??'?'}`,font=graph.site_spins.length>12?11:13,w=label.length*font*.65+12;
      let best=null,bestScore=Infinity;
      for(const fraction of [.5,.35,.65])for(const offset of [18,-18,36,-36,54,-54]){
        const x=Math.max(w/2+8,Math.min(width-w/2-8,a[0]+dx*fraction+nx*offset)),y=Math.max(12,Math.min(height-12,a[1]+dy*fraction+ny*offset));
        const box={x:x-w/2,y:y-10,w,h:20};
        const score=nodeBoxes.reduce((s,r)=>s+overlap(box,r)*100,0)+labelBoxes.slice(-160).reduce((s,r)=>s+overlap(box,r)*50,0)+Math.abs(offset)+Math.abs(fraction-.5)*50;
        if(score<bestScore){best={x,y,box};bestScore=score;}
      }
      labelBoxes.push(best.box);
      svgElement('rect',{x:best.box.x,y:best.box.y,width:w,height:20,rx:3,fill:'#f5f9fb','fill-opacity':.92,'pointer-events':'none'});
      const text=svgElement('text',{x:best.x,y:best.y+4,'text-anchor':'middle',fill:'#3c596b','font-size':font,class:'sg-edge-label'},label);
      const choose=e=>{e.stopPropagation();if(readOnly())return;edgeIndex=k;draw();};hit.addEventListener('click',choose);text.addEventListener('click',choose);
    });
    positions.forEach((p,i)=>{
      const circle=svgElement('circle',{cx:p[0],cy:p[1],r:26,fill:i===selected?'#136c85':'white',stroke:i===first?'#de7d24':'#136c85','stroke-width':i===first?4:2.5});
      svgElement('text',{x:p[0],y:p[1]+4,'text-anchor':'middle',fill:i===selected?'white':'#174658','font-size':14,'pointer-events':'none'},`S=${graph.site_spins[i]??'?'}`);
      svgElement('text',{x:p[0],y:p[1]+44,'text-anchor':'middle',fill:'#526b79','font-size':12,'pointer-events':'none',class:'sg-site-label'},`site ${i+1}`);
      circle.style.cursor=readOnly()?'pointer':connecting?'crosshair':'grab';
      circle.addEventListener('pointerdown',e=>{e.preventDefault();
        if(readOnly()){selectSite(i);return;}
        if(connecting){
          if(first===null){first=i;draw();return;}
          if(first!==i){const a=Math.min(first,i)+1,b=Math.max(first,i)+1;if(graph.exchange_edges.some(x=>x.i===a&&x.j===b)){message.textContent='That connection already exists.';}else{remember();graph.exchange_edges.push({i:a,j:b,J_meV:1});edgeIndex=graph.exchange_edges.length-1;commit();}}
          first=null;connecting=false;draw();return;
        }
        selected=i;edgeIndex=-1;drag={index:i,changed:false};svg.setPointerCapture(e.pointerId);model.set('selected_site',i+1);model.save_changes();draw();
      });
    });
    siteField.replaceChildren();graph.site_spins.forEach((_,i)=>{const o=document.createElement('option');o.value=i;o.textContent=String(i+1);siteField.append(o);});
    selected=Math.max(0,Math.min(selected,graph.site_spins.length-1));siteField.value=String(selected);spinField.value=graph.site_spins[selected]??'';
    edgeField.replaceChildren();const none=document.createElement('option');none.value=-1;none.textContent='Select a line';edgeField.append(none);
    graph.exchange_edges.forEach((e,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${e.i}–${e.j}`;edgeField.append(o);});
    edgeField.value=String(edgeIndex);jField.value=edgeIndex>=0?(graph.exchange_edges[edgeIndex]?.J_meV??''):'';
    spinField.disabled=readOnly();edgeField.disabled=readOnly();jField.disabled=readOnly()||edgeIndex<0;
    $('.sg-auto-layout input').checked=model.get('auto_arrange')!==false;$('.sg-auto-layout input').disabled=readOnly();
    el.querySelectorAll('[data-action]').forEach(b=>{b.disabled=readOnly()&&b.dataset.action!=='save';});
    $('[data-action="undo"]').disabled=readOnly()||!history.length;
    $('[data-action="connect"]').textContent=connecting?'Click two spins…':'Connect two spins';
  }
  svg.addEventListener('pointermove',e=>{if(drag===null)return;if(!drag.changed){remember();drag.changed=true;}const p=point(e);graph.site_positions[drag.index]=[Math.max(35,Math.min(svg.viewBox.baseVal.width-35,p.x)),Math.max(35,Math.min(svg.viewBox.baseVal.height-55,p.y))];draw();});
  const finish=()=>{if(drag!==null){const changed=drag.changed;drag=null;if(changed)commit();}};svg.addEventListener('pointerup',finish);svg.addEventListener('pointercancel',finish);
  siteField.addEventListener('change',()=>selectSite(Number(siteField.value)));
  edgeField.addEventListener('change',()=>{edgeIndex=Number(edgeField.value);draw();});
  spinField.addEventListener('change',()=>{const value=number(spinField.value);if(graph.site_spins[selected]===value)return;remember();graph.site_spins[selected]=value;commit();});
  jField.addEventListener('change',()=>{if(edgeIndex<0)return;const value=number(jField.value);if(graph.exchange_edges[edgeIndex].J_meV===value)return;remember();graph.exchange_edges[edgeIndex].J_meV=value;commit();});
  $('.sg-auto-layout input').addEventListener('change',e=>{model.set('auto_arrange',e.target.checked);model.save_changes();});
  el.querySelectorAll('[data-action]').forEach(button=>button.addEventListener('click',()=>{
    const action=button.dataset.action;message.textContent='';
    if(action==='add'){remember();graph.site_spins.push(0.5);graph.site_positions.push([120+(graph.site_spins.length*67)%560,80+(graph.site_spins.length%3)*75]);selected=graph.site_spins.length-1;edgeIndex=-1;commit();}
    if(action==='connect'){connecting=!connecting;first=null;draw();}
    if(action==='arrange'){remember();model.set('layout_request',(model.get('layout_request')||0)+1);model.save_changes();}
    if(action==='delete'){remember();if(edgeIndex>=0){graph.exchange_edges.splice(edgeIndex,1);edgeIndex=-1;}else{const site=selected+1;graph.site_spins.splice(selected,1);graph.site_positions.splice(selected,1);graph.exchange_edges=graph.exchange_edges.filter(e=>e.i!==site&&e.j!==site).map(e=>({...e,i:e.i>site?e.i-1:e.i,j:e.j>site?e.j-1:e.j}));selected=Math.max(0,selected-1);}commit();}
    if(action==='undo'&&history.length){graph=history.pop();commit();}
    if(action==='save'){const url=URL.createObjectURL(new Blob([JSON.stringify(graph,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='spin-graph.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  }));
  const update=()=>{const incoming=clone(model.get('value'));if(graph&&['site_spins','exchange_edges'].some(key=>JSON.stringify(incoming[key])!==JSON.stringify(graph[key]))){history.length=0;first=null;connecting=false;drag=null;edgeIndex=-1;}graph=incoming;if(!graph.site_spins)graph={site_spins:[],exchange_edges:[],site_positions:[]};if(edgeIndex>=graph.exchange_edges.length)edgeIndex=-1;draw();};
  model.on('change:value',update);model.on('change:read_only',draw);model.on('change:auto_arrange',draw);update();
  return ()=>{model.off('change:value',update);model.off('change:read_only',draw);model.off('change:auto_arrange',draw);};
}
export default { render };
