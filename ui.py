"""Look and feel: glass cards, glowing metrics, animated background with parallax, hero banner.

Everything here is decoration. If the browser blocks any of it, the app still works.
"""
import html
import json

import streamlit as st

CSS = """<style>
html{background:#070b16!important}
body{background:transparent!important}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],section.main,[data-testid="stHeader"],[data-testid="stBottom"]{background:transparent!important}
.block-container{padding-top:2rem;padding-bottom:3rem;max-width:1250px}
h1,h2,h3{letter-spacing:-.01em}

/* sidebar */
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(15,23,42,.92),rgba(7,11,22,.95))!important;
  border-right:1px solid rgba(34,211,238,.18);backdrop-filter:blur(14px)}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:7px 10px;border-radius:10px;margin:2px 0;
  transition:transform .2s,background .2s,box-shadow .2s;border:1px solid transparent}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(34,211,238,.10);transform:translateX(6px)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:linear-gradient(90deg,rgba(34,211,238,.25),rgba(168,85,247,.18));
  border-color:rgba(34,211,238,.5);box-shadow:0 0 18px rgba(34,211,238,.25)}

/* metric cards */
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(19,28,46,.85),rgba(15,23,42,.65));
  border:1px solid rgba(148,163,184,.18);border-radius:16px;padding:14px 18px;backdrop-filter:blur(10px);
  transition:transform .25s,box-shadow .25s,border-color .25s;position:relative;overflow:hidden}
[data-testid="stMetric"]::before{content:"";position:absolute;inset:0;background:linear-gradient(120deg,transparent 30%,rgba(34,211,238,.14) 50%,transparent 70%);
  transform:translateX(-120%);animation:shine 5.5s ease-in-out infinite}
[data-testid="stMetric"]:hover{transform:translateY(-6px) scale(1.02);border-color:#22d3ee;box-shadow:0 14px 34px rgba(34,211,238,.25)}
[data-testid="stMetricValue"]{font-weight:800;background:linear-gradient(90deg,#22d3ee,#a78bfa);-webkit-background-clip:text;background-clip:text;color:transparent}
@keyframes shine{0%,60%{transform:translateX(-120%)}100%{transform:translateX(120%)}}

/* page entrance: each block rises in one after another */
[data-testid="stElementContainer"],[data-testid="stVerticalBlockBorderWrapper"]{animation:rise .7s cubic-bezier(.2,.8,.2,1) both}
[data-testid="stElementContainer"]:nth-child(1){animation-delay:.02s}[data-testid="stElementContainer"]:nth-child(2){animation-delay:.08s}
[data-testid="stElementContainer"]:nth-child(3){animation-delay:.14s}[data-testid="stElementContainer"]:nth-child(4){animation-delay:.2s}
[data-testid="stElementContainer"]:nth-child(5){animation-delay:.26s}[data-testid="stElementContainer"]:nth-child(6){animation-delay:.32s}
[data-testid="stElementContainer"]:nth-child(n+7){animation-delay:.38s}
@keyframes rise{from{opacity:0;transform:perspective(900px) rotateX(14deg) translateY(34px) scale(.97);filter:blur(6px)}to{opacity:1;transform:none;filter:none}}

/* page title */
.ptitle{font-size:2.3rem;font-weight:800;margin:.2rem 0 1rem;background:linear-gradient(90deg,#22d3ee,#a78bfa,#f472b6,#22d3ee);
  background-size:300% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:flow 8s linear infinite}
.ptitle::after{content:"";display:block;height:4px;width:90px;margin-top:6px;border-radius:4px;background:linear-gradient(90deg,#22d3ee,#a78bfa);animation:grow 1.2s ease-out both}
@keyframes flow{to{background-position:300% 0}}
@keyframes grow{from{width:0}to{width:90px}}

/* charts, tables, buttons, alerts */
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],iframe{border-radius:16px}
iframe{background:rgba(10,16,30,.85)}
[data-testid="stPlotlyChart"]{background:rgba(10,16,30,.85);border:1px solid rgba(148,163,184,.14);padding:6px;transition:box-shadow .3s,transform .3s}
[data-testid="stPlotlyChart"]:hover{box-shadow:0 12px 38px rgba(167,139,250,.22);transform:translateY(-3px)}
.stButton>button,.stDownloadButton>button{border-radius:12px;border:1px solid rgba(34,211,238,.5);background:linear-gradient(135deg,rgba(34,211,238,.18),rgba(167,139,250,.18));
  transition:transform .2s,box-shadow .2s}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-3px) scale(1.03);box-shadow:0 10px 26px rgba(34,211,238,.35);border-color:#22d3ee}
[data-testid="stAlert"]{border-radius:14px;backdrop-filter:blur(8px)}
[data-testid="stExpander"]{border-radius:14px;border:1px solid rgba(148,163,184,.16);background:rgba(15,23,42,.4)}
::-webkit-scrollbar{width:9px}::-webkit-scrollbar-thumb{background:linear-gradient(#22d3ee,#a78bfa);border-radius:9px}

/* 3D tilt cards (the tilt itself is set by script) */
.fx-tilt{transition:transform .15s ease-out,box-shadow .25s!important;will-change:transform}
[data-testid="stMetric"],[data-testid="stPlotlyChart"],.node{transform-origin:center}
/* process flow on Overview */
.flow{display:flex;align-items:center;flex-wrap:wrap;gap:6px;margin:10px 0}
.node{background:rgba(19,28,46,.8);border:1px solid #22d3ee;border-radius:14px;padding:14px 10px;text-align:center;flex:1;min-width:110px;
  animation:glow 5s infinite,bob 4s ease-in-out infinite;transition:transform .2s}
.node:hover{transform:translateY(-8px) scale(1.06)}
.link{width:34px;height:4px;background:repeating-linear-gradient(90deg,#22d3ee 0 8px,transparent 8px 14px);animation:move .6s linear infinite}
@keyframes move{to{background-position:14px 0}}
@keyframes glow{0%,100%{box-shadow:none}10%{box-shadow:0 0 22px #22d3ee}25%{box-shadow:none}}
@keyframes bob{0%,100%{margin-top:0}50%{margin-top:-6px}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>"""

# Runs once in the parent page: moving background, scroll + mouse parallax, number count-up.
_BG_JS = r"""
(function(){try{
var P=window.parent, doc=P.document; if(P.__fxInstalled) return; P.__fxInstalled=true;
if(P.matchMedia && P.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
var wrap=doc.createElement('div'); wrap.id='fx-bg';
wrap.style.cssText='position:fixed;inset:0;z-index:-1;pointer-events:none;overflow:hidden';
function orb(c,size,x,y,speed){var o=doc.createElement('div');o.className='fx-l';o.dataset.s=speed;
 o.style.cssText='position:absolute;left:'+x+';top:'+y+';width:'+size+'px;height:'+size+'px;border-radius:50%;filter:blur(90px);opacity:.55;background:'+c;
 wrap.appendChild(o);return o;}
orb('radial-gradient(circle,#0891b2,transparent 70%)',620,'-8%','-10%',0.10);
orb('radial-gradient(circle,#7c3aed,transparent 70%)',700,'62%','8%',0.18);
orb('radial-gradient(circle,#db2777,transparent 70%)',520,'18%','62%',0.28);
orb('radial-gradient(circle,#2563eb,transparent 70%)',560,'72%','70%',0.14);
var grid=doc.createElement('div');grid.className='fx-l';grid.dataset.s=0.05;
grid.style.cssText='position:absolute;inset:-10% 0;opacity:.18;background-image:linear-gradient(rgba(148,163,184,.25) 1px,transparent 1px),linear-gradient(90deg,rgba(148,163,184,.25) 1px,transparent 1px);background-size:60px 60px;-webkit-mask-image:radial-gradient(ellipse at center,#000 30%,transparent 75%);mask-image:radial-gradient(ellipse at center,#000 30%,transparent 75%)';
wrap.appendChild(grid);
var cv=doc.createElement('canvas');cv.style.cssText='position:absolute;inset:0;width:100%;height:100%';wrap.appendChild(cv);
doc.body.appendChild(wrap);
var layers=[].slice.call(wrap.querySelectorAll('.fx-l')), sy=0, mx=0, my=0, tx=0, ty=0;
function apply(){ layers.forEach(function(l){var s=+l.dataset.s; l.style.transform='translate3d('+(mx*s*-60)+'px,'+(-sy*s+my*s*-60)+'px,0)';}); }
doc.addEventListener('scroll',function(e){var t=e.target; sy=(t&&t.scrollTop)||P.scrollY||0; apply();},true);
doc.addEventListener('mousemove',function(e){mx=e.clientX/P.innerWidth-.5; my=e.clientY/P.innerHeight-.5; apply();});
/* particles */
var ctx=cv.getContext('2d'), W=0,H=0, N=55, pts=[];
function size(){W=cv.width=P.innerWidth;H=cv.height=P.innerHeight;} size(); P.addEventListener('resize',size);
for(var i=0;i<N;i++) pts.push({x:Math.random()*2000,y:Math.random()*1200,vx:(Math.random()-.5)*.35,vy:(Math.random()-.5)*.35,r:Math.random()*1.8+.6});
function tick(){ if(doc.hidden){requestAnimationFrame(tick);return;}
 ctx.clearRect(0,0,W,H);
 for(var i=0;i<N;i++){var p=pts[i]; p.x+=p.vx; p.y+=p.vy; if(p.x<0)p.x=W; if(p.x>W)p.x=0; if(p.y<0)p.y=H; if(p.y>H)p.y=0;
  ctx.beginPath();ctx.arc(p.x,p.y,p.r,0,6.283);ctx.fillStyle='rgba(125,211,252,.35)';ctx.fill();
  for(var j=i+1;j<N;j++){var q=pts[j],dx=p.x-q.x,dy=p.y-q.y,d=dx*dx+dy*dy; if(d<14000){ctx.strokeStyle='rgba(125,211,252,'+(0.10*(1-d/14000))+')';ctx.lineWidth=.7;ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke();}}}
 requestAnimationFrame(tick);} tick();
/* 3D tilt: cards turn toward the mouse */
var SEL='[data-testid="stMetric"],[data-testid="stPlotlyChart"],.node,[data-testid="stExpander"]', cur=null;
function untilt(el){ if(!el) return; el.style.transform=''; el.style.boxShadow=''; el.classList.remove('fx-tilt'); }
doc.addEventListener('mousemove',function(e){
 var el=e.target&&e.target.closest?e.target.closest(SEL):null;
 if(cur&&cur!==el){untilt(cur);cur=null;}
 if(!el) return; cur=el; el.classList.add('fx-tilt');
 var r=el.getBoundingClientRect(), x=(e.clientX-r.left)/r.width-.5, y=(e.clientY-r.top)/r.height-.5, max=el.offsetHeight>260?3:9;
 el.style.transform='perspective(900px) rotateX('+(-y*max)+'deg) rotateY('+(x*max*1.4)+'deg) translateZ(14px) scale(1.015)';
 el.style.boxShadow=(-x*28)+'px '+(-y*28+16)+'px 40px rgba(34,211,238,.22)';
},true);
doc.addEventListener('mouseleave',function(){untilt(cur);cur=null;});
/* count-up for metric numbers (changes only the text, never React's node) */
var re=/^([^0-9\-]*)(-?[0-9][0-9,]*\.?[0-9]*)(.*)$/;
function count(el){var n=el.firstChild; if(!n||n.nodeType!==3) return; var t=n.nodeValue; if(el.__fxDone===t||el.__fxBusy) return;
 var m=re.exec(t); if(!m){el.__fxDone=t;return;}
 var raw=m[2], target=parseFloat(raw.replace(/,/g,'')), dec=(raw.split('.')[1]||'').length, comma=raw.indexOf(',')>=0;
 el.__fxBusy=true; var t0=performance.now();
 (function step(now){var k=Math.min(1,(now-t0)/1100), e=1-Math.pow(1-k,3), v=target*e, s=v.toFixed(dec);
  if(comma){var pp=s.split('.');pp[0]=pp[0].replace(/\B(?=(\d{3})+(?!\d))/g,',');s=pp.join('.');}
  if(el.firstChild&&el.firstChild.nodeType===3) el.firstChild.nodeValue=m[1]+s+m[3];
  if(k<1) requestAnimationFrame(step); else {if(el.firstChild)el.firstChild.nodeValue=t; el.__fxBusy=false; el.__fxDone=t;}})(t0);}
var timer=null;
function scan(){[].forEach.call(doc.querySelectorAll('[data-testid="stMetricValue"]'),count);}
new P.MutationObserver(function(){clearTimeout(timer);timer=setTimeout(scan,120);}).observe(doc.body,{childList:true,subtree:true,characterData:true});
scan();
}catch(e){}})();
"""

# Hero banner shown on the Overview page: mouse-parallax layers inside its own frame.
_HERO = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;overflow:hidden;background:transparent;font-family:"Source Sans Pro",system-ui,sans-serif;color:#e5e7eb}
#hero{position:relative;height:100%;border-radius:22px;overflow:hidden;border:1px solid rgba(34,211,238,.35);
 background:linear-gradient(120deg,#0b1224,#14122e 50%,#0b1c2a);box-shadow:0 0 50px rgba(34,211,238,.18) inset;perspective:900px}
.l{position:absolute;will-change:transform;transition:transform .12s ease-out}
.orb{border-radius:50%;filter:blur(40px)}
.chip{padding:10px 16px;border-radius:14px;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.2);backdrop-filter:blur(6px);
 font-weight:700;font-size:15px;animation:fl 5s ease-in-out infinite;white-space:nowrap}
.chip b{display:block;font-size:26px;background:linear-gradient(90deg,#22d3ee,#a78bfa);-webkit-background-clip:text;background-clip:text;color:transparent}
.chip span{font-size:12px;font-weight:400;opacity:.8}
@keyframes fl{0%,100%{margin-top:0}50%{margin-top:-12px}}
#txt{left:36px;top:50%;transform:translateY(-50%)}
h1{margin:0;font-size:44px;line-height:1.05;font-weight:900;background:linear-gradient(90deg,#fff,#7dd3fc,#c4b5fd,#fff);background-size:300%;
 -webkit-background-clip:text;background-clip:text;color:transparent;animation:fx 7s linear infinite}
@keyframes fx{to{background-position:300% 0}}
p{margin:10px 0 0;font-size:17px;color:#cbd5e1;min-height:24px}
.cur{display:inline-block;width:2px;height:1em;background:#22d3ee;margin-left:3px;vertical-align:-2px;animation:b 1s steps(2) infinite}
@keyframes b{50%{opacity:0}}
.cube{position:relative;width:70px;height:70px;transform-style:preserve-3d;animation:cr 14s linear infinite}
.cube i{position:absolute;inset:0;border:2px solid rgba(34,211,238,.85);background:rgba(34,211,238,.10);display:flex;align-items:center;justify-content:center;font-size:30px;font-style:normal;box-shadow:0 0 18px rgba(34,211,238,.35) inset}
.cube i:nth-child(1){transform:translateZ(35px)}.cube i:nth-child(2){transform:rotateY(180deg) translateZ(35px)}
.cube i:nth-child(3){transform:rotateY(90deg) translateZ(35px)}.cube i:nth-child(4){transform:rotateY(-90deg) translateZ(35px)}
.cube i:nth-child(5){transform:rotateX(90deg) translateZ(35px)}.cube i:nth-child(6){transform:rotateX(-90deg) translateZ(35px)}
@keyframes cr{from{transform:rotateX(-20deg) rotateY(0)}to{transform:rotateX(-20deg) rotateY(360deg)}}
.stage{perspective:600px}
.ring{border:2px dashed rgba(34,211,238,.4);border-radius:50%;animation:spin 24s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
@media(max-width:700px){h1{font-size:28px}.chips{display:none}}
</style></head><body><div id="hero">
<div class="l orb" data-d="10" style="left:-60px;top:-80px;width:300px;height:300px;background:#0891b2;opacity:.55"></div>
<div class="l orb" data-d="22" style="right:-40px;bottom:-90px;width:340px;height:340px;background:#7c3aed;opacity:.6"></div>
<div class="l orb" data-d="34" style="left:44%;top:-60px;width:200px;height:200px;background:#db2777;opacity:.4"></div>
<div class="l" data-d="18" style="right:90px;top:20px;width:220px;height:220px"><div class="ring" style="width:100%;height:100%"></div></div>
<div class="l" data-d="14" style="right:150px;top:70px;width:120px;height:120px"><div class="ring" style="width:100%;height:100%;animation-direction:reverse"></div></div>
<div id="txt" class="l" data-d="6"><h1>Smart Reorder</h1><p><span id="ty"></span><i class="cur"></i></p></div>
<div class="chips">
<div class="l stage" data-d="60" style="right:520px;top:70px"><div class="cube"><i>&#128230;</i><i>&#128200;</i><i>&#128666;</i><i>&#128722;</i><i>&#128230;</i><i>&#128200;</i></div></div>
<div class="l" data-d="40" style="right:300px;top:30px"><div class="chip" style="animation-delay:0s"><b data-n="__A__">0</b><span>products tracked</span></div></div>
<div class="l" data-d="52" style="right:70px;top:60px"><div class="chip" style="animation-delay:-1.6s"><b data-n="__B__">0</b><span>need action now</span></div></div>
<div class="l" data-d="30" style="right:210px;bottom:24px"><div class="chip" style="animation-delay:-3.2s"><b data-n="__C__">0</b><span>units to order</span></div></div>
</div></div>
<script>
var lines=__LINES__, li=0, ci=0, del=false, ty=document.getElementById('ty');
function type(){var s=lines[li]; if(!del){ci++; ty.textContent=s.slice(0,ci); if(ci===s.length){del=true; return setTimeout(type,1800);} setTimeout(type,45);}
 else{ci--; ty.textContent=s.slice(0,ci); if(ci===0){del=false; li=(li+1)%lines.length;} setTimeout(type,22);}}
type();
document.querySelectorAll('[data-n]').forEach(function(el){var T=+el.dataset.n,t0=performance.now();
 (function f(n){var k=Math.min(1,(n-t0)/1400),e=1-Math.pow(1-k,3);el.textContent=Math.round(T*e).toLocaleString('en-US'); if(k<1)requestAnimationFrame(f);})(t0);});
var H=document.getElementById('hero'), L=[].slice.call(document.querySelectorAll('.l'));
H.addEventListener('mousemove',function(e){var r=H.getBoundingClientRect(),x=(e.clientX-r.left)/r.width-.5,y=(e.clientY-r.top)/r.height-.5;
 L.forEach(function(l){var d=+l.dataset.d; l.style.transform=(l.id==='txt'?'translateY(-50%) ':'')+'translate3d('+(x*d)+'px,'+(y*d)+'px,0)';});
 H.style.transform='rotateY('+(x*4)+'deg) rotateX('+(-y*4)+'deg)';});
H.addEventListener('mouseleave',function(){H.style.transform='';L.forEach(function(l){l.style.transform=l.id==='txt'?'translateY(-50%)':'';});});
</script></body></html>"""


def theme() -> None:
    """Add the styles and the moving background to the page."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.components.v1.html("<script>" + _BG_JS + "</script>", height=0)


def page_title(text: str) -> None:
    st.markdown(f'<div class="ptitle">{html.escape(str(text))}</div>', unsafe_allow_html=True)


def hero_html(products: int, need_action: int, units: float, lines=None) -> str:
    lines = lines or ["Know what to order before you run out.",
                      "Forecasts with a low-to-high range.",
                      "Orders, alerts and money at risk, in one place."]
    out = _HERO.replace("__A__", str(int(products))).replace("__B__", str(int(need_action)))
    out = out.replace("__C__", str(int(round(float(units)))))
    return out.replace("__LINES__", json.dumps([str(x) for x in lines]).replace("</", "<\\/"))


def hero(products: int, need_action: int, units: float) -> None:
    st.components.v1.html(hero_html(products, need_action, units), height=230)
