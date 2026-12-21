"""Regenerate the optional offline reading copy. Requires markdown-it-py, Node, mathjax-full v3.
No external data or network is used. All maths in the saved index.html is pre-rendered.
"""
import re
import html
import json
from pathlib import Path
from subprocess import run
from markdown_it import MarkdownIt
from html.parser import HTMLParser
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[1]
chapters={
    'README.md':('00','结论和复核'),
    '01-game.md':('01','从物理到可延拓性'),
    '02-minimum.md':('02','精确的最小摘要'),
    '03-tolerance.md':('03','误差和安全重算'),
    '03b-computation.md':('03B','容差下的最小树'),
    '04-contact.md':('04','双路碰撞与条件胜率'),
    '04b-priority.md':('04B','先保护败招收益'),
    '05-pairs.md':('05','四万格的精确解'),
    '05-threshold.md':('05B','九维的精确代价'),
    '06-order.md':('06','读取次序的影响'),
    '07-factorization.md':('07','最少不等式条数')}
md=MarkdownIt('commonmark',{'html':False,'linkify':False,'typographer':False}).enable('table')
jobs=[]
def maths(m):
    text=(m[1] or m[2]).strip()
    display=m[1] is not None
    tag=re.search(r'\\tag\{([^{}]+)\}',text)
    if tag:text=text[:tag.start()]+text[tag.end():]
    jobs.append((display,text.strip(),tag.group(1) if tag else ''))
    return 'EQPLACEHOLDER'+str(len(jobs)-1)+'END'
nav=[]; parts=[]
for fn,(k,title) in chapters.items():
    nav.append(f'<a href="#p{k}"><b>{k}</b><span>{title}</span></a>')
    src=(ROOT/fn).read_text(encoding='utf-8')
    src=re.sub(r'\$\$([\s\S]*?)\$\$|\$([^$\r\n]+)\$',maths,src)
    # Block math between list items may have lost leading indentation in source.
    src=re.sub(r'(?m)^(\d+\. [^\n]+)\n(EQPLACEHOLDER\d+END)\n   ',r'\1\n\n   \2\n\n   ',src)
    fragment=md.render(src).replace('href="index.html"', 'href="#start"')
    for file,(to,_) in chapters.items():
        fragment=fragment.replace(f'href="{file}"',f'href="#p{to}"')
    fragment=fragment.replace('<table>','<div class="tablewrap"><table>').replace('</table>','</table></div>')
    fragment=fragment.replace('<p><strong>证明。</strong>','<p class="proof"><strong>证明。</strong>')
    fragment=re.sub(r'<p><strong>(定理 .+?)</strong>',r'<p class="thm"><strong>\1</strong>',fragment)
    if k=='00':
        fragment=re.sub(r'<h1>.*?</h1>','',fragment)
    counter=[0]
    def toc(m):
        counter[0]+=1
        key='p'+k+'s'+str(counter[0])
        return f'<h2 id="{key}">{m[1]} <a href="#{key}" aria-label="本节链接">§</a></h2>'
    fragment=re.sub(r'<h2>(.*?)</h2>',toc,fragment)
    parts.append(f'<article id="p{k}"><div class="entry">{k}　/　{title}</div>'+fragment+'</article>')
raw=json.dumps([j[:2] for j in jobs],ensure_ascii=False).encode("utf8")
r=run(['node',str(ROOT/'checks'/'render_math.cjs')],input=raw,capture_output=True)
if r.returncode:
    print(r.stderr.decode('utf8'));raise SystemExit(r.returncode)
parsed=json.loads(r.stdout)
assert len(parsed['fragments'])==len(jobs)
def substitute(m):
    i=int(m[1]);f=parsed['fragments'][i]
    display,src,tag=jobs[i]
    alt=html.escape(src,quote=True)
    f=f.replace('<mjx-container ',f'<mjx-container aria-label="{alt}" ',1)
    if display:
        extra=f'<span class="number">({html.escape(tag)})</span>' if tag else ''
        return f'<span class="display">{f}{extra}</span>'
    return f'<span class="inline">{f}</span>'
content=re.sub(r'EQPLACEHOLDER(\d+)END',substitute,''.join(parts))
css="""
*{box-sizing:border-box}html{scroll-padding-top:24px}body{margin:0;background:#faf9f5;color:#173438;
font:17px/1.92 'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif;overflow-wrap:anywhere}
a{color:#08675d;text-decoration-color:#a8ccc2;text-underline-offset:.19em}
a:hover{color:#a8421c}a:focus-visible{outline:3px solid #dc8849}
.frame{max-width:1200px;margin:auto;display:grid;grid-template-columns:235px minmax(0,1fr);gap:48px;padding:0 31px 50px}
main{min-width:0;max-width:855px}aside{align-self:start;padding:35px 0 16px;position:sticky;top:0;max-height:100vh;overflow:auto}
nav{display:grid;gap:4px}nav a{display:grid;align-items:baseline;grid-template-columns:43px 1fr;text-decoration:none;
color:#314f53;line-height:1.45;padding:10px 8px;font-size:.89rem}
nav a:hover{background:#eef2eb}nav b,.entry,.series,.number{font:600 13px/1.4 Consolas,'Microsoft YaHei',monospace;color:#13786b}
.brand{display:block;margin:0 0 18px 8px;font-weight:bold;text-decoration:none;letter-spacing:.1em}
header{margin-top:36px;margin-bottom:30px;padding:36px 36px 32px;background:#133f41;color:#f3f7f1;border-radius:4px}
.series{color:#9fdbc7;letter-spacing:.13em}header h1{font-size:clamp(31px,3.3vw,48px);line-height:1.36;margin:20px 0 16px}
header p{margin:0;max-width:34em;color:#dbede5;font-size:1rem}h1,h2,h3{line-height:1.48;text-wrap:pretty}
article{padding:36px 0 26px;border-top:1px solid #c5d6d2}article h1{font-size:1.96rem;margin:14px 0 22px}
h2{margin:2.2em 0 .7em;color:#165f5c;font-size:1.42rem}
h2 a{text-decoration:none;color:#6c9389;font-size:16px}
h3{font-size:1.15rem;margin:1.7em 0 .2em}p{margin:.92em 0}ul,ol{padding-left:1.65em}li{padding-left:.2em;margin:.45em 0}
strong{color:#103e43}p.thm{border-left:4px solid #288678;background:#edf5ef;padding:15px 20px}
code,pre{font: .92rem/1.65 Consolas,monospace;background:#edf0ed}
pre{padding:15px 20px;overflow-x:auto}code{overflow-wrap:anywhere}
.tablewrap,.display{max-width:100%;overflow-x:auto;margin:19px 0}
table{width:100%;border-collapse:collapse;background:#fff;font-size:.93rem;line-height:1.65}
th,td{padding:10px 11px;border-bottom:1px solid #d5ded8;text-align:left;min-width:2.4em}
th{color:#1a5149;background:#e0eee9}td[style*="right"]{font-variant-numeric:tabular-nums}
.display{display:flex;align-items:center;gap:1.5em;background:#fff;border-radius:3px;padding:16px 18px;font-size:1.05rem}
.display mjx-container{margin:auto;flex:0 0 auto}.number{white-space:nowrap;font-weight:400}
.inline{display:inline-block;vertical-align:baseline;max-width:100%;line-height:1.25}
.inline svg{max-width:100%;overflow:visible}mjx-container svg{font-family:'Cambria Math','Times New Roman','Microsoft YaHei',serif}
mjx-container text{font-family:'Microsoft YaHei','PingFang SC',sans-serif!important}
article:target>.entry{color:#b84a1d}article>p:last-child{font-size:.93rem;color:#466364}
@media(max-width:960px){.frame{display:block;padding:0 20px 28px}main{margin:auto}aside{position:static;max-height:none;padding:20px 0 0}
nav{grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:0}nav a{font-size:.84rem;padding:6px 3px}header{margin:18px 0;padding:23px}
.brand{margin-bottom:8px}body{font-size:16px}article h1{font-size:1.6rem}h2{font-size:1.24rem}.display{font-size:.97rem}}
@media print{.frame{display:block;padding:0}body{background:white;font:11pt/1.65 'Microsoft YaHei',sans-serif}
aside{display:none}article{break-before:page;border:0}article#p00{break-before:auto}header{background:white;border-bottom:1px solid;color:#173438;margin:0;padding:12px}
header p,.series{color:#173438}h2,h3,h1{break-after:avoid}pre,tr,.display{break-inside:avoid}.display,.tablewrap{overflow:visible}a{text-decoration:none}}
"""
page='''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>四艇博弈 · 可延拓关系的最小计算结构</title><style>'''+css+'''</style></head><body id="start"><svg xmlns="http://www.w3.org/2000/svg" aria-hidden="true" width="0" height="0" style="position:absolute">'''+parsed['defs']+'''</svg>
<div class="frame"><aside><a class="brand" href="#start">四艇博弈　/　目录</a><nav aria-label="章节">'''+''.join(nav)+'''</nav></aside>
<main><header><div class="series">四艇博弈　/　数学研究笔记</div><h1>可延拓关系的<br>最小计算结构</h1>
<p>两份计划在什么条件下能安全互换？让对手按真实可见的信息补救，用一条共同反制检验它们。</p></header>'''+content+'''</main></div></body></html>'''
class Check(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=set();self.links=set();self.maths=0
    def handle_starttag(self,t,a):
        z=dict(a)
        if t=='mjx-container':self.maths+=1
        assert t not in ('script','iframe','img')
        if 'id' in z:
            assert z['id'] not in self.ids,z['id']
            self.ids.add(z['id'])
        for k in ['href','xlink:href']:
            if k in z:self.links.add(z[k])
c=Check()
c.feed(page);c.close()
assert c.maths==len(jobs) and 'EQPLACEHOLDER' not in page
for u in c.links:
    if u.startswith('#'):assert u[1:] in c.ids,u
    elif not u.startswith('https://'):assert (ROOT/unquote(u)).is_file(),u
(ROOT/'index.html').write_text(page,encoding='utf-8',newline='\n')
print('OK',len(parts),'chapters',len(jobs),'formulas',len(c.links),'distinct links including SVG refs',len(page.encode('utf-8')),'bytes')
