// Optional offline typesetting helper. Reads a JSON list from stdin and emits SVG fragments.
const fs=require("node:fs")
const {mathjax}=require("mathjax-full/js/mathjax.js")
const {TeX}=require("mathjax-full/js/input/tex.js")
const {SVG}=require("mathjax-full/js/output/svg.js")
const {AllPackages}=require("mathjax-full/js/input/tex/AllPackages.js")
const {liteAdaptor}=require("mathjax-full/js/adaptors/liteAdaptor.js")
const {RegisterHTMLHandler}=require("mathjax-full/js/handlers/html.js")
const ad=liteAdaptor()
RegisterHTMLHandler(ad)
const tex=new TeX({packages:AllPackages})
const out=new SVG({fontCache:"global"})
const doc=mathjax.document("",{InputJax:tex,OutputJax:out})
const fragments=[]
const jobs=JSON.parse(fs.readFileSync(0,"utf8"))
let errors=0
for(const [display,src] of jobs) {
  const html=ad.outerHTML(doc.convert(src,{display:display,containerWidth:730}))
  if(html.includes('data-mml-node="merror"') || html.includes('data-mjx-error') ||
     html.includes('data-mjx-error=') || html.includes('fill="red"')) {
    console.error('Invalid equation',src,html.slice(0,420))
    errors++
  }
  fragments.push(html)
}
if(errors)throw Error('Invalid formula count '+errors)
process.stdout.write(JSON.stringify({fragments,defs:ad.outerHTML(out.fontCache.defs)}))
