// Render original TSX against the replay. Nothing is hydrated or fetched.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const deps = path.resolve(process.argv[2])
const ts = require('@babel/core')
const React = require(path.join(deps, 'react'))
const jsx = require(path.join(deps, 'react/jsx-runtime'))
const { renderToStaticMarkup } = require(path.join(deps, 'react-dom/server'))
const replay = JSON.parse(fs.readFileSync(0, 'utf8'))
const articles = replay.groups.map((group, index) => {
  const reports = group.map(id => replay.reports.find(r => r.id === id))
  return {
    slug: 'story-' + index, headline: reports[0].headline.replace(/\s+/g,' '),
    dek: reports.length + (reports.length === 1 ? ' report' : ' reports') + ' in this cluster',
    body: reports.map(r => 'Desk entry ' + r.id + ' · ' + r.headline),
    byline: 'Synthetic desk', section: 'Culture', readingMinutes: 1,
  }
})
const imports = {
  'react': React, 'react/jsx-runtime': jsx,
  'next/image': { __esModule: true, default: () => React.createElement('div', {className:'art'}, '✳') },
  '../../_data/sampleIssue': {sampleIssue:{
    articles, publishedAtISO: replay.date + 'T12:00:00Z', edition:'Replay',
    cityline:'Fictional newsroom', paperName:'The Peripheral', mastheadTagline:'Offline edition',
  }},
  '../StructuredDataNewsArticle': {StructuredDataNewsArticle: () => null},
}
function compile(file) {
  const result = ts.transformFileSync('ui/' + file, {
    configFile:false, babelrc:false,
    presets:[['@babel/preset-react',{runtime:'automatic'}], '@babel/preset-typescript'],
    plugins:['@babel/plugin-transform-modules-commonjs']
  })
  const exports = {}
  const local = name => {
    if (!Object.hasOwn(imports,name)) throw Error('Unsupported import')
    return imports[name]
  }
  Function('exports','require',result.code)(exports,local)
  return exports
}
const front = compile('FrontPageTabloid.tsx').FrontPageTabloid
const pipeline = compile('SentinelPipeline.tsx').default
assert.equal(typeof compile('ThemeContext.tsx').ThemeProvider,'function')
assert.equal(compile('sanitize.ts').stripTelegramFormatting('**Garden**'),'Garden')
assert.equal(compile('motion.ts').idleAction({idleMs:30000,reducedMotion:true}),'wait')
const paper = renderToStaticMarkup(React.createElement(front))
const chart = renderToStaticMarkup(React.createElement(pipeline))
for (const a of articles) assert.ok(paper.includes(a.headline))
assert.ok(chart.includes('SENTINEL PIPELINE'))
assert.doesNotMatch(paper + chart, /<script|<iframe|https?:|\b(?:src|href)=/i)
const header = `<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>The Peripheral · synthetic newsroom</title>
<style>
body{max-width:1120px;margin:32px auto;background:#faf8f0;color:#162422;padding:0 4%;font:17px Georgia,serif}
header,footer,.flex{display:flex;align-items:center;justify-content:space-between;gap:16px}
.grid{display:grid;grid-template-columns:1fr 2fr 1fr;gap:24px}
.grid .grid{grid-template-columns:1fr 1fr}.grid>*{min-width:0}
h1,h2,h3,p{margin:.45em 0}h1{font-size:clamp(42px,6vw,78px);text-align:center;letter-spacing:-.05em}
article h2{font-size:clamp(32px,4vw,54px);line-height:1;letter-spacing:-.04em}
.uppercase,summary,body>p{font:700 12px/1.6 system-ui;text-transform:uppercase;letter-spacing:.11em}
.h-px,hr{border:0;border-bottom:1px solid}section,aside,article{padding:14px 0;border-top:2px solid}
.art{background:#14594d;color:#f0d477;font-size:92px;text-align:center;margin:12px auto}
details{margin:30px 0;border-top:2px solid;padding:12px 0}summary{cursor:pointer}svg{max-width:32px}
@media(max-width:820px){.grid,header,footer,.flex{display:block}div[style]{column-count:1!important}}
</style><body><p>Synthetic fixture · all figures illustrative · decommissioned system</p>`
process.stdout.write(header + paper + '<details><summary>Historical pipeline diagram · original service labels</summary>' + chart + '</details></body></html>\n')
