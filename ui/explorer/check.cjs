const test = require('node:test')
const assert = require('node:assert/strict')
const ui = require('./explorer.js')

test('literal highlighting preserves punctuation and original case', () => {
  assert.deepEqual(ui.highlight('A+B and a+b','A+B'),['','A+B',' and ','a+b',''])
  assert.deepEqual(ui.highlight('abc',''),['abc'])
})
test('related reports exclude the open article and unrelated desks', () => {
  const article = {date:'2040-05-01',entities:['a'],text:'x'.repeat(250)}
  const items = [{...article,id:'x'}, {...article,id:'y'}, {...article,id:'z',entities:[]}]
  const result = ui.related(items,'a','x')
  assert.deepEqual(result.map(r => r.id), ['y'])
  assert.equal(result[0].summary.length,200)
})
test('entity cards are ranked and missing references are ignored', () => {
  const index = {a:{rank:2},b:{rank:1}}
  assert.deepEqual(ui.entityCards({entities:['a','missing','b']},index), [index.b,index.a])
})
test('media projections work without media requests', () => {
  assert.ok(ui.isVideoLike({media_type:'VIDEO'}))
  assert.ok(ui.isVideoMediaUrl('arts.MP4?preview'))
  assert.equal(ui.videoUserFromTitle('Video by Kite'),'Kite')
  assert.equal(ui.isVideoLike({}), false)
})
test('truncation handles short and missing text', () => {
  assert.equal(ui.truncateWithEllipsis(null,10),null)
  assert.equal(ui.truncateWithEllipsis('abc',10),'abc')
  assert.equal(ui.truncateWithEllipsis('abcdef',5),'ab...')
})
