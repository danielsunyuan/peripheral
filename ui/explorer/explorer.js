function isVideoLike(item) {
  const mediaType = (item.media_type || '').toLowerCase();
  const mediaUrl = (item.media_url || '').toLowerCase();
  const link = (item.link || '').toLowerCase();
  return (
    mediaType.includes('video') ||
    /\.(mp4|mov|webm|m3u8)(\?|$)/.test(mediaUrl) ||
    link.includes('instagram.com/reel/') ||
    link.includes('youtube.com/watch') ||
    link.includes('youtu.be/') ||
    link.includes('tiktok.com/')
  );
}

function truncateWithEllipsis(text, maxLength) {
  if (!text) return null;
  if (text.length <= maxLength) return text;
  return `${text.slice(0, maxLength - 3)}...`;
}

function isVideoMediaUrl(url) {
  if (!url) return false
  const lower = url.toLowerCase()
  return /\.(mp4|mov|webm|m3u8)(\?|$)/.test(lower)
}

function videoUserFromTitle(title) {
  if (!title) return null
  const m = title.match(/^video by\s+(.+)$/i)
  return m?.[1]?.trim() || null
}

// Entity cards and related stories projected from local records only.
function related(items, entity, exclude, limit = 5) {
  return items.filter(item => item.id !== exclude && item.entities.includes(entity))
    .sort((a,b) => b.date.localeCompare(a.date)).slice(0,limit)
    .map(item => ({id:item.id, title:item.title, summary:item.text.slice(0,200),
      desk:item.desk ?? 'Unknown source', published:item.date}))
}
function highlight(text, name) {
  if (!name) return [text]
  const escaped = name.replace(/[.*+?^$(){}|[\]\\]/g,'\\$&')
  return text.split(new RegExp('(' + escaped + ')','gi'))
}
function entityCards(item, index) {
  return item.entities.map(id => index[id]).filter(Boolean).sort((a,b) => a.rank-b.rank)
}
function mount(doc) {
  const entities = {
    press:{id:'press', type:'Organisation', name:'Luma Press', rank:1,
      description:'An independent publisher of books, prints and paper installations.'},
    artist:{id:'artist', type:'Person', name:'Nia Quill', rank:2,
      description:'The paper artist behind a folding garden and a series of popup books.'},
    studio:{id:'studio', type:'Organisation', name:'Orlo Studio', rank:1,
      description:'A design studio producing exhibitions and hands-on workshops.'}
  }
  const reports = [
    {id:'garden',date:'2040-05-04',desk:'Kite',title:'A garden made of paper opens this weekend',
     text:'Luma Press has invited Nia Quill to turn a stack of discarded proofs into a garden. Visitors can fold a flower and add it to the installation. Luma Press will recycle the paper after the exhibition.',
     entities:['artist','press']},
    {id:'books',date:'2040-05-02',desk:'Reed',title:'A small print run for a book that unfolds',
     text:'Nia Quill and Luma Press have produced a book that unfolds into a paper greenhouse. Each copy folds flat again for the trip home.',
     entities:['artist','press'],media_url:'book.webm'},
    {id:'workshop',date:'2040-04-28',desk:'Quill',title:'A studio opens its workbench to beginners',
     text:'Orlo Studio is hosting a workshop with Nia Quill. Participants will learn to make hinges and springs from a single sheet of paper.',
     entities:['studio','artist'],media_type:'video'},
    {id:'poster',date:'2040-04-21',desk:'Kite',title:'From print offcuts to exhibition posters',
     text:'Orlo Studio is making a set of posters with Luma Press. The partners will print each design on leftover stock.',
     entities:['studio','press']}
  ]
  const get = id => doc.getElementById(id)
  function el(tag,text) {
    const node = doc.createElement(tag)
    node.textContent = text
    return node
  }
  function choose(report,selected) {
    const cards = entityCards(report,entities)
    const active = cards.find(card => card.id === selected) || cards[0]
    get('headline').textContent = report.title
    get('byline').textContent = report.desk + ' / ' + report.date + (isVideoLike(report) ? ' / Video report' : '')
    get('text').replaceChildren(...highlight(report.text,active.name).map((part,i) => el(i%2 ? 'mark' : 'span',part)))
    get('entities').replaceChildren(...cards.map(card => {
      const btn = el('button',card.name)
      btn.setAttribute('aria-pressed',String(card.id === active.id))
      btn.onclick = () => { choose(report,card.id); get('entities').querySelector('[aria-pressed=true]').focus() }
      return btn
    }))
    get('kind').textContent = active.type
    get('name').textContent = active.name
    get('description').textContent = active.description
    get('related').replaceChildren(...related(reports,active.id,report.id).map(row => {
      const btn = el('button','')
      btn.append(el('small',row.desk+' / '+row.published),el('strong',truncateWithEllipsis(row.title,95)))
      btn.onclick = () => { choose(reports.find(item => item.id === row.id),active.id); get('headline').focus() }
      return btn
    }))
  }
  choose(reports[0])
}
if (typeof document !== 'undefined') mount(document)
if (typeof module !== 'undefined') module.exports = {related,highlight,entityCards,isVideoLike,truncateWithEllipsis,isVideoMediaUrl,videoUserFromTitle,mount}
