import assert from 'node:assert/strict'
import { stripTelegramFormatting } from './sanitize.ts'
import { homeZoom, idleAction, spinSpeed, ENTRANCE_MS, IDLE_MS, RETURN_HOME_MS } from './motion.ts'

assert.equal(stripTelegramFormatting(null), '')
assert.equal(stripTelegramFormatting(' **Luma** opens __paper__ garden\u200b '), 'Luma opens paper garden')
assert.equal(stripTelegramFormatting('~~Draft~~ \n\n\nIssue'), 'Draft\n\nIssue')
const idle = { idleMs: IDLE_MS, panelOpen: false, zoomedIn: false, reducedMotion: false }
assert.equal(idleAction(idle), 'spin')
assert.equal(idleAction({...idle, reducedMotion: true}), 'wait')
assert.equal(idleAction({...idle, panelOpen: true}), 'wait')
assert.equal(idleAction({...idle, zoomedIn: true, idleMs: RETURN_HOME_MS}), 'go-home')
assert.ok(spinSpeed(0) > spinSpeed(ENTRANCE_MS))
assert.equal(spinSpeed(ENTRANCE_MS), spinSpeed(2 * ENTRANCE_MS))
assert.ok(Math.abs(homeZoom(800, 600) - homeZoom(400, 300) - 1) < 1e-9)
console.log('10 UI assertions passed')
