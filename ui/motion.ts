export const HOME_LATITUDE = 26
export const IDLE_MS = 10_000
export const RETURN_HOME_MS = 60_000
export const ENTRANCE_MS = 5_500
const IDLE_DEG_PER_SECOND = 0.9
const ENTRANCE_MULTIPLIER = 12

/** Spin speed: a fast entrance easing down to the idle drift. */
export function spinSpeed(msSinceEntrance: number): number {
  const progress = Math.min(1, Math.max(0, msSinceEntrance / ENTRANCE_MS))
  return IDLE_DEG_PER_SECOND * (1 + (ENTRANCE_MULTIPLIER - 1) * (1 - progress) ** 5)
}

export type IdleAction = 'wait' | 'spin' | 'go-home'

/** What the globe should do on its own, given how long the person has left it alone. */
export function idleAction(state: { idleMs: number; panelOpen: boolean; zoomedIn: boolean; reducedMotion: boolean }): IdleAction {
  if (state.panelOpen || state.reducedMotion || state.idleMs < IDLE_MS) return 'wait'
  if (!state.zoomedIn) return 'spin'
  return state.idleMs >= RETURN_HOME_MS ? 'go-home' : 'wait'
}

/** Zoom at which the whole globe fits the viewport. Perspective draws it about 10% smaller than its true radius. */
export function homeZoom(width: number, height: number): number {
  const radius = Math.min(width * 0.44, height * 0.39)
  return Math.log2((2 * Math.PI * radius) / 0.9 / 512)
}
