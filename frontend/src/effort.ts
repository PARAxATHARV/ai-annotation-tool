// Measures annotation effort on one image: active time, clicks, key presses and edits.
// Time only runs while the tab is visible, so a break doesn't inflate the numbers.
export class EffortTracker {
  private start = performance.now()
  private active = 0
  clicks = 0
  keys = 0
  edits = 0
  accepted = 0
  rejected = 0
 
  private onVisibility = () => {
    if (document.hidden) {
      this.active += performance.now() - this.start
    } else {
      this.start = performance.now()
    }
  }
 
  constructor() {
    document.addEventListener('visibilitychange', this.onVisibility)
  }
 
  seconds() {
    const running = document.hidden ? 0 : performance.now() - this.start
    return (this.active + running) / 1000
  }
 
  stop() {
    document.removeEventListener('visibilitychange', this.onVisibility)
  }
 
  touched() {
    return this.clicks + this.keys + this.edits > 0
  }
}
 