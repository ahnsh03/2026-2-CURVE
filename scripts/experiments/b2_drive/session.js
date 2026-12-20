// The score timer runs independently of MJPEG refreshes and debug switches.
// It tracks the last accepted source, not the browser's panel presentation time.
const session = new EventSource('/session');
const warning = document.createElement('div');
warning.id = 'b2-warning';
warning.setAttribute('role', 'status');
warning.hidden = true;
warning.style.cssText = [
  'position:absolute', 'left:2%', 'top:12%', 'max-width:63%',
  'padding:.55cqw .85cqw', 'background:#161a20f2', 'color:#ffbf70',
  'border-left:.35cqw solid currentColor', 'font:bold 1.35cqw monospace',
  'pointer-events:none'
].join(';');
notice.before(warning);
let scoreTimer;

function showWarning(blocked, delayLimitMs) {
  const messages = [];
  if (blocked) messages.push('RECORDING STOPPED · ' + blocked.replaceAll('_', ' '));
  if (delayLimitMs) messages.push('SCORE DELAY > ' + delayLimitMs + ' ms');
  const text = messages.join(' / ');
  if (warning.textContent !== text) warning.textContent = text;
  warning.hidden = !text;
}

session.onmessage = event => {
  const state = JSON.parse(event.data);
  clearTimeout(scoreTimer);
  const blocked = state.recording_blocked_reason;
  const limit = Math.round(1000 * state.score_delay_limit_seconds);
  showWarning(blocked, state.score_delayed ? limit : null);
  if (state.source_age_seconds !== null && !state.score_delayed) {
    scoreTimer = setTimeout(
      () => showWarning(blocked, limit),
      Math.max(0, limit - 1000 * state.source_age_seconds)
    );
  }
};

session.onerror = () => {
  clearTimeout(scoreTimer);
  showWarning(null, null);
  if (pending) {
    pending.onload = pending.onerror = null;
    pending.removeAttribute('src');
    pending = null;
  }
  image.removeAttribute('src');
  image.onerror();
};
session.onopen = () => {
  if (!image.hasAttribute('src')) updateView();
};
