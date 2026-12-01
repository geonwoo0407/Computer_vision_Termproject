const $ = id => document.getElementById(id);
const role = document.body.dataset.role;
let state, selected = role === 'student' ? null : 1, pending = false, offset = 0, live;
const adminLabels = new Map(Array.from(document.querySelectorAll('.legend [data-admin-state]'),
  node => [node.dataset.adminState, node.textContent]));
const floor = $('seats');
const desks = new Map(Array.from(floor.querySelectorAll('[data-seat-id]'),
  button => [Number(button.dataset.seatId), button]));
// Touch and trackpad scrolling are native. Add grab-to-scroll for a mouse.
let mouseDrag = null;
floor.addEventListener('pointerdown', event => {
  if (event.pointerType === 'mouse' && event.button === 0 && event.target.closest('.seat-banks')) {
    mouseDrag = {startX: event.clientX, startY: event.clientY, scrollLeft: floor.scrollLeft, scrollTop: floor.scrollTop};
  }
});
floor.addEventListener('pointermove', event => {
  if (!mouseDrag || event.pointerType !== 'mouse') return;
  const dx = event.clientX - mouseDrag.startX;
  const dy = event.clientY - mouseDrag.startY;
  if (!floor.hasPointerCapture(event.pointerId)) {
    if (Math.hypot(dx, dy) < 6) return;
    floor.setPointerCapture(event.pointerId);
    floor.classList.add('dragging');
  }
  floor.scrollLeft = mouseDrag.scrollLeft - dx;
  floor.scrollTop = mouseDrag.scrollTop - dy;
});
function endMouseDrag() {
  mouseDrag = null;
  floor.classList.remove('dragging');
}
window.addEventListener('pointerup', endMouseDrag);
floor.addEventListener('pointercancel', endMouseDrag);
window.addEventListener('blur', endMouseDrag);
floor.addEventListener('click', event => {
  const desk = event.target.closest('[data-seat-id]');
  if (!desk || desk.disabled) return;
  selected = Number(desk.dataset.seatId);
  draw();
  if (role === 'student') { showStudentDialog('seat'); return; }
  $('detail').scrollIntoView({behavior:'smooth',block:'nearest'});
});

let mapScale = 1;
const minScale = 0.5, maxScale = 2;
function pointOnMap(x, y) {
  return {x: (floor.scrollLeft + x) / mapScale, y: (floor.scrollTop + y) / mapScale};
}
function zoomMap(scale, x = floor.clientWidth / 2, y = floor.clientHeight / 2, anchor = pointOnMap(x, y)) {
  mapScale = Math.max(minScale, Math.min(maxScale, scale));
  floor.style.setProperty('--map-scale', mapScale);
  floor.scrollLeft = anchor.x * mapScale - x;
  floor.scrollTop = anchor.y * mapScale - y;
  $('zoom-reset').textContent = Math.round(mapScale * 100) + '%';
  $('zoom-out').disabled = mapScale <= minScale;
  $('zoom-in').disabled = mapScale >= maxScale;
}
$('zoom-out').onclick = () => zoomMap(mapScale - 0.25);
$('zoom-in').onclick = () => zoomMap(mapScale + 0.25);
$('zoom-reset').onclick = () => zoomMap(1);
floor.addEventListener('wheel', event => {
  if (!event.deltaY || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return;
  event.preventDefault();
  const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? floor.clientHeight : 1;
  const factor = Math.exp(-event.deltaY * unit * 0.002);
  const rect = floor.getBoundingClientRect();
  zoomMap(mapScale * factor, event.clientX - rect.left - floor.clientLeft,
          event.clientY - rect.top - floor.clientTop);
}, {passive:false});

let pinch = null;
function touchGeometry(touches) {
  const [a, b] = touches;
  const rect = floor.getBoundingClientRect();
  return {x: (a.clientX + b.clientX) / 2 - rect.left - floor.clientLeft,
          y: (a.clientY + b.clientY) / 2 - rect.top - floor.clientTop,
          distance: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)};
}
floor.addEventListener('touchstart', event => {
  if (event.touches.length !== 2) { pinch = null; return; }
  const {x, y, distance} = touchGeometry(event.touches);
  if (distance > 0) {
    event.preventDefault();
    pinch = {distance, scale: mapScale, anchor: pointOnMap(x, y)};
  }
}, {passive:false});
floor.addEventListener('touchmove', event => {
  if (!pinch || event.touches.length !== 2) return;
  event.preventDefault();
  const {x, y, distance} = touchGeometry(event.touches);
  zoomMap(pinch.scale * distance / pinch.distance, x, y, pinch.anchor);
}, {passive:false});
floor.addEventListener('touchend', () => {pinch = null;});
floor.addEventListener('touchcancel', () => {pinch = null;});
function element(tag, text, cls) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function control(container, label, click, disabled = false) {
  const b = element('button', label);
  b.disabled = disabled || pending || !connected;
  b.onclick = click;
  container.append(b);
  return b;
}
function elapsed(t) {
  const sec = Math.max(0, Math.floor((Date.now() + offset) / 1000 - t));
  return [Math.floor(sec / 3600), Math.floor(sec / 60) % 60, sec % 60]
    .map(n => String(n).padStart(2, '0')).join(':');
}
function tick() {
  for (const node of document.querySelectorAll('[data-since]'))
    node.textContent = elapsed(Number(node.dataset.since));
}
function adminSeatState(seat) {
  if (seat.return_pending) return seat.return_reason === 'empty' ? 'exit-return-pending' : 'away-return-pending';
  if (seat.cleanup_pending) return 'cleanup-pending';
  if (seat.occupied) return seat.reserved ? 'in-use' : 'unreserved-use';
  if (seat.away) return seat.reserved ? 'away' : 'unreserved-away';
  const belongingsState = belongingsDisplayState(seat);
  if (belongingsState) return belongingsState;
  if (adminLabels.has(seat.admin_status)) return seat.admin_status;
  return seat.color === 'empty' ? 'available' : 'in-use';
}
function unreservedInUse(seat) {
  return !seat.reserved && (seat.occupied || seat.belongings || seat.away);
}
function belongingsDisplayState(seat) {
  if (seat.return_pending || seat.cleanup_pending || seat.away || seat.reserved || seat.occupied || !seat.belongings) return null;
  if (seat.belongings_owner_elsewhere) return 'belongings';
  if (seat.belongings_pending_until != null &&
      Date.now() + offset < seat.belongings_pending_until * 1000) return 'checking';
  return null;
}
function studentSeatAvailable(seat) {
  return !seat.return_pending && !seat.cleanup_pending && !seat.reserved && !seat.occupied &&
    (seat.color === 'empty' || (seat.belongings && (!seat.away || seat.belongings_owner_elsewhere)));
}
let seatRefreshTimer;
function scheduleSeatRefresh() {
  clearTimeout(seatRefreshTimer);
  if (role !== 'student' && role !== 'admin') return;
  const now = Date.now() + offset;
  const deadlines = state.seats.filter(s => belongingsDisplayState(s) === 'checking')
    .map(s => s.belongings_pending_until * 1000);
  if (role === 'student' && state.departure_warning) {
    const w = state.departure_warning;
    for (const deadline of [w.warning_at, w.return_at, w.valid_until == null ? null : w.valid_until + 0.001])
      if (deadline != null && deadline * 1000 > now) deadlines.push(deadline * 1000);
  }
  // Camera observations may be deduplicated; refresh timed notices without a new SSE event.
  if (deadlines.length) {
    seatRefreshTimer = setTimeout(() => draw(), Math.max(1, Math.min(...deadlines) - now));
  }
}
function seatLabel(seat) {
  if (role === 'admin') return adminLabels.get(adminSeatState(seat));
  if (role === 'student') {
    return studentSeatAvailable(seat) ? '이용 가능' : '이용 중';
  }
  return seat.status;
}
function drawMap() {
  for (const s of state.seats) {
    const desk = desks.get(s.id);
    if (!desk) continue;
    desk.disabled = false;
    if (role === 'admin') {
      desk.className = 'desk';
      desk.dataset.adminState = adminSeatState(s);
    } else {
      const color = role === 'student' ? (studentSeatAvailable(s) ? 'empty' : 'reserved') : s.color;
      desk.className = 'desk ' + color;
    }
    desk.setAttribute('aria-pressed', String(selected === s.id));
    desk.replaceChildren(element('strong', String(s.id).padStart(2,'0')),
      element('span', seatLabel(s)));
    if (role === 'admin' && (s.reserved || s.occupied)) {
      desk.append(element('small', s.owner_name || '예약자 미확인', 'owner-name'));
    }
    if (role !== 'student' && s.away) {
      const clock = element('small', '');
      clock.dataset.since = s.away_since;
      desk.append(clock);
    }
  }
}
function drawDetail() {
  const s = state.seats.find(seat => seat.id === selected);
  const panel = $('detail');
  const heading = element('h2', selected + '번 좌석 · ');
  const label = element('span', seatLabel(s));
  if (role === 'admin') label.dataset.adminState = adminSeatState(s);
  heading.append(label);
  panel.replaceChildren(heading);
  if (role !== 'student') panel.append(element('p', '사람 ' + (s.occupied?'감지':'없음') + ' · 소지품 ' + (s.belongings?'있음':'없음')));
  const actions = element('div','','actions');
  panel.append(actions);
  const action = (name, extra={}) => send({action:name, seat_id:s.id, ...extra});
  function owner(name) {
    const number = prompt('예약할 학생의 학번을 입력하세요.');
    if (number?.trim()) action(name, {student_number:number.trim()});
  }
  if(role==='admin') {
    if (s.return_pending) {
      panel.append(element('p', s.return_reason === 'empty'
        ? '퇴실 반납 대기입니다. 좌석이 비어 있는지 확인한 뒤 반납을 눌러 주세요.'
        : '소지품을 정리하는 동안 반납 대기를 유지합니다. 정리가 끝나면 반납을 눌러 주세요. 학생에게 즉시 이용 가능으로 표시됩니다.', 'cleanup-notice'));
      control(actions, '반납', () => action('force_return'));
      control(actions, '반납 요청 취소', () => action('cancel_cleanup'));
    }
    if (s.cleanup_pending) {
      panel.append(element('p', '소지품 정리 후 반납을 눌러 주세요. 학생에게 즉시 이용 가능으로 표시됩니다.', 'cleanup-notice'));
      control(actions, '반납', () => action('force_return'));
      control(actions, '정리 요청 취소', () => action('cancel_cleanup'));
    }
    if(s.reserved) {
      panel.append(element('small','예약자 · '+(s.owner_name || '미확인')));
      control(actions,'예약자 지정',()=>owner('assign_owner'),s.cleanup_pending || s.return_pending);
      if (!s.return_pending) control(actions,'예약 권한 해제',()=>action('revoke'));
    } else if (!s.return_pending && !s.cleanup_pending) control(actions,'예약 권한 부여',()=>owner('grant'));
  }
  if(role==='demo') {
    for(const [label,occupied,belongings] of [
      ['착석 + 짐',true,true],['착석 · 짐 없음',true,false],
      ['사람 없음 + 짐',false,true],['사람·짐 없음',false,false]])
      control(actions,label,()=>action('detect',{source:'demo',occupied,belongings}),state.mode!=='demo');
    control(actions,s.reserved?'예약 해제':'예약 부여',()=>action(s.reserved?'revoke':'grant'));
  }
  if(role!=='student' && s.updated) panel.append(element('p','마지막 감지 · '+new Date(s.updated*1000).toLocaleTimeString()));
  if(role==='demo' && s.warning) panel.append(element('p','미예약 이용 또는 소지품 확인 필요','warning'));
}
function seatCounts() {
  if (role === 'admin') {
    const totals = new Map(Array.from(adminLabels.keys(), key => [key, 0]));
    for (const seat of state.seats) {
      const key = adminSeatState(seat);
      totals.set(key, totals.get(key) + 1);
    }
    return Array.from(totals, ([key, count]) => [adminLabels.get(key), count, key]);
  }
  return [
    ['전체 좌석', state.seats.length],
    ['예약 가능', state.seats.filter(s => s.color === 'empty').length],
    ['자리 비움', state.seats.filter(s => s.away).length],
    ['미예약 경고', state.seats.filter(s => s.warning).length],
  ];
}
function drawCleanupNotice() {
  const seats = state.seats.filter(s => s.return_pending || s.cleanup_pending).map(s => s.id);
  const notice = $('cleanup-notice');
  notice.hidden = !seats.length;
  notice.textContent = seats.length ? seats.join('번, ') + '번 좌석: 관리자 반납 또는 소지품 정리가 필요합니다. 해당 좌석을 선택해 확인하세요.' : '';
}
function draw() {
  scheduleSeatRefresh();
  if (role === 'student') { drawStudent(); return; }
  if (role === 'admin') drawCleanupNotice();
  $('mode').textContent = state.mode==='demo'?'시연 모드':'카메라 API 모드';
  $('summary').replaceChildren(...seatCounts().map(([label, count, key]) => {
    const box = element('div', '');
    if (key) box.dataset.adminState = key;
    box.append(element('span', label), element('strong', count + '석'));
    return box;
  }));
  drawMap(); drawDetail(); tick();
  if(role==='demo') {
    const box=$('controls');box.hidden=false;box.replaceChildren(element('h2','시연 설정'));
    for(const [mode,label] of [['demo','시연 모드'],['camera','카메라 API 모드']])
      control(box,label,()=>send({action:'mode',mode}),state.mode===mode);
    control(box,'전체 초기화',()=>{if(confirm('전체 좌석을 초기화할까요?'))send({action:'reset'});},state.mode!=='demo');
  }
}
function receive(data) {
  if(state && data.viewer_id === state.viewer_id && data.revision < state.revision) return;
  state=data;offset=data.server_time*1000-Date.now();draw();
}
let connected = false, retry = 1000, timer, generation = 0;
const prefix = 'seat-request:';
function status(ok, message) {
  connected = ok;
  $('connection').textContent = message;
  $('connection').dataset.online = String(ok);
  if (state) draw();
}
async function api(path, body) {
  const controller = new AbortController();
  const timeout = setTimeout(()=>controller.abort(), 8000);
  try {
    const response = await fetch(role === 'admin' ? path + '?view=admin' : path, {method:body?'POST':'GET', cache:'no-store',
      headers:body?{'Content-Type':'application/json', 'X-Seat-Viewer':state.viewer_id}:{}, body:body && JSON.stringify(body),
      signal:controller.signal});
    const data = await response.json();
    if (data.identity_changed) location.reload();
    if(response.status >= 500) throw Error();
    return {response, data};
  } finally {clearTimeout(timeout);}
}
async function send(body) {
  if(pending || !connected) return;
  pending=true;
  draw();
  const token=Array.from(crypto.getRandomValues(new Uint8Array(16)), n=>n.toString(16).padStart(2,'0')).join('');
  const key=prefix+state.viewer_id+':'+token;
  $('message').textContent='요청 처리 중…';
  try {
    localStorage.setItem(key, body.action);
    const {response,data}=await api('/api/action',{...body,request_id:token});
    localStorage.removeItem(key);
    if(response.ok) {
      receive(data);
    }
    if (role === 'student') studentActionResult(body.action, response.ok ? null : data.error);
    $('message').textContent=response.ok && role === 'student' ? '' : response.ok?'변경이 반영되었습니다.':data.error;
  } catch {
    $('message').textContent='요청 결과 확인 중 · 연결 복구 후 서버에서 확인합니다.';
    restart();
  } finally {pending=false;if(state) draw();}
}
function restart(delay=0) {
  const version=++generation;
  clearTimeout(timer);
  if(live) live.close();
  status(false,'연결 확인 중 · 표시된 좌석은 최신 상태가 아닐 수 있습니다.');
  timer=setTimeout(()=>sync(version),delay);
}
async function sync(version) {
  try {
    const {response,data}=await api('/api/seats');
    if(version!==generation) return;
    if(!response.ok) throw Error();
    receive(data);
    for(const key of Object.keys(localStorage).filter(k=>k.startsWith(prefix+data.viewer_id+':'))) {
      if(pending) break;
      const savedAction = localStorage.getItem(key);
      const result=await api('/api/result',{request_id:key.slice(key.lastIndexOf(':')+1)});
      if(version!==generation) return;
      if(!result.response.ok) throw Error();
      receive(result.data.state);
      $('message').textContent=result.data.error || '서버에서 변경 완료를 확인했습니다.';
      if (role === 'student') studentActionResult(savedAction, result.data.error);
      localStorage.removeItem(key);
    }
    if(!window.EventSource) {
      status(true,'서버 연결됨 · 주기적으로 갱신 중');
      retry=1000;
      timer=setTimeout(()=>sync(version),2000);
      return;
    }
    live=new EventSource(role === 'admin' ? '/api/live?view=admin' : '/api/live');
    const watchdog=()=>{
      clearTimeout(timer);
      timer=setTimeout(fail,15000);
    };
    live.onmessage=e=>{
      if(version!==generation) return;
      receive(JSON.parse(e.data));
      status(true,'실시간 연결됨');
      retry=1000;
      watchdog();
    };
    live.addEventListener('heartbeat',watchdog);
    live.onerror=fail;
    watchdog();
  } catch {fail();}
  function fail() {
    if(version!==generation) return;
    restart(retry);
    retry=Math.min(30000,retry*2);
  }
}
window.addEventListener('online',()=>restart());
window.addEventListener('offline',()=>restart());
window.addEventListener('pageshow',()=>{floor.scrollTo(0,0);restart();});
document.addEventListener('visibilitychange',()=>{if(!document.hidden)restart();});
if (role === 'student') initStudent();
else setInterval(tick,1000);
restart();
