// Exercise the actual dialog logic without a browser or a running app server.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const elements = new Map();
const sent = [];
let clock = 1000000;
let timeout;
const context = vm.createContext({
  Date: {now: () => clock}, offset: 0,
  setTimeout: (fn, delay) => { timeout = {fn, delay}; return 1; },
  clearTimeout: () => { timeout = null; },
  $: id => {
    if (!elements.has(id)) elements.set(id, {});
    return elements.get(id);
  },
  role: 'student', roomName: '2F 일반열람실2', dialogKind: 'seat',
  dialogError: '', selected: 7, pending: false, connected: true,
  window: {}, state: {}, closeStudentDialog: () => {}, send: data => sent.push(data),
});

function loadFunction(file, name, nextName) {
  const source = fs.readFileSync(path.join(__dirname, '..', file), 'utf8');
  const start = source.indexOf(`function ${name}(`);
  const end = source.indexOf(`function ${nextName}(`, start);
  assert.ok(start >= 0 && end > start);
  vm.runInContext(source.slice(start, end), context, {filename: file});
}
loadFunction('static/app.js', 'adminSeatState', 'unreservedInUse');
loadFunction('static/app.js', 'unreservedInUse', 'seatLabel');
loadFunction('static/app.js', 'seatLabel', 'drawMap');
loadFunction('static/app.js', 'drawMap', 'drawDetail');
loadFunction('static/student.js', 'updateStudentDialog', 'drawStudent');

function show(fields, viewer = '학생', reservation = null) {
  context.state = {
    viewer_name: viewer, my_reservation: reservation,
    seats: [{id: 7, mine: false, reserved: false, occupied: false,
      belongings: false, away: false, color: 'unreserved', ...fields}],
  };
  vm.runInContext('updateStudentDialog()', context);
}

for (const fields of [
  {occupied: true},
  {belongings: true},
  {belongings: true, away: true},
  {away: true},
]) {
  show(fields);
  assert.equal(elements.get('dialog-prompt').textContent, fields.belongings
    ? '이 좌석에 소지품이 놓여 있습니다.' : '지금 이 좌석은 누군가 사용 중입니다.');
  assert.equal(elements.get('dialog-go').textContent, '그럼에도 예약하겠습니다');
  assert.equal(elements.get('dialog-go').disabled, false);
  assert.equal(elements.get('dialog-status').textContent, fields.belongings && !fields.away ? '이용 가능' : '이용 중');
  elements.get('dialog-go').onclick();
  assert.deepEqual(JSON.parse(JSON.stringify(sent.at(-1))), {
    action: 'reserve', seat_id: 7, confirm_occupied: true,
  });
}

show({reserved: true, belongings: true, away: true, color: 'reserved'});
assert.equal(elements.get('dialog-go').textContent, '확인');
const count = sent.length;
elements.get('dialog-go').onclick();
assert.equal(sent.length, count);

show({belongings: true, away: true}, null);
assert.equal(elements.get('dialog-go').textContent, '로그인');
show({belongings: true, away: true}, '학생', {seat_id: 8});
assert.equal(elements.get('dialog-go').textContent, '확인');
assert.match(elements.get('dialog-prompt').textContent, /이미 예약한 좌석/);

show({color: 'empty'});
assert.equal(elements.get('dialog-go').textContent, '배정');
elements.get('dialog-go').onclick();
assert.deepEqual(JSON.parse(JSON.stringify(sent.at(-1))), {action: 'reserve', seat_id: 7});

// An SSE update must keep confirmation available when a person leaves their bag.
show({occupied: true, belongings: true});
context.state.seats[0].occupied = false;
context.state.seats[0].away = true;
vm.runInContext('updateStudentDialog()', context);
assert.equal(elements.get('dialog-go').textContent, '그럼에도 예약하겠습니다');
context.state.seats[0].reserved = true;
vm.runInContext('updateStudentDialog()', context);
assert.equal(elements.get('dialog-go').textContent, '확인');

// Expire the grace period even when no new camera/SSE update arrives.
clock = 1000000;
show({belongings: true, belongings_pending_until: 1003});
assert.equal(elements.get('dialog-status').textContent, '이용 가능');
assert.equal(elements.get('dialog-go').textContent, '그럼에도 예약하겠습니다');
assert.doesNotMatch(elements.get('dialog-prompt').textContent, /사용 중|확인 중/);
context.draw = () => vm.runInContext('updateStudentDialog(); scheduleSeatRefresh()', context);
vm.runInContext('scheduleSeatRefresh()', context);
assert.equal(timeout.delay, 3000);
clock = 1002999;
vm.runInContext('updateStudentDialog()', context);
assert.equal(elements.get('dialog-status').textContent, '이용 가능');
clock = 1003000;
timeout.fn();
assert.equal(elements.get('dialog-status').textContent, '이용 가능');
assert.equal(elements.get('dialog-prompt').textContent, '이 좌석에 소지품이 놓여 있습니다.');
assert.equal(elements.get('dialog-go').textContent, '그럼에도 예약하겠습니다');
elements.get('dialog-go').onclick();
assert.equal(sent.at(-1).confirm_occupied, true);
assert.equal(timeout, null);

show({belongings: true, belongings_pending_until: 1003, belongings_owner_elsewhere: true, belongings_owner_seat_ids: [8]});
assert.equal(elements.get('dialog-status').textContent, '이용 가능');
assert.equal(elements.get('dialog-prompt').textContent, '8번 좌석 이용자의 소지품이 놓여 있습니다.');
assert.equal(elements.get('dialog-go').textContent, '그럼에도 예약하겠습니다');
assert.doesNotMatch(elements.get('dialog-prompt').textContent, /사용 중|확인 중/);
elements.get('dialog-go').onclick();
assert.equal(sent.at(-1).confirm_occupied, true);
vm.runInContext('scheduleSeatRefresh()', context);
assert.equal(timeout, null);
context.state.seats[0].belongings_owner_seat_ids = [9];
context.state.seats[0].away = true;
vm.runInContext('updateStudentDialog()', context);
assert.equal(elements.get('dialog-status').textContent, '이용 가능');
assert.equal(elements.get('dialog-prompt').textContent, '9번 좌석 이용자의 소지품이 놓여 있습니다.');
context.state.seats[0].away = false;
context.state.seats[0].belongings_owner_elsewhere = false;
context.state.seats[0].belongings_owner_seat_ids = [];
vm.runInContext('updateStudentDialog()', context);
assert.equal(elements.get('dialog-status').textContent, '이용 가능');
assert.equal(elements.get('dialog-prompt').textContent, '이 좌석에 소지품이 놓여 있습니다.');
assert.doesNotMatch(elements.get('dialog-prompt').textContent, /9번/);

// A real occupant or a reservation always takes precedence over bag-only display.
show({occupied: true, belongings: true, belongings_owner_elsewhere: true, belongings_pending_until: 2000});
assert.equal(elements.get('dialog-status').textContent, '이용 중');
show({reserved: true, belongings: true, belongings_owner_elsewhere: true, belongings_pending_until: 2000});
assert.equal(elements.get('dialog-status').textContent, '이용 중');
assert.equal(elements.get('dialog-go').textContent, '확인');

// A disappeared bag cancels the timer; client clock skew uses the server offset.
show({color: 'empty'});
vm.runInContext('scheduleSeatRefresh()', context);
assert.equal(timeout, null);
context.offset = -1000;
show({belongings: true, belongings_pending_until: 1003});
assert.equal(elements.get('dialog-status').textContent, '이용 가능');
vm.runInContext('scheduleSeatRefresh()', context);
assert.equal(timeout.delay, 1000);

const desk = {append: child => desk.children.push(child), setAttribute: () => {}, replaceChildren: (...children) => { desk.children = children; }};
context.desks = new Map([[7, desk]]);
context.element = (tag, text) => ({tag, text, dataset:{}});
vm.runInContext('drawMap()', context);
assert.equal(desk.className, 'desk empty');
assert.equal(desk.children[1].text, '이용 가능');
context.state.seats[0].belongings_owner_elsewhere = true;
vm.runInContext('drawMap()', context);
assert.equal(desk.className, 'desk empty');
assert.equal(desk.children[1].text, '이용 가능');
context.state.seats[0].occupied = true;
vm.runInContext('drawMap()', context);
assert.equal(desk.className, 'desk reserved');
assert.equal(desk.children[1].text, '이용 중');
context.state.seats[0].reserved = true;
vm.runInContext('drawMap()', context);
assert.equal(desk.className, 'desk reserved');
assert.equal(desk.children[1].text, '이용 중');
// The room's availability count follows the same rule as the student map.
loadFunction('static/student.js', 'drawDepartureWarning', 'drawStudent');
loadFunction('static/student.js', 'drawStudent', 'studentActionResult');
context.studentPage = 'rooms';
context.dialogKind = null;
context.offset = 0;
context.state.favorites = [];
context.state.seats = [
  {color: 'empty'},
  {belongings: true, belongings_pending_until: 2000},
  {belongings: true, belongings_owner_elsewhere: true},
  {belongings: true, belongings_pending_until: 1000},
  {occupied: true, belongings: true, belongings_pending_until: 2000},
  {reserved: true, belongings: true, belongings_owner_elsewhere: true},
  {cleanup_pending: true, belongings: true},
  {cleanup_pending: true, color: 'empty'},
];
context.$('availability-ring').style = {setProperty: () => {}};
context.$('favorite-list').replaceChildren = () => {};
vm.runInContext('drawStudent()', context);
assert.equal(elements.get('available-count').textContent, 4);

// Only the admin sees 'checking', and it expires without an SSE packet.
context.role = 'admin';
context.adminLabels = new Map([
  ['available', '예약 가능'], ['in-use', '이용 중'],
  ['checking', '확인 중'], ['belongings', '소지품 있음'],
  ['cleanup-pending', '소지품 정리 중'],
  ['away-return-pending', '자리비움 · 반납 대기'],
  ['exit-return-pending', '퇴실 · 반납 대기'],
  ['unreserved-use', '미예약 이용 중'], ['away', '자리비움'], ['unreserved-away', '미예약 자리비움'],
]);
context.state.seats = [{id: 7, color: 'unreserved', belongings: true, belongings_pending_until: 1003}];
desk.dataset = {};
clock = 1000000;
context.draw = () => vm.runInContext('drawMap(); scheduleSeatRefresh()', context);
context.draw();
assert.equal(desk.dataset.adminState, 'checking');
assert.equal(desk.children[1].text, '확인 중');
assert.equal(timeout.delay, 3000);
clock = 1003000;
timeout.fn();
assert.equal(desk.dataset.adminState, 'in-use');
assert.equal(timeout, null);
context.state.seats[0].belongings_owner_elsewhere = true;
context.draw();
assert.equal(desk.children[1].text, '소지품 있음');

// Cleanup locks both the map and the confirmation override, even after manual return.
context.role = 'student';
context.dialogKind = 'seat';
for (const fields of [
  {reserved: true, mine: true, belongings: true},
  {belongings: true},
  {color: 'empty', belongings: false},
]) {
  show({cleanup_pending: true, ...fields});
  assert.equal(elements.get('dialog-status').textContent, '이용 중');
  assert.equal(elements.get('dialog-go').textContent, '확인');
  const before = sent.length;
  elements.get('dialog-go').onclick();
  assert.equal(sent.length, before);
  vm.runInContext('drawMap()', context);
  assert.equal(desk.className, 'desk reserved');
}
show({color: 'empty', cleanup_pending: false});
assert.equal(elements.get('dialog-status').textContent, '이용 가능');
assert.equal(elements.get('dialog-go').textContent, '배정');

context.role = 'admin';
context.state.seats[0].cleanup_pending = true;
loadFunction('static/app.js', 'drawCleanupNotice', 'draw');
vm.runInContext('drawMap(); drawCleanupNotice()', context);
assert.equal(desk.dataset.adminState, 'cleanup-pending');
assert.equal(desk.children[1].text, '소지품 정리 중');
assert.match(elements.get('cleanup-notice').textContent, /7번 좌석: 관리자 반납 또는 소지품 정리/);
assert.equal(elements.get('cleanup-notice').hidden, false);
context.state.seats[0].cleanup_pending = false;
vm.runInContext('drawCleanupNotice()', context);
assert.equal(elements.get('cleanup-notice').hidden, true);

// Only the matching reservation owner sees the warning at the configured deadline.
context.role = 'student';
context.offset = 0;
context.state = {viewer_name:'학생', seats:[], my_reservation:{id:42},
  departure_warning:{seat_id:7, reservation_id:42, warning_at:1017, return_at:1020, limit_seconds:20, valid_until:1025}};
clock = 1016999;
vm.runInContext('drawDepartureWarning(); scheduleSeatRefresh()', context);
assert.equal(elements.get('departure-warning').hidden, true);
assert.equal(timeout.delay, 1);
clock = 1017000;
vm.runInContext('drawDepartureWarning()', context);
assert.equal(elements.get('departure-warning').hidden, false);
assert.match(elements.get('departure-warning').textContent, /7번.*돌아오.*20초.*관리자 반납 대기/);
context.state.my_reservation.id = 43;
vm.runInContext('drawDepartureWarning()', context);
assert.equal(elements.get('departure-warning').hidden, true);
context.state.my_reservation.id = 42;
clock = 1026000;
vm.runInContext('drawDepartureWarning()', context);
assert.equal(elements.get('departure-warning').hidden, true);
// The final diagram uses two student labels and separate administrative states.
for (const [fields, studentLabel, adminLabel] of [
  [{occupied:true, reserved:true}, '이용 중', '이용 중'],
  [{occupied:true}, '이용 중', '미예약 이용 중'],
  [{reserved:true, away:true, belongings:true}, '이용 중', '자리비움'],
  [{away:true, belongings:true}, '이용 중', '미예약 자리비움'],
  [{return_pending:true, return_reason:'belongings', belongings:true}, '이용 중', '자리비움 · 반납 대기'],
  [{reserved:true, return_pending:true, return_reason:'empty'}, '이용 중', '퇴실 · 반납 대기'],
  [{color:'empty'}, '이용 가능', '예약 가능'],
]) {
  context.role = 'student';
  show(fields);
  assert.equal(elements.get('dialog-status').textContent, studentLabel);
  if (fields.return_pending) assert.equal(elements.get('dialog-go').textContent, '확인');
  context.role = 'admin';
  vm.runInContext('drawMap()', context);
  assert.equal(desk.children[1].text, adminLabel);
  if (fields.occupied && !fields.reserved) {
    assert.equal(desk.dataset.adminState, 'unreserved-use');
    assert.ok(!desk.children.some(child => /예약자 미/.test(child.text || '')));
  }
}
// The administrator confirms cleanup using the real detail-panel button.
loadFunction('static/app.js', 'drawDetail', 'seatCounts');
context.role = 'admin';
context.element = (tag, text) => ({tag, text, dataset:{}, append:() => {}});
context.$('detail').replaceChildren = () => {};
context.$('detail').append = () => {};
const controls = [];
context.control = (container, label, onclick) => controls.push({label, onclick});
for (const flag of ['return_pending', 'cleanup_pending']) {
  controls.length = 0;
  context.state.seats = [{id:7, color:'unreserved', [flag]:true, return_reason:'belongings'}];
  vm.runInContext('drawDetail()', context);
  const button = controls.find(button => button.label === '반납');
  assert.ok(button);
  button.onclick();
  assert.deepEqual(JSON.parse(JSON.stringify(sent.at(-1))), {action:'force_return', seat_id:7});
}
context.role = 'student';
show({color:'empty', return_pending:false, cleanup_pending:false});
assert.equal(elements.get('dialog-status').textContent, '이용 가능');
assert.equal(elements.get('dialog-go').textContent, '배정');
console.log('Student/admin seat display and reservation checks passed.');
