const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

async function main() {
  const listeners = new Map(), notifications = [], opened = [];
  const worker = vm.createContext({URL, Date, caches: {}, self: {
    addEventListener: (name, fn) => listeners.set(name, fn),
    location: {origin:'https://hello-flask-seat.onrender.com'},
    registration: {showNotification: async (title, options) => notifications.push({title, options})},
    clients: {matchAll: async () => [], openWindow: async url => opened.push(url)}
  }});
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/sw.js'), 'utf8'), worker);
  let waiting;
  listeners.get('push')({data:{json:() => ({title:'좌석으로 돌아와 주세요', body:'20초 후 반납', expires_at:Date.now()/1000+10})},
    waitUntil: promise => {waiting = promise;}});
  await waiting;
  assert.equal(notifications[0].title, '좌석으로 돌아와 주세요');
  listeners.get('push')({data:{json:() => ({body:'돌아와 주세요', expires_at:0})},
    waitUntil: promise => {waiting = promise;}});
  await waiting;
  assert.equal(notifications[1].title, '좌석 예약 상태를 확인해 주세요');
  assert.doesNotMatch(notifications[1].options.body, /돌아와/);
  listeners.get('notificationclick')({notification:{close:() => {}}, waitUntil: promise => {waiting = promise;}});
  await waiting;
  assert.deepEqual(opened, ['https://hello-flask-seat.onrender.com/#ticket']);

  let click, permissionRequests = 0, subscription = null;
  const posts = [], button = {addEventListener: (name, fn) => {click = fn;}}, message = {};
  const registration = {pushManager: {
    getSubscription: async () => subscription,
    subscribe: async options => {
      assert.equal(options.userVisibleOnly, true);
      subscription = {toJSON: () => ({endpoint:'https://fcm.googleapis.com/test'})};
      return subscription;
    }
  }};
  const browser = vm.createContext({
    Uint8Array, atob, console,
    window: {isSecureContext:true, PushManager:{}, Notification:{}, addEventListener:() => {}},
    location: {protocol:'https:', hostname:'hello-flask-seat.onrender.com'},
    document: {getElementById: id => id === 'enable-push' ? button : id === 'push-message' ? message : null},
    navigator: {serviceWorker: {getRegistration: async () => registration, ready:Promise.resolve(registration)}},
    Notification: {requestPermission:async () => {permissionRequests++; return 'granted';}},
    state: {viewer_name:'학생', viewer_id:'student-1'},
    fetch: async (url, options) => {
      if (url === '/api/push/config') return {ok:true, json:async () => ({enabled:true, public_key:'AQID'})};
      posts.push({url, options});
      return {ok:true};
    }
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/pwa.js'), 'utf8'), browser);
  assert.equal(permissionRequests, 0);
  await click();
  assert.equal(permissionRequests, 1);
  assert.equal(posts[0].url, '/api/push/subscribe');
  assert.equal(posts[0].options.headers['X-Seat-Viewer'], 'student-1');
  assert.equal(button.textContent, '휴대폰 복귀 알림 켜짐');
  await browser.window.syncSeatPush('student-2');
  assert.equal(posts[1].options.headers['X-Seat-Viewer'], 'student-2');
  assert.equal(permissionRequests, 1);
  console.log('Push permission, account binding, background notification and expiry checks passed.');
}
main().catch(error => {console.error(error); process.exitCode = 1;});
