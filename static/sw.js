const VERSION = 'seat-shell-v20';
const SHELL = ['/', '/static/style.css', '/static/app.js', '/static/student.js', '/static/student.css', '/static/icons/seoultech-emblem.gif', '/static/pwa.js', '/static/nav.js', '/static/icons/seat-192.png', '/static/icons/seat-512.png', '/static/icons/seat-maskable-512.png'];
self.addEventListener('install', event => {
  event.waitUntil(caches.open(VERSION).then(cache => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', event => {
  event.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(key => key.startsWith('seat-shell-') && key !== VERSION).map(key => caches.delete(key)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' || url.origin !== self.location.origin || url.pathname.startsWith('/api/')) return;
  if (url.pathname === '/' || url.pathname.startsWith('/static/')) {
    event.respondWith(fetch(event.request).then(response => {
      if (response.ok) { const copy = response.clone(); event.waitUntil(caches.open(VERSION).then(cache => cache.put(event.request, copy))); }
      return response;
    }).catch(() => caches.match(event.request)));
  }
});

self.addEventListener('push', event => {
  let data;
  try { data = event.data.json(); } catch { data = {}; }
  const expired = Number(data.expires_at) * 1000 <= Date.now();
  event.waitUntil(self.registration.showNotification(expired ? '좌석 예약 상태를 확인해 주세요' : (data.title || '좌석 복귀 안내'), {
    body:expired ? '좌석배정표에서 현재 예약 상태를 확인해 주세요.' : (data.body || '예약 좌석으로 돌아와 주세요.'),
    icon:'/static/icons/seat-192.png', badge:'/static/icons/seat-192.png',
    tag:data.tag || 'seat-departure', data:{url:'/#ticket'}, requireInteraction:true
  }));
});
self.addEventListener('notificationclick', event => {
  event.notification.close();
  event.waitUntil((async () => {
    const url = new URL('/#ticket', self.location.origin).href;
    const windows = await self.clients.matchAll({type:'window', includeUncontrolled:true});
    for (const client of windows) {
      if (new URL(client.url).origin === self.location.origin) {
        await client.navigate(url);
        return client.focus();
      }
    }
    return self.clients.openWindow(url);
  })());
});
