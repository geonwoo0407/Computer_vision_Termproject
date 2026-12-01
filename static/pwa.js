let installPrompt = null;
const installButton = document.getElementById('install-app');
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
  window.addEventListener('load', () => navigator.serviceWorker.register('/sw.js').catch(() => {}));
}
window.addEventListener('beforeinstallprompt', event => {
  event.preventDefault(); installPrompt = event;
  if (installButton) installButton.hidden = false;
});
window.addEventListener('appinstalled', () => {
  installPrompt = null; if (installButton) installButton.hidden = true;
});
if (installButton) installButton.addEventListener('click', async () => {
  if (!installPrompt) {
    alert('브라우저 메뉴에서 “홈 화면에 추가”를 선택하세요. 설치 메뉴가 없다면 HTTPS 주소로 접속해야 합니다.');
    return;
  }
  installPrompt.prompt();
  await installPrompt.userChoice;
  installPrompt = null;
});

// Push permission is requested only from the student's explicit button click.
const pushButton = document.getElementById('enable-push');
const pushMessage = document.getElementById('push-message');
let pushViewer, syncingPushViewer;
function pushSupport() {
  return window.isSecureContext && 'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window;
}
async function savePushSubscription(subscription, viewer) {
  const response = await fetch('/api/push/subscribe', {
    method:'POST', headers:{'Content-Type':'application/json', 'X-Seat-Viewer':viewer},
    body:JSON.stringify(subscription.toJSON())
  });
  if (!response.ok) throw Error('알림 계정 연결에 실패했습니다. 다시 로그인한 뒤 시도해 주세요.');
  pushViewer = viewer;
  pushButton.textContent = '휴대폰 복귀 알림 켜짐';
  pushMessage.textContent = '예약 좌석을 벗어나면 짐 있음은 17초 뒤, 짐 없음은 5초 뒤 이 휴대폰으로 복귀 알림을 보냅니다.';
}
window.syncSeatPush = async viewer => {
  if (!pushButton || !pushSupport() || pushViewer === viewer || syncingPushViewer === viewer) return;
  syncingPushViewer = viewer;
  try {
    const registration = await navigator.serviceWorker.getRegistration('/');
    const subscription = registration && await registration.pushManager.getSubscription();
    if (subscription) await savePushSubscription(subscription, viewer);
  } catch {
    pushMessage.textContent = '휴대폰 알림 연결을 확인하지 못했습니다. 알림 켜기를 다시 눌러 주세요.';
  } finally { syncingPushViewer = null; }
};
if (pushButton) pushButton.addEventListener('click', async () => {
  if (!pushSupport()) {
    pushMessage.textContent = 'HTTPS 주소로 접속해 주세요. iPhone은 홈 화면에 앱을 추가한 뒤 앱에서 알림을 켜 주세요.';
    return;
  }
  pushButton.disabled = true;
  try {
    const permission = await Notification.requestPermission();
    if (permission !== 'granted') throw Error('휴대폰 또는 브라우저 설정에서 이 앱의 알림을 허용해 주세요.');
    const response = await fetch('/api/push/config');
    const config = await response.json();
    if (!response.ok || !config.enabled) throw Error(config.error || '서버의 푸시 설정을 확인해 주세요.');
    const registration = await navigator.serviceWorker.ready;
    const key = config.public_key.replace(/-/g, '+').replace(/_/g, '/');
    const applicationServerKey = Uint8Array.from(atob(key + '='.repeat((4-key.length%4)%4)), c => c.charCodeAt(0));
    const subscription = await registration.pushManager.getSubscription() || await registration.pushManager.subscribe({
      userVisibleOnly:true, applicationServerKey
    });
    if (!state || !state.viewer_name) throw Error('학생 계정으로 로그인해 주세요.');
    await savePushSubscription(subscription, state.viewer_id);
  } catch (error) {
    pushMessage.textContent = error.message || '알림을 켜지 못했습니다. 잠시 후 다시 시도해 주세요.';
  } finally { pushButton.disabled = false; }
});
