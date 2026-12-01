"""Persist device subscriptions and deliver short-lived departure warnings off the request thread."""

import base64
from contextlib import closing
import json
import math
import threading
import time
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from flask import g, jsonify, request, session
from py_vapid import Vapid
from pywebpush import webpush
from seat_policy import BAG_WARNING_SECONDS, BAG_PENDING_SECONDS, EMPTY_WARNING_SECONDS, EMPTY_PENDING_SECONDS, departure_rule


def encode(value):
    return base64.urlsafe_b64encode(value).decode().rstrip('=')


def validate_subscription(data):
    if not isinstance(data, dict):
        raise ValueError('잘못된 푸시 구독입니다.')
    endpoint = data.get('endpoint')
    if not isinstance(endpoint, str) or len(endpoint) > 2048:
        raise ValueError('잘못된 푸시 주소입니다.')
    url = urlsplit(endpoint)
    host = url.hostname or ''
    supported = (host in ('fcm.googleapis.com', 'web.push.apple.com', 'updates.push.services.mozilla.com')
                 or host.endswith('.push.services.mozilla.com') or host.endswith('.notify.windows.com'))
    if not supported or url.scheme != 'https' or url.port not in (None, 443) or url.username or url.password or url.fragment:
        raise ValueError('지원하지 않는 푸시 서비스입니다.')
    keys = data.get('keys')
    if not isinstance(keys, dict):
        raise ValueError('푸시 암호화 키가 필요합니다.')
    decoded = {}
    for name, size in (('auth', 16), ('p256dh', 65)):
        value = keys.get(name)
        if not isinstance(value, str) or len(value) > 128:
            raise ValueError('잘못된 푸시 암호화 키입니다.')
        raw = base64.b64decode(value + '=' * (-len(value) % 4), altchars=b'-_', validate=True)
        if len(raw) != size:
            raise ValueError('잘못된 푸시 암호화 키입니다.')
        decoded[name] = raw
    ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), decoded['p256dh'])
    return dict(endpoint=endpoint, keys={k: encode(v) for k, v in decoded.items()})


class SeatPush:
    def __init__(self, app, connect):
        self.app, self.connect = app, connect
        self.lock = threading.Lock()
        self.thread = None
        self.stop = threading.Event()
        with closing(connect()) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS push_config (id INTEGER PRIMARY KEY, private_pem TEXT NOT NULL)')
            db.execute('''CREATE TABLE IF NOT EXISTS push_subscriptions (
                endpoint TEXT PRIMARY KEY, owner_id TEXT NOT NULL, subscription TEXT NOT NULL)''')
            db.execute('''CREATE TABLE IF NOT EXISTS push_jobs (
                id INTEGER PRIMARY KEY, endpoint TEXT NOT NULL, owner_id TEXT NOT NULL,
                reservation_id INTEGER NOT NULL, seat_id INTEGER NOT NULL, departure_since REAL NOT NULL,
                notify_at REAL NOT NULL, deadline REAL NOT NULL, state TEXT DEFAULT 'pending',
                retry_at REAL DEFAULT 0, lease_until REAL DEFAULT 0,
                UNIQUE(endpoint,reservation_id,departure_since))''')
            if 'policy_kind' not in {row[1] for row in db.execute('PRAGMA table_info(push_jobs)')}:
                db.execute("ALTER TABLE push_jobs ADD COLUMN policy_kind TEXT DEFAULT 'empty'")
            # Apply the current timing policy to persisted departures after an upgrade.
            self.queue(db)

    def vapid(self):
        with closing(self.connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT private_pem FROM push_config WHERE id=1').fetchone()
            if row:
                return Vapid.from_pem(row[0].encode())
            key = Vapid()
            key.generate_keys()
            db.execute('INSERT INTO push_config VALUES (1,?)', (key.private_pem().decode(),))
            return key

    def queue(self, db):
        db.execute('''INSERT INTO push_jobs
            (endpoint,owner_id,reservation_id,seat_id,departure_since,notify_at,deadline,policy_kind)
            SELECT p.endpoint,s.owner_id,r.id,s.id,s.departure_since,
                s.departure_since + CASE WHEN s.belongings=1 THEN ? ELSE ? END,
                s.departure_since + CASE WHEN s.belongings=1 THEN ? ELSE ? END,
                CASE WHEN s.belongings=1 THEN 'belongings' ELSE 'empty' END
            FROM seats s JOIN reservations r ON r.seat_id=s.id AND r.status='active'
            JOIN push_subscriptions p ON p.owner_id=s.owner_id
            WHERE s.reserved=1 AND s.reservation_used=1 AND s.occupied=0
            AND s.return_pending=0 AND s.cleanup_pending=0 AND s.departure_since IS NOT NULL
            ON CONFLICT(endpoint,reservation_id,departure_since) DO UPDATE SET
                notify_at=excluded.notify_at,deadline=excluded.deadline,policy_kind=excluded.policy_kind,
                state=CASE WHEN push_jobs.policy_kind<>excluded.policy_kind THEN 'pending' ELSE push_jobs.state END,
                retry_at=CASE WHEN push_jobs.policy_kind<>excluded.policy_kind THEN 0 ELSE push_jobs.retry_at END,
                lease_until=CASE WHEN push_jobs.policy_kind<>excluded.policy_kind THEN 0 ELSE push_jobs.lease_until END''',
            (BAG_WARNING_SECONDS, EMPTY_WARNING_SECONDS, BAG_PENDING_SECONDS, EMPTY_PENDING_SECONDS))

    def detach_device(self):
        endpoint = session.get('push_endpoint')
        if endpoint and g.student:
            with closing(self.connect()) as db, db:
                db.execute('DELETE FROM push_subscriptions WHERE endpoint=? AND owner_id=?', (endpoint, g.viewer))

    def start_if_needed(self):
        if not self.app.config['PUSH_BACKGROUND'] or not self.app.config['PUSH_SUBJECT']:
            return
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            with closing(self.connect()) as db:
                pending = db.execute("SELECT 1 FROM push_jobs WHERE state IN ('pending','sending') LIMIT 1").fetchone()
            if pending:
                self.thread = threading.Thread(target=self.run, name='seat-push', daemon=True)
                self.thread.start()

    def run(self):
        while not self.stop.is_set():
            try:
                if self.deliver_due():
                    continue
            except Exception:
                # Subscription URLs and encryption keys must not be written to logs.
                self.app.logger.error('Seat push worker could not process its queue.')
            self.stop.wait(0.5)

    def deliver_due(self, now=None, sender=webpush):
        real_clock = now is None
        now = time.time() if now is None else now
        with closing(self.connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute("UPDATE push_jobs SET state='expired' WHERE state IN ('pending','sending') AND deadline<=?", (now,))
            jobs = db.execute('''SELECT * FROM push_jobs WHERE notify_at<=? AND retry_at<=?
                AND (state='pending' OR (state='sending' AND lease_until<?)) ORDER BY id LIMIT 1''',
                (now, now, now)).fetchall()
            deliver = []
            mode = db.execute('SELECT mode FROM settings').fetchone()[0]
            for job in jobs:
                active = db.execute('''SELECT s.* FROM seats s JOIN reservations r ON r.seat_id=s.id
                    WHERE r.id=? AND r.status='active' AND s.reserved=1 AND s.owner_id=?
                    AND s.departure_since=? AND s.occupied=0 AND s.cleanup_pending=0 AND s.return_pending=0''',
                    (job['reservation_id'], job['owner_id'], job['departure_since'])).fetchone()
                sub = db.execute('SELECT subscription FROM push_subscriptions WHERE endpoint=? AND owner_id=?',
                                 (job['endpoint'], job['owner_id'])).fetchone()
                if not active or not sub or departure_rule(active['belongings'])[0] != job['policy_kind']:
                    db.execute("UPDATE push_jobs SET state='cancelled' WHERE id=?", (job['id'],))
                elif mode == 'camera' and not 0 <= now-active['updated'] <= 10:
                    db.execute('UPDATE push_jobs SET retry_at=? WHERE id=?', (now+1, job['id']))
                else:
                    db.execute("UPDATE push_jobs SET state='sending',lease_until=? WHERE id=?", (now+5, job['id']))
                    deliver.append((dict(job), json.loads(sub[0])))
        for job, sub in deliver:
            sent_at = time.time() if real_clock else now
            if sent_at >= job['deadline']:
                continue
            limit_seconds = int(job['deadline'] - job['departure_since'])
            payload = dict(title='좌석으로 돌아와 주세요',
                body=f"{job['seat_id']}번 예약 좌석으로 돌아오거나 앱에서 반납해 주세요. 이탈 후 {limit_seconds}초가 지나면 관리자 반납 대기로 전환됩니다.",
                url='/#ticket', tag=f"seat-departure-{job['reservation_id']}", expires_at=job['deadline'])
            state, retry_at, remove = 'sent', 0, False
            try:
                sender(subscription_info=sub, data=json.dumps(payload, ensure_ascii=False),
                       vapid_private_key=self.vapid(), vapid_claims={'sub': self.app.config['PUSH_SUBJECT']},
                       ttl=max(1, math.ceil(job['deadline']-sent_at)), timeout=3, headers={'Urgency': 'high'})
            except Exception as error:
                code = getattr(getattr(error, 'response', None), 'status_code', None)
                remove = code in (404, 410)
                state, retry_at = ('invalid', 0) if remove else ('pending', now+1)
            with closing(self.connect()) as db, db:
                if remove:
                    db.execute('DELETE FROM push_subscriptions WHERE endpoint=? AND owner_id=?', (job['endpoint'],job['owner_id']))
                db.execute('UPDATE push_jobs SET state=?,retry_at=? WHERE id=? AND policy_kind=? AND notify_at=?',
                           (state,retry_at,job['id'],job['policy_kind'],job['notify_at']))
        return bool(jobs)


def install_push(app, connect):
    push = SeatPush(app, connect)
    app.extensions['seat_push'] = push

    @app.get('/api/push/config')
    def push_config():
        if g.student is None:
            return jsonify(error='학생 로그인 후 이용하세요.'), 401
        key = push.vapid().public_key.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        return jsonify(public_key=encode(key), enabled=bool(app.config['PUSH_SUBJECT']))

    @app.post('/api/push/subscribe')
    def subscribe():
        if g.student is None:
            return jsonify(error='학생 로그인 후 이용하세요.'), 401
        try:
            sub = validate_subscription(request.get_json(silent=True))
        except (ValueError, TypeError):
            return jsonify(error='올바른 브라우저 푸시 구독이 필요합니다.'), 400
        with closing(connect()) as db, db:
            db.execute('''INSERT INTO push_subscriptions VALUES (?,?,?) ON CONFLICT(endpoint)
                DO UPDATE SET owner_id=excluded.owner_id,subscription=excluded.subscription''',
                (sub['endpoint'], g.viewer, json.dumps(sub)))
            push.queue(db)
        session['push_endpoint'] = sub['endpoint']
        return jsonify(ok=True)

    @app.post('/api/push/unsubscribe')
    def unsubscribe():
        if g.student is None:
            return jsonify(error='학생 로그인 후 이용하세요.'), 401
        push.detach_device()
        session.pop('push_endpoint', None)
        return jsonify(ok=True)

    @app.after_request
    def dispatch_push(response):
        push.start_if_needed()
        return response

    return push
