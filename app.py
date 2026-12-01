import hashlib
import math
from seat_push import install_push
from seat_policy import BAG_PENDING_SECONDS, EMPTY_PENDING_SECONDS, departure_rule
import os, sqlite3, time, secrets, json
from threading import Condition
from contextlib import closing
from datetime import timedelta
from flask import Flask, g, render_template, request, jsonify, session, redirect, Response, send_from_directory
from werkzeug.security import check_password_hash, generate_password_hash

SEAT_COUNT = 288
BELONGINGS_GRACE_SECONDS = 3.0
CAMERA_EMPTY_MAX_GAP_SECONDS = 10.0

def create_app(database=None):
    app = Flask(__name__)
    app.jinja_env.globals['seat_count'] = SEAT_COUNT
    app.config['DATABASE'] = (database or os.environ.get('SEAT_DATABASE')
                              or os.path.join(app.instance_path, 'seats.db'))
    os.makedirs(os.path.dirname(os.path.abspath(app.config['DATABASE'])), exist_ok=True)
    app.secret_key = os.environ.get('FLASK_SECRET_KEY')
    if not app.secret_key:
        key_path = app.config['DATABASE'] + '.secret'
        try:
            with open(key_path, 'x') as f: f.write(secrets.token_hex(32))
        except FileExistsError:
            pass
        with open(key_path) as f: app.secret_key = f.read()
    app.config.update(PERMANENT_SESSION_LIFETIME=timedelta(days=365), SESSION_REFRESH_EACH_REQUEST=False,
                      SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax',
                      SESSION_COOKIE_SECURE=os.environ.get('SESSION_COOKIE_SECURE', '').lower()
                      in ('1', 'true', 'yes', 'on'))
    def connect():
        c = sqlite3.connect(app.config['DATABASE'], timeout=10)
        c.row_factory = sqlite3.Row
        return c
    with closing(connect()) as c, c:
        c.execute('CREATE TABLE IF NOT EXISTS seats (id INTEGER PRIMARY KEY, reserved INTEGER DEFAULT 0, occupied INTEGER DEFAULT 0, belongings INTEGER DEFAULT 0, used INTEGER DEFAULT 0, away_since REAL, updated REAL)')
        c.executemany('INSERT OR IGNORE INTO seats(id) VALUES (?)', ((i,) for i in range(1, SEAT_COUNT + 1)))
        c.execute('CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, mode TEXT)')
        c.execute("INSERT OR IGNORE INTO settings VALUES (1,'demo')")
        # Additive migration: preserve every existing row, reservation and timestamp.
        columns = {r[1] for r in c.execute('PRAGMA table_info(seats)')}
        for name in ('owner_id', 'belongings_owner_id', 'occupant_owner_id'):
            if name not in columns: c.execute(f'ALTER TABLE seats ADD COLUMN {name} TEXT')
        if 'belongings_only_since' not in columns:
            c.execute('ALTER TABLE seats ADD COLUMN belongings_only_since REAL')
            c.execute('UPDATE seats SET belongings_only_since=COALESCE(updated,?) WHERE belongings=1 AND occupied=0', (time.time(),))
        if 'reservation_used' not in columns:
            c.execute('ALTER TABLE seats ADD COLUMN reservation_used INTEGER DEFAULT 0')
            c.execute('UPDATE seats SET reservation_used=1 WHERE reserved=1 AND occupied=1')
        if 'empty_since' not in columns:
            c.execute('ALTER TABLE seats ADD COLUMN empty_since REAL')
        for name, kind in (('cleanup_pending', 'INTEGER DEFAULT 0'),
                           ('bag_away_since', 'REAL'), ('cleanup_empty_since', 'REAL'), ('departure_since', 'REAL'),
                           ('return_pending', 'INTEGER DEFAULT 0'), ('return_reason', 'TEXT')):
            if name not in columns: c.execute(f'ALTER TABLE seats ADD COLUMN {name} {kind}')
        c.execute('CREATE TABLE IF NOT EXISTS visitors (id TEXT PRIMARY KEY)')
        c.execute("""CREATE TABLE IF NOT EXISTS students (
            id TEXT PRIMARY KEY, login_id TEXT UNIQUE COLLATE NOCASE NOT NULL,
            name TEXT NOT NULL, password_hash TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS favorites (
            student_id TEXT NOT NULL, seat_id INTEGER NOT NULL, PRIMARY KEY(student_id,seat_id))""")
        c.execute('CREATE TABLE IF NOT EXISTS reservation_events (id INTEGER PRIMARY KEY, seat_id INTEGER, action TEXT, actor TEXT, owner_id TEXT, created REAL)')
        c.execute('CREATE TABLE IF NOT EXISTS changes (id INTEGER PRIMARY KEY, revision INTEGER NOT NULL)')
        c.execute('INSERT OR IGNORE INTO changes VALUES (1, 0)')
        c.execute("""CREATE TABLE IF NOT EXISTS reservations (
            id INTEGER PRIMARY KEY, seat_id INTEGER, owner_id TEXT, status TEXT,
            created REAL, modified REAL)""")
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS active_seat ON reservations(seat_id) WHERE status='active'")
        c.execute("""INSERT INTO reservations(seat_id,owner_id,status,created,modified)
                     SELECT id,owner_id,'active',NULL,NULL FROM seats s WHERE reserved=1
                     AND NOT EXISTS (SELECT 1 FROM reservations WHERE seat_id=s.id AND status='active')""")
        c.execute("""CREATE TABLE IF NOT EXISTS receipts (viewer TEXT, token TEXT, payload TEXT,
                     code INTEGER, error TEXT, PRIMARY KEY(viewer,token))""")
    app.config['STAFF_PASSWORD'] = os.environ.get('SEAT_ADMIN_PASSWORD')
    app.config['PUSH_SUBJECT'] = os.environ.get('SEAT_PUBLIC_URL', 'https://hello-flask-seat.onrender.com')
    app.config['PUSH_BACKGROUND'] = True
    push = install_push(app, connect)

    def staff_tag():
        password = app.config['STAFF_PASSWORD']
        secret = hashlib.sha256(app.secret_key.encode()).digest()
        return hashlib.blake2b(password.encode(), key=secret, digest_size=24).hexdigest() if password else None

    def staff():
        return bool(staff_tag() and session.get('staff') == staff_tag())

    def staff_password_matches(password):
        configured = app.config['STAFF_PASSWORD']
        return bool(configured and isinstance(password, str) and
                    secrets.compare_digest(password.encode(), configured.encode()))

    def student_number(value):
        return isinstance(value, str) and 1 <= len(value) <= 64 and value.isascii() and value.isdigit()

    def staff_page(template):
        return render_template(template) if staff() else redirect('/login')
    changed = Condition()

    def available(seat):
        return not (seat['return_pending'] or seat['cleanup_pending'] or seat['reserved'] or seat['occupied'] or seat['belongings'] or seat['away_since'] is not None)

    def advance_seat_timers(c, now, seat_id=None, absence_elapsed=0):
        # Camera seats expire only on a fresh observation; demo input persists until changed.
        if seat_id is None and c.execute('SELECT mode FROM settings').fetchone()[0] != 'demo':
            return
        scope = ' AND id=?' if seat_id is not None else ''
        scope_params = (seat_id,) if seat_id is not None else ()
        waiting = c.execute(
            'SELECT id,owner_id,belongings FROM seats WHERE return_pending=0 AND cleanup_pending=0 '
            'AND used=1 AND occupied=0 AND ((belongings=1 AND bag_away_since IS NOT NULL '
            'AND (bag_away_since<=? OR ?>=?)) OR (belongings=0 AND reserved=1 AND reservation_used=1 '
            'AND empty_since IS NOT NULL AND (empty_since<=? OR ?>=?)))' + scope,
            (now - BAG_PENDING_SECONDS, absence_elapsed, BAG_PENDING_SECONDS,
             now - EMPTY_PENDING_SECONDS, absence_elapsed, EMPTY_PENDING_SECONDS) + scope_params).fetchall()
        for seat in waiting:
            reason = 'belongings' if seat['belongings'] else 'empty'
            c.execute('UPDATE seats SET return_pending=1,return_reason=? WHERE id=?', (reason,seat['id']))
            c.execute('INSERT INTO reservation_events(seat_id,action,actor,owner_id,created) VALUES (?,?,?,?,?)',
                      (seat['id'],'return_requested','system',seat['owner_id'],now))
        # Reopening requires the administrator to confirm that cleanup is complete.
        if waiting:
            c.execute('UPDATE changes SET revision=revision+1 WHERE id=1')

    @app.before_request
    def identify():
        if not request.path.startswith('/api/'): return
        g.student = None
        if 'student_id' in session:
            with closing(connect()) as c:
                g.student = c.execute('SELECT id,name FROM students WHERE id=?', (session['student_id'],)).fetchone()
            if g.student is None:
                session.pop('student_id')
        if g.student is None and 'viewer_id' not in session:
            session['viewer_id'] = secrets.token_hex(8)
            session.permanent = True
        g.viewer = g.student['id'] if g.student else session['viewer_id']
        expected = request.headers.get('X-Seat-Viewer')
        if expected is not None and expected != g.viewer:
            return jsonify(error='로그인 계정이 변경되었습니다. 좌석을 다시 확인하세요.', identity_changed=True), 409

    @app.get('/login')
    @app.get('/register')
    def account_page():
        return render_template('account.html', registering=request.path == '/register')

    @app.post('/api/login')
    def login():
        return student_account('login')

    @app.post('/api/student/<operation>')
    def student_account(operation):
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error='JSON 객체가 필요합니다.'), 400
        if operation == 'logout':
            push.detach_device()
            session.clear()
            return jsonify(ok=True)
        if operation not in ('register', 'login'):
            return jsonify(error='지원하지 않는 계정 요청입니다.'), 404
        number = data.get('student_number', data.get('login_id'))
        password = data.get('password')
        if not isinstance(number, str) or not isinstance(password, str):
            return jsonify(error='학번과 비밀번호를 입력하세요.'), 400
        number = number.strip()
        if not 1 <= len(number) <= 64 or not password:
            return jsonify(error='학번과 비밀번호를 확인하세요.'), 400
        if operation == 'login' and number == 'admin':
            if not staff_password_matches(password):
                return jsonify(error='로그인 정보를 확인하세요.'), 401
            push.detach_device()
            session.clear()
            session['staff'] = staff_tag()
            return jsonify(ok=True, role='admin')
        if not student_number(number):
            return jsonify(error='학번은 숫자로 입력하세요.'), 400
        if len(password) > 128:
            return jsonify(error='비밀번호를 확인하세요.'), 400
        with closing(connect()) as c, c:
            if operation == 'register':
                name = data.get('name')
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40:
                    return jsonify(error='이름을 1~40자로 입력하세요.'), 400
                if len(password) < 8:
                    return jsonify(error='비밀번호를 8자 이상 입력하세요.'), 400
                student_id = 'student-' + secrets.token_hex(16)
                inserted = c.execute("""INSERT INTO students(id, login_id, name, password_hash)
                    VALUES (?,?,?,?) ON CONFLICT(login_id) DO NOTHING""",
                    (student_id, number, name.strip(), generate_password_hash(password)))
                if not inserted.rowcount:
                    return jsonify(error='이미 등록된 학번입니다.'), 409
            else:
                row = c.execute('SELECT id,password_hash FROM students WHERE login_id=?', (number,)).fetchone()
                if not row or not check_password_hash(row['password_hash'], password):
                    return jsonify(error='로그인 정보를 확인하세요.'), 401
                student_id = row['id']
        push.detach_device()
        session.clear()
        session['student_id'] = student_id
        session.permanent = True
        return jsonify(ok=True, role='student')

    def view_context():
        return dict(viewer=g.viewer, viewer_name=g.student['name'] if g.student else None,
                    is_staff=staff(), privileged=request.args.get('view') == 'admin' and staff())

    def snapshot(c, viewer, viewer_name, privileged, is_staff):
        now = time.time()
        seats = []
        query = ('SELECT s.*, a.name AS owner_name FROM seats s LEFT JOIN students a ON s.owner_id=a.id ORDER BY s.id'
                 if privileged else 'SELECT * FROM seats ORDER BY id')
        rows = [dict(row) for row in c.execute(query)]
        # Camera ownership IDs are independent of reservation account IDs (owner_id).
        owner_seats = {}
        for s in rows:
            if s['occupied'] and s['occupant_owner_id']:
                owner_seats.setdefault(s['occupant_owner_id'], []).append(s['id'])
        for s in rows:
            for k in ('reserved','occupied','belongings','used','cleanup_pending','return_pending'): s[k] = bool(s[k])
            s['mine'] = viewer_name is not None and s['reserved'] and s['owner_id'] == viewer
            s['away'] = s['away_since'] is not None
            s['color'] = 'reserved' if s['reserved'] else 'unreserved' if s['return_pending'] or s['cleanup_pending'] or s['occupied'] or s['away'] or s['belongings'] else 'empty'
            s['warning'] = s['return_pending'] or s['cleanup_pending'] or s['color'] == 'unreserved'
            s['status'] = '자리 비움' if s['away'] else '이용 중' if s['occupied'] else '짐만 감지 · 확인 필요' if s['belongings'] else '입실 대기' if s['reserved'] else '빈 좌석'
            if s['return_pending']:
                s['admin_status'] = 'exit-return-pending' if s['return_reason'] == 'empty' else 'away-return-pending'
                s['status'] = '퇴실 · 반납 대기' if s['return_reason'] == 'empty' else '자리비움 · 반납 대기'
            elif s['cleanup_pending']:
                s['admin_status'], s['status'] = 'cleanup-pending', '소지품 정리 중'
            elif s['occupied']:
                s['admin_status'] = 'in-use' if s['reserved'] else 'unreserved-use'
            elif s['away']:
                s['admin_status'] = 'away' if s['reserved'] else 'unreserved-away'
            else:
                s['admin_status'] = 'in-use' if s['reserved'] else 'belongings' if s['belongings'] else 'available'
            s['belongings_owner_seat_ids'] = (
                list(owner_seats.get(s['belongings_owner_id'], ()))
                if not s['occupied'] and s['belongings'] else [])
            s['belongings_owner_elsewhere'] = bool(s['belongings_owner_seat_ids'])
            s['belongings_pending_until'] = (
                s['belongings_only_since'] + BELONGINGS_GRACE_SECONDS
                if not s['occupied'] and s['belongings'] and s['belongings_only_since'] is not None else None)
            if not privileged:
                s.pop('occupant_owner_id')
                s.pop('owner_id')
                s.pop('belongings_owner_id')
            seats.append(s)
        ticket = c.execute("""SELECT id,seat_id,created FROM reservations
                              WHERE owner_id=? AND status='active'""", (viewer,)).fetchone() if viewer_name else None
        favorites = [r[0] for r in c.execute('SELECT seat_id FROM favorites WHERE student_id=? ORDER BY seat_id',
                                              (viewer,))] if viewer_name else []
        warning = None
        if ticket:
            own = next(s for s in seats if s['id'] == ticket['seat_id'])
            if own['mine'] and not own['occupied'] and own['departure_since'] is not None and not own['cleanup_pending'] and not own['return_pending']:
                kind, warning_seconds, limit_seconds = departure_rule(own['belongings'])
                warning = dict(seat_id=own['id'], reservation_id=ticket['id'], policy_kind=kind, limit_seconds=limit_seconds,
                    warning_at=own['departure_since'] + warning_seconds,
                    return_at=own['departure_since'] + limit_seconds,
                    valid_until=own['updated'] + CAMERA_EMPTY_MAX_GAP_SECONDS
                        if c.execute('SELECT mode FROM settings').fetchone()[0] == 'camera' else None)
        return dict(departure_warning=warning, revision=c.execute('SELECT revision FROM changes').fetchone()[0], viewer_id=viewer,
                    my_reservation=dict(ticket) if ticket else None, favorites=favorites,
                    viewer_name=viewer_name, is_staff=is_staff, seats=seats, mode=c.execute('SELECT mode FROM settings').fetchone()[0], server_time=now)

    @app.after_request
    def private_api(response):
        if request.path.startswith(('/api/', '/admin', '/demo')):
            response.cache_control.no_store = True
        return response
    @app.get('/sw.js')
    def worker():
        return send_from_directory(app.static_folder, 'sw.js', max_age=0)

    @app.get('/api/live')
    def live():
        context = view_context()
        def events():
            last = -1
            while True:
                with changed:
                    with closing(connect()) as db, db:
                        db.execute('BEGIN IMMEDIATE')
                        advance_seat_timers(db, time.time())
                        revision = db.execute('SELECT revision FROM changes').fetchone()[0]
                        packet = snapshot(db, **context) if revision != last else None
                        deadline = db.execute('''SELECT MIN(deadline) FROM (
                            SELECT empty_since + ? AS deadline FROM seats WHERE reserved=1 AND cleanup_pending=0 AND return_pending=0
                            UNION ALL SELECT bag_away_since + ? FROM seats WHERE cleanup_pending=0 AND return_pending=0
                        ) WHERE (SELECT mode FROM settings)='demo' ''',
                            (EMPTY_PENDING_SECONDS, BAG_PENDING_SECONDS)).fetchone()[0]
                        wait_seconds = min(5, max(0.1, deadline - time.time())) if deadline is not None else 5
                    if packet is None:
                        changed.wait(timeout=wait_seconds)
                if packet is None:
                    yield 'event: heartbeat\ndata: {}\n\n'
                else:
                    last = revision
                    yield 'data: ' + json.dumps(packet) + '\n\n'
        return Response(events(), mimetype='text/event-stream', headers={
            'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})

    @app.get('/manifest.webmanifest')
    def manifest():
        from flask import send_from_directory
        response = send_from_directory(app.root_path, 'manifest.webmanifest', mimetype='application/manifest+json')
        response.headers['Cache-Control'] = 'no-cache'
        return response
    @app.get('/health')
    def health():
        with closing(connect()) as c:
            c.execute('SELECT 1').fetchone()
        return jsonify(status='ok')
    @app.get('/')
    def student(): return render_template('student.html')
    @app.get('/admin')
    def admin(): return staff_page('admin.html')
    @app.route('/admin/students', methods=['GET', 'POST'])
    def student_directory():
        if not staff():
            return redirect('/login')
        query = request.form.get('q', '').strip()
        sql = 'SELECT name, login_id FROM students'
        params = ()
        if query:
            sql += ' WHERE login_id=?' if student_number(query) else ' WHERE instr(name, ?) > 0'
            params = (query,)
        with closing(connect()) as c:
            students = [(name, number if student_number(number) else None)
                        for name, number in c.execute(sql + ' ORDER BY name, login_id', params)]
        return render_template('students.html', students=students, query=query)

    @app.get('/demo')
    def demo(): return staff_page('demo.html')
    @app.get('/api/seats')
    def seats():
        with closing(connect()) as c, c:
            c.execute('BEGIN IMMEDIATE')
            advance_seat_timers(c, time.time())
            return jsonify(snapshot(c, **view_context()))
    @app.post('/api/action')
    def action():
        data = request.get_json(silent=True)
        if not isinstance(data, dict): return jsonify(error='JSON 객체가 필요합니다.'),400
        act = data.get('action')
        if act in ('reserve','move','return','favorite','unfavorite') and g.student is None:
            return jsonify(error='학생 로그인 후 이용하세요.'), 401
        with closing(connect()) as c, c:
            c.execute('BEGIN IMMEDIATE')
            token = data.get('request_id')
            viewer = g.viewer
            payload = json.dumps(data, sort_keys=True)
            if act in ('grant','assign_owner','revoke','mode','reset','detect','cancel_cleanup','force_return') and not staff():
                auth = request.authorization
                if not (auth and not request.headers.get('Sec-Fetch-Mode') and auth.username == 'admin'
                        and staff_password_matches(auth.password)):
                    return jsonify(error='관리자 인증이 필요합니다.'),403
            if act != 'detect': advance_seat_timers(c, time.time())
            if token is not None:
                if not isinstance(token,str) or not 1 <= len(token) <= 100:
                    return jsonify(error='잘못된 요청 ID'),400
                old = c.execute('SELECT * FROM receipts WHERE viewer=? AND token=?',(viewer,token)).fetchone()
                if old:
                    if old['payload'] != payload:
                        return jsonify(error='요청 ID가 이미 사용되었습니다.'),409
                    if old['error']:
                        return jsonify(error=old['error']),old['code']
                    return jsonify(snapshot(c, **view_context()))
            failure = mutate(c, data, act)
            code, error = (failure[1], failure[0].get_json()['error']) if failure else (200,None)
            if token:
                c.execute('INSERT INTO receipts VALUES (?,?,?,?,?)',(viewer,token,payload,code,error))
            if failure:
                return failure
            result = snapshot(c, **view_context())
        with changed:
            changed.notify_all()
        return jsonify(result)

    @app.post('/api/result')
    def result():
        data = request.get_json(silent=True)
        token = data.get('request_id') if isinstance(data,dict) else None
        if not isinstance(token,str) or not 1 <= len(token) <= 100:
            return jsonify(error='잘못된 요청 ID'),400
        with closing(connect()) as c, c:
            c.execute('BEGIN IMMEDIATE')
            advance_seat_timers(c, time.time())
            # Close an unreceived request so a delayed packet cannot apply later.
            c.execute('INSERT OR IGNORE INTO receipts VALUES (?,?,NULL,409,?)',
                      (g.viewer,token,'서버에 접수되지 않은 요청입니다.'))
            row = c.execute('SELECT code,error FROM receipts WHERE viewer=? AND token=?',
                            (g.viewer,token)).fetchone()
            return jsonify(code=row['code'],error=row['error'],state=snapshot(c, **view_context()))

    def mutate(c, data, act):
        mode = c.execute('SELECT mode FROM settings').fetchone()[0]
        if act == 'mode':
            if data.get('mode') not in ('demo','camera'): return jsonify(error='잘못된 모드'),400
            if data['mode'] != mode:
                c.execute('UPDATE seats SET empty_since=NULL,bag_away_since=NULL,cleanup_empty_since=NULL,departure_since=NULL')
            c.execute('UPDATE settings SET mode=?', (data['mode'],))
        elif act == 'reset':
            if mode != 'demo': return jsonify(error='시연 모드에서만 초기화 가능합니다.'),409
            c.execute('UPDATE seats SET reserved=0,occupied=0,belongings=0,used=0,away_since=NULL,updated=NULL,owner_id=NULL,belongings_owner_id=NULL,occupant_owner_id=NULL,belongings_only_since=NULL,reservation_used=0,empty_since=NULL,cleanup_pending=0,bag_away_since=NULL,cleanup_empty_since=NULL,departure_since=NULL,return_pending=0,return_reason=NULL')
        else:
            if type(data.get('seat_id')) is not int: return jsonify(error='seat_id는 정수여야 합니다.'),400
            row = c.execute('SELECT * FROM seats WHERE id=?',(data['seat_id'],)).fetchone()
            if row is None: return jsonify(error='존재하지 않는 좌석'),404
            s = dict(row)
            if act in ('favorite', 'unfavorite'):
                if act == 'favorite':
                    c.execute('INSERT OR IGNORE INTO favorites VALUES (?,?)', (g.viewer, s['id']))
                else:
                    c.execute('DELETE FROM favorites WHERE student_id=? AND seat_id=?', (g.viewer, s['id']))
                c.execute('UPDATE changes SET revision=revision+1 WHERE id=1')
                return
            if act in ('return', 'move') and 'reservation_id' in data:
                current = c.execute("SELECT id FROM reservations WHERE seat_id=? AND owner_id=? AND status='active'",
                                    (s['id'], g.viewer)).fetchone()
                if not current or current['id'] != data['reservation_id']:
                    return jsonify(error='배정 정보가 변경되었습니다. 배정표를 다시 확인하세요.'),409
            previous_owner = s['owner_id']
            if act in ('reserve','grant','assign_owner'):
                if s['return_pending'] or s['cleanup_pending']: return jsonify(error='관리자 반납·정리 대기 중인 좌석입니다.'),409
                if act == 'reserve' and not available(s):
                    if s['reserved']:
                        return jsonify(error='현재 예약할 수 없는 좌석입니다.'),409
                    if data.get('confirm_occupied') is not True:
                        return jsonify(error='지금 이 좌석은 누군가 사용 중입니다. 사용 중인 좌석임을 확인한 뒤 예약해 주세요.'),409
                if act == 'assign_owner' and not s['reserved']:
                    return jsonify(error='예약된 좌석만 소유자를 지정할 수 있습니다.'),409
                owner = g.student['id'] if g.student else None
                if act != 'reserve' and ('student_number' in data or 'login_id' in data or 'owner_id' in data or act == 'assign_owner'):
                    if 'student_number' in data:
                        key, value = 'login_id', data['student_number']
                        if not isinstance(value, str) or not student_number(value.strip()):
                            return jsonify(error='학생 학번을 숫자로 입력하세요.'),400
                    elif 'login_id' in data:
                        key, value = 'login_id', data['login_id']
                    else:
                        key, value = 'id', data.get('owner_id')
                    account = (c.execute(f'SELECT id FROM students WHERE {key}=?', (value.strip(),)).fetchone()
                               if isinstance(value, str) else None)
                    if account is None:
                        return jsonify(error='가입한 학생의 학번을 확인하세요.'),400
                    owner = account['id']
                if act == 'grant' and s['reserved']:
                    return jsonify(error='이미 예약된 좌석입니다.'),409
                if c.execute('SELECT 1 FROM seats WHERE reserved=1 AND owner_id=? AND id<>?', (owner, s['id'])).fetchone():
                    return jsonify(error='이미 예약한 좌석이 있습니다. 자리 이동을 이용하세요.'),409
                s.update(reserved=1, owner_id=owner, reservation_used=int(bool(s['occupied'])), empty_since=None, bag_away_since=None, departure_since=None)
            elif act == 'move':
                if not s['reserved'] or previous_owner != g.viewer:
                    return jsonify(error='본인 예약 좌석에서만 이동할 수 있습니다.'),403
                target_id = data.get('target_id')
                if type(target_id) is not int or target_id == s['id']:
                    return jsonify(error='다른 좌석을 선택하세요.'),400
                target = c.execute('SELECT * FROM seats WHERE id=?', (target_id,)).fetchone()
                if target is None or not available(target):
                    return jsonify(error='이동할 자리를 사용할 수 없습니다. 기존 예약은 유지됩니다.'),409
                c.execute('UPDATE seats SET reserved=1, owner_id=?,reservation_used=0,empty_since=NULL,departure_since=NULL WHERE id=?', (previous_owner,target_id))
                c.execute('INSERT INTO reservation_events(seat_id,action,actor,owner_id,created) VALUES (?,?,?,?,?)',
                          (target_id,'move_in',previous_owner,previous_owner,time.time()))
                s.update(reserved=0, owner_id=None)
            elif act in ('return','revoke','force_return'):
                if act == 'force_return' and not (s['return_pending'] or s['cleanup_pending']):
                    return jsonify(error='반납·정리 대기 중인 좌석만 정리 완료 후 반납할 수 있습니다.'),409
                if act == 'return':
                    if not s['reserved']: return jsonify(error='이미 해제된 예약입니다.'),409
                    if s['owner_id'] != g.viewer:
                        return jsonify(error='본인이 배정받은 좌석만 반납할 수 있습니다.'),403
                if act == 'force_return':
                    # Staff confirms physical cleanup; do not wait for a camera refresh.
                    s.update(occupied=0, belongings=0, used=0, away_since=None,
                             belongings_owner_id=None, occupant_owner_id=None, belongings_only_since=None,
                             return_pending=0, return_reason=None, cleanup_pending=0,
                             cleanup_empty_since=None, bag_away_since=None, empty_since=None,
                             departure_since=None, updated=time.time())
                elif s['return_pending']:
                    needs_cleanup = s['return_reason'] == 'belongings' or s['belongings'] or s['occupied']
                    s.update(return_pending=0, return_reason=None, cleanup_pending=int(bool(needs_cleanup)),
                             cleanup_empty_since=None)
                s.update(reserved=0, owner_id=None)
            elif act == 'cancel_cleanup':
                s.update(return_pending=0, return_reason=None, cleanup_pending=0, cleanup_empty_since=None, bag_away_since=None, empty_since=None, departure_since=None)
                c.execute('INSERT INTO reservation_events(seat_id,action,actor,owner_id,created) VALUES (?,?,?,?,?)',
                          (s['id'],'cleanup_cancelled',g.viewer,s['owner_id'],time.time()))
            elif act == 'detect':
                source = data.get('source')
                if source != mode: return jsonify(error='현재 모드와 입력 출처가 다릅니다.'),409
                if any(type(data.get(k)) is not bool for k in ('occupied','belongings')):
                    return jsonify(error='occupied, belongings는 true/false여야 합니다.'),400
                absence_seconds = data.get('absence_seconds', 0)
                if type(absence_seconds) not in (int, float) or not math.isfinite(absence_seconds) or not 0 <= absence_seconds <= 86400:
                    return jsonify(error='absence_seconds는 0~86400 사이의 유한한 초여야 합니다.'),400
                for key in ('belongings_owner_id', 'occupant_owner_id'):
                    if key in data:
                        owner = data[key]
                        if owner is not None and (not isinstance(owner, str) or len(owner) > 128):
                            return jsonify(error='카메라 소유자 ID는 문자열 또는 null이어야 합니다.'),400
                        s[key] = owner or None
                if not data['belongings']: s['belongings_owner_id'] = None
                if not data['occupied']: s['occupant_owner_id'] = None
                now = time.time()
                if data['belongings'] and not data['occupied']:
                    if s['belongings_only_since'] is None: s['belongings_only_since'] = now
                else:
                    s['belongings_only_since'] = None
                continuous = mode == 'demo' or (s['updated'] is not None and
                    0 <= now - s['updated'] <= CAMERA_EMPTY_MAX_GAP_SECONDS)
                eligible = s['used'] and (not s['reserved'] or s['reservation_used'])
                if not data['occupied'] and eligible and not s['cleanup_pending'] and not s['return_pending']:
                    observed_start = now - absence_seconds
                    if s['departure_since'] is None:
                        s['departure_since'] = observed_start
                    elif not continuous or now < s['departure_since']:
                        s['departure_since'] = now
                    elif 'absence_seconds' in data and observed_start > s['departure_since'] + 0.5:
                        # A new camera absence streak means the person returned in between.
                        s['departure_since'] = observed_start
                else:
                    s['departure_since'] = None
                if (not s['cleanup_pending'] and s['used'] and not data['occupied'] and data['belongings']
                        and (not s['reserved'] or s['reservation_used'])):
                    s['bag_away_since'] = s['departure_since']
                else:
                    s['bag_away_since'] = None
                if s['reserved'] and data['occupied']:
                    s['reservation_used'] = 1
                if s['reserved'] and s['reservation_used'] and not data['occupied'] and not data['belongings']:
                    s['empty_since'] = s['departure_since']
                else:
                    s['empty_since'] = None
                s.update(occupied=data['occupied'], belongings=data['belongings'], updated=now)
                if s['occupied']: s.update(used=1, away_since=None)
                elif s['used'] and (s['reserved'] or s['belongings']):
                    if s['away_since'] is None: s['away_since'] = time.time()
                else: s.update(used=0, away_since=None)
            else: return jsonify(error='알 수 없는 동작'),400
            if not s['reserved']: s.update(reservation_used=0,empty_since=None)
            if act in ('return','revoke','force_return','move'): s['departure_since'] = None
            if not s['reserved'] and not s['occupied'] and not s['belongings']: s.update(used=0,away_since=None)
            c.execute('UPDATE seats SET reserved=?,occupied=?,belongings=?,used=?,away_since=?,updated=?,owner_id=?,belongings_owner_id=?,occupant_owner_id=?,belongings_only_since=?,reservation_used=?,empty_since=?,cleanup_pending=?,bag_away_since=?,cleanup_empty_since=?,departure_since=?,return_pending=?,return_reason=? WHERE id=?', tuple(s[k] for k in ('reserved','occupied','belongings','used','away_since','updated','owner_id','belongings_owner_id','occupant_owner_id','belongings_only_since','reservation_used','empty_since','cleanup_pending','bag_away_since','cleanup_empty_since','departure_since','return_pending','return_reason','id')))
            if act in ('reserve','grant','assign_owner','return','revoke','force_return','move'):
                c.execute('INSERT INTO reservation_events(seat_id,action,actor,owner_id,created) VALUES (?,?,?,?,?)',
                          (s['id'],act,g.viewer,s['owner_id'] or previous_owner,time.time()))
        now = time.time()
        if act in ('reserve','grant'):
            c.execute("INSERT INTO reservations(seat_id,owner_id,status,created,modified) VALUES (?,?,'active',?,?)",
                      (s['id'],s['owner_id'],now,now))
        elif act == 'reset':
            c.execute("UPDATE reservations SET status='reset',modified=? WHERE status='active'", (now,))
        elif act in ('move','assign_owner','return','revoke','force_return'):
            c.execute("""UPDATE reservations SET seat_id=?,owner_id=?,status=?,modified=?
                         WHERE seat_id=? AND status='active'""",
                      (target_id if act=='move' else s['id'], s['owner_id'] or previous_owner,
                       'active' if act in ('move','assign_owner') else act,now,s['id']))
        c.execute('UPDATE changes SET revision=revision+1 WHERE id=1')
        elapsed = 0
        if (act == 'detect' and s['departure_since'] is not None and
                abs(now - absence_seconds - s['departure_since']) <= 0.5):
            # The camera's elapsed clock avoids a five-second delay from network jitter at the deadline.
            elapsed = absence_seconds
        advance_seat_timers(c, now, s['id'] if act == 'detect' else None, elapsed)
        push.queue(c)
    return app

app = create_app()
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', '5000')),
            debug=False, threaded=True)
