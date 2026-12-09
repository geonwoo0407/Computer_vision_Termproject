# SeatSense · RGB-D 기반 열람실 좌석 관리 시스템

> 컴퓨터 비전 최종 프로젝트 · 6조 **조별우승**

[GitHub 저장소](https://github.com/geonwoo0407/Computer_vision_Termproject) · [Render 배포 앱](https://hello-flask-seat.onrender.com/)

SeatSense는 열람실의 **미예약 착석**, **장시간 이석**, **소지품을 이용한 좌석 점유**를 줄이기 위한 시스템입니다. RealSense D435i 두 대가 같은 좌석을 다른 시점에서 관측하고, Jetson이 사람·소지품·좌석 상태를 판단합니다. Flask 서버는 이 관측값을 예약 정보와 결합해 학생·관리자 앱과 좌석 LED에 실시간으로 반영합니다.

## 프로젝트 한눈에 보기

| 구분 | 구현 내용 |
| --- | --- |
| 입력 | RealSense D435i 2대의 RGB-D, 좌석 예약·반납 요청 |
| 비전 처리 | YOLO11n 객체 검출, Depth 3D 좌표, 좌석 ROI, 상판 변화 감지, 사람 추적·소지품 Owner ID |
| 서버 | Flask + SQLite, 288석 예약·감지 상태, SSE 실시간 갱신, Web Push |
| 사용자 화면 | 학생: 회원가입·예약·이동·반납 / 관리자: 미예약·이석·반납 대기 확인 |
| 하드웨어 출력 | 미예약 착석 시 Jetson → BLE → ESP32 → NeoPixel LED 점등 |
| 배포 | GitHub `main` → Render Blueprint → Gunicorn/HTTPS/PWA |

```mermaid
flowchart LR
    C[RealSense D435i × 2] -->|USB 3 · RGB-D| V[Jetson Orin Nano<br/>YOLO · Depth · Tracking · ROI]
    V -->|HTTPS POST /api/action| S[Flask API + SQLite]
    S <-->|SSE /api/live<br/>예약·이동·반납| W[학생·관리자 PWA]
    S -->|Web Push| W
    S -->|GET /api/live| L[Jetson LED Bridge]
    L -->|BLE| E[ESP32 + NeoPixel Ring]
```

실험에서는 예약/미예약 착석, 짐을 두고 이석, 짐 없이 퇴실, 인접 좌석 소지품 경고를 카메라·앱·LED 화면으로 대조했습니다. 독립 검증점 312개에서 카메라 2 Depth 선형 보정 후 평균 3D 오차는 **110.63 mm → 30.92 mm**, 재투영 RMSE는 **46.61 px → 7.92 px**로 감소했습니다. 이 결과는 해당 실험 배치에 대한 값이며 카메라를 재설치하면 다시 보정해야 합니다.

## 저장소 구성

| 경로 | 역할 |
| --- | --- |
| [`app.py`](app.py) | Flask 앱 생성, SQLite 스키마, 로그인, 좌석 API, SSE, 학생·관리자·시연 라우트 |
| [`seat_policy.py`](seat_policy.py) | 짐 유무에 따른 복귀 알림·반납 대기 시간 정책 |
| [`seat_push.py`](seat_push.py) | VAPID 키, 기기 구독, Web Push 작업 관리 |
| [`templates/`](templates) · [`static/`](static) · [`manifest.webmanifest`](manifest.webmanifest) | 학생·관리자 UI, 좌석 배치도, Service Worker, PWA 설정 |
| [`vision/main.py`](vision/main.py) · [`camera.py`](vision/camera.py) · [`detector.py`](vision/detector.py) · [`depth.py`](vision/depth.py) | RGB-D 입력, YOLO 추론, bbox Depth 및 3D 좌표 |
| [`vision/person_tracking.py`](vision/person_tracking.py) · [`person_reid.py`](vision/person_reid.py) · [`shared_ownership.py`](vision/shared_ownership.py) | Optical Flow·외형 특징 기반 추적, 두 시점 ID 통합, 소지품 소유 관계 |
| [`vision/stereo_board.py`](vision/stereo_board.py) · [`stereo_geometry.py`](vision/stereo_geometry.py) · [`roi_projection.py`](vision/roi_projection.py) | 체커보드 스테레오 보정, 공통 좌표계 변환, ROI 투영 |
| [`vision/multiview.py`](vision/multiview.py) · [`seat_fusion.py`](vision/seat_fusion.py) · [`seat_app.py`](vision/seat_app.py) | 두 카메라 좌석 관측 통합, 안정화, Flask API 전송 |
| [`vision/config.json`](vision/config.json) · [`config.jetson.json`](vision/config.jetson.json) | PC CPU용 설정과 Jetson TensorRT용 설정 |
| [`vision/calibration_results/`](vision/calibration_results) | 스테레오 변환, Depth 회귀, 독립 검증 결과 |
| [`seat_led/`](seat_led) | Jetson SSE→BLE 브리지, ESP32 펌웨어, 좌석→LED 매핑 |
| [`render.yaml`](render.yaml) | Render 빌드·Gunicorn 실행·환경변수·health check 정의 |
| `test_*.py` · [`vision/tests/`](vision/tests) · [`seat_led/tests/`](seat_led/tests) | 앱 동시성·정책, 비전 회귀, Flask→LED 연동 검증 |

상세 문서: [현장 캘리브레이션](vision/CALIBRATION.md) · [비전 모듈](vision/README.md) · [Jetson·ESP32 LED 연동](seat_led/README.md) · [테스트 결과](TEST_RESULTS.md)

## 환경 구성

전체 시스템은 하나의 프로세스가 아니라 웹 서버, 비전, LED 제어 환경으로 나뉘어 실행됩니다.

| 환경 | 필요 조건 | 설치 파일 | 용도 |
| --- | --- | --- | --- |
| 웹앱 로컬 | Python 3.10 이상, Windows/Ubuntu | `requirements.txt` | UI·API·SQLite·PWA 개발 |
| 비전 PC | Python 3.10 이상, 선택적 RealSense | `requirements.txt` + `vision/requirements.txt` | CPU 추론, 녹화 영상, 캘리브레이션 |
| Jetson 현장 시스템 | JetPack 6, Ubuntu 22.04, Python 3.10, CUDA 12.6 | `vision/requirements.jetson.txt` | RealSense 2대, TensorRT FP16 추론 |
| LED 제어 | Jetson BlueZ + ESP32 DevKitC V4 | `seat_led/requirements.txt` + Arduino 펌웨어 | SSE 상태를 BLE LED 명령으로 변환 |
| 웹앱 배포 | Render Web Service | `render.yaml` | 공개 HTTPS 접속과 Web Push |

### 1. 저장소 복제

```bash
git clone https://github.com/geonwoo0407/Computer_vision_Termproject.git
cd Computer_vision_Termproject
```

### 2. 웹앱만 로컬 실행 (선택·개발용)

현재 최종 시연·제출 앱은 [Render 배포 주소](https://hello-flask-seat.onrender.com/)를 사용합니다. 아래 로컬 실행은 코드 수정·단위 테스트·오프라인 개발을 위한 선택 절차입니다.

Ubuntu/Linux:

```bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
python -m pip install -r requirements.txt
export SEAT_ADMIN_PASSWORD='change-this-password'
python app.py
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:SEAT_ADMIN_PASSWORD = 'change-this-password'
.\.venv\Scripts\python.exe app.py
```

로컬 개발을 할 때만 `http://127.0.0.1:5000`으로 접속합니다. 학생은 학번·이름·비밀번호로 가입하고, 관리자는 아이디 `admin`과 위에서 지정한 `SEAT_ADMIN_PASSWORD`로 로그인합니다. 첫 실행 시 `instance/seats.db`와 세션 서명 키가 자동 생성되며 `.gitignore`에서 제외됩니다.

| 주소 | 용도 |
| --- | --- |
| `/` | 학생 좌석 조회·예약·이동·반납 |
| `/admin` | 관리자 좌석 상태·반납 대기 관리 |
| `/admin/students` | 학생 계정 검색 |
| `/demo` | 수동 시연 모드 / 카메라 API 모드 전환 |
| `/health` | 배포 health check |
| `/api/seats`, `/api/live`, `/api/action` | 스냅샷, SSE, 상태 변경 API |

현재 학생·관리자 휴대폰 접속, PWA 설치, Web Push, Jetson 카메라 연동은 모두 `https://hello-flask-seat.onrender.com`을 기준으로 합니다.

### 3. PC 비전 환경

로컬 웹앱 가상환경에 비전 의존성을 추가합니다. Linux CPU 환경은 CPU용 PyTorch를 먼저 설치하면 불필요한 CUDA 패키지를 피할 수 있습니다.

```bash
source .venv-linux/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r vision/requirements.txt

# 카메라 없이 두 시점→앱 연동 시연
python vision/demo_local.py

# RealSense를 사용할 때만
python -m pip install 'pyrealsense2>=2.54'
python vision/main.py --list-cameras
```

Windows 64-bit Python 3.12는 `vision` 폴더의 `setup_windows.cmd`가 별도 `vision/.venv`를 구성합니다. YOLO11n 가중치는 첫 실행 시 자동 다운로드되므로 최초 1회는 인터넷 연결이 필요합니다.

```powershell
cd vision
.\setup_windows.cmd
.\run_windows.cmd --list-cameras
.\run_windows.cmd
```

카메라를 고정한 뒤 **스테레오 보정 → 독립 오차 검증 → 좌석 ROI·빈 상판 등록 → 실시간 관측** 순서로 진행합니다. 생성된 `stereo.json`과 `seats.npz`는 해당 카메라 시리얼·구도에 종속됩니다. 자세한 명령과 GUI 조작법은 [현장 캘리브레이션 절차](vision/CALIBRATION.md)를 따릅니다.

### 4. Jetson Orin Nano 운영 환경

Jetson은 PC용 `.venv-linux`와 분리한 `.venv-jetson`을 사용합니다. JetPack 6 / CUDA 12.6 / Python 3.10 환경에서 해당 Jetson의 TensorRT 10.3으로 엔진을 생성합니다.

```bash
python3 -m venv --without-pip --system-site-packages .venv-jetson
.venv-linux/bin/python -m pip --python .venv-jetson/bin/python install -r vision/requirements.jetson.txt

# 현재 Jetson에 맞는 FP16 TensorRT 엔진 생성
./vision/run_jetson.sh export

# 연결 카메라와 백엔드 확인
./vision/run_jetson.sh main --list-cameras
./vision/run_jetson.sh main
```

TensorRT 엔진은 GPU·JetPack·TensorRT 버전에 종속되므로 실제 Jetson에서 생성해야 합니다. `run_jetson.sh`는 CUDA/cuDSS 경로와 `config.jetson.json`을 함께 적용하며, TensorRT 로드에 실패하면 CPU로 조용히 전환하지 않고 종료합니다. 세부 설정과 벤치마크는 [비전 모듈 문서](vision/README.md)에 있습니다.

### 5. ESP32·LED 환경

ESP32에는 `seat_led/firmware/SeatSenseRing/SeatSenseRing.ino`를 업로드합니다. 기준 개발 환경은 ESP32 by Espressif Systems 3.3.7, Adafruit NeoPixel 1.15.6이며 GPIO18의 3.3 V 데이터 신호는 로직 레벨 변환 후 LED DIN에 입력합니다.

```bash
sudo apt update
sudo apt install python3-venv bluez rfkill
.venv-linux/bin/python -m pip install -r seat_led/requirements.txt

.venv-linux/bin/python -m seat_led.jetson_led scan
cp seat_led/config.example.json seat_led/config.local.json
# config.local.json의 ESP32 MAC, 좌석 번호, 링 번호를 현장 구성으로 수정
.venv-linux/bin/python -m seat_led.jetson_led test-ring \
  --config seat_led/config.local.json --device esp32-a --ring 1
```

배선, BLE 트러블슈팅, 링 매핑 규칙은 [Jetson·ESP32 LED 연동 안내](seat_led/README.md)를 확인합니다.

## Render 배포

현재 웹앱: **<https://hello-flask-seat.onrender.com/>**

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/geonwoo0407/Computer_vision_Termproject)

`render.yaml`은 GitHub `main` 브랜치의 웹앱을 다음과 같이 배포합니다.

1. Render Dashboard에서 **New → Blueprint**를 선택하고 이 저장소를 연결합니다.
2. `pip install -r requirements.txt`로 Flask, pywebpush, Gunicorn을 설치합니다.
3. Gunicorn `gthread`, worker 1개, thread 16개로 실행합니다. worker를 1개로 유지해 SQLite 쓰기와 프로세스 내 SSE 알림을 하나의 상태로 유지합니다.
4. Render가 `/health`로 DB 접속 가능 여부를 확인한 뒤 HTTPS URL을 공개합니다.

| 환경변수 | 필수 여부 | 설명 |
| --- | --- | --- |
| `SEAT_ADMIN_PASSWORD` | 필수 | Render 비밀 환경변수로 직접 입력. GitHub에 커밋하지 않음 |
| `FLASK_SECRET_KEY` | 필수 | Blueprint가 임의 값을 생성. 배포 간 세션 유지에 사용 |
| `SEAT_PUBLIC_URL` | Web Push 시 필수 | VAPID subject이며 현재 Render URL로 설정 |
| `SESSION_COOKIE_SECURE` | 배포 시 필수 | HTTPS에서만 세션 쿠키를 전송 |
| `SEAT_DATABASE` | 선택 | 미지정 시 `instance/seats.db`; 영구 디스크 사용 시 예: `/var/data/seats.db` |
| `PORT` | Render가 설정 | Gunicorn/Flask 바인드 포트 |

Render에 배포되는 것은 **Flask 웹/UI/API**입니다. RealSense 캡처·TensorRT 추론·BLE 제어는 현장 Jetson에서 실행되고 HTTPS API로 배포 앱과 연동합니다. free plan의 서비스가 휴면 상태였다면 첫 접속이 느릴 수 있습니다. 또한 로컬 SQLite는 재배포·재생성 시 유실될 수 있으므로 공개 배포는 시연용입니다. 운영 시에는 Render Persistent Disk를 붙이고 `SEAT_DATABASE=/var/data/seats.db`를 설정하거나, PostgreSQL 지원을 추가하는 코드·스키마 마이그레이션이 필요합니다. 예약, 계정, VAPID 키, Push 구독 정보는 모두 같은 DB에 저장됩니다.

## 앱 연동 방식

| 보내는 쪽 | 받는 쪽 | 인터페이스 | 내용 |
| --- | --- | --- | --- |
| 비전 프로세스 | Flask | `POST /api/action` | `seat_id`, `occupied`, `belongings`, 이탈 경과 시간, 선택적 Owner ID |
| 학생·관리자 브라우저 | Flask | `POST /api/action` | 예약·이동·반납·관리자 확인 |
| Flask | 브라우저 | `GET /api/live` (SSE) | 288석 스냅샷과 revision을 즉시 전파 |
| Flask | 휴대폰 | Web Push | 짐 있음 17초 / 짐 없음 5초 복귀 알림 |
| LED 브리지 | Flask | `GET /api/live` | 점유·예약 최종 상태를 읽기 전용으로 구독 |
| Jetson LED 브리지 | ESP32 | BLE GATT | 좌석에 매핑된 링 ON/OFF 명령 |

비전 프로세스는 원격 서버에 **영상을 업로드하지 않고**, 좌석별 안정화된 상태와 추적 ID만 전송합니다. 현재 시연 환경에서는 Render HTTPS URL을 사용하며, Jetson의 `SEAT_ADMIN_PASSWORD`는 Render에 설정한 관리자 비밀번호와 같아야 합니다.

전체 연동 실행 순서:

```bash
# Jetson 터미널 1 · 두 카메라 추적·Owner ID·좌석 상태 전송
# output/reading_room/seats.npz는 현장에서 생성한 실제 등록 파일 경로로 교체
export SEAT_ADMIN_PASSWORD='same-password-as-render'
./vision/run_jetson.sh main --track-owners \
  --registered-seat-map output/reading_room/seats.npz \
  --app-url https://hello-flask-seat.onrender.com

# Jetson 터미널 2 · config.local.json의 app_url도 Render URL로 설정
# 먼저 물리 LED 없이 확인한 뒤 --dry-run을 제거
.venv-linux/bin/python -m seat_led.jetson_led watch \
  --config seat_led/config.local.json --dry-run
```

관리자로 `https://hello-flask-seat.onrender.com/demo`에 접속해 **카메라 API 모드**를 선택합니다. `seat_led/config.local.json`의 `app_url`도 `https://hello-flask-seat.onrender.com`으로 설정합니다. 로컬 Flask 실행은 위의 선택·개발용 절차에서만 사용합니다.

서버를 재시작해도 동일 사용자의 예약을 유지하려면 SQLite DB와 세션 서명 키를 함께 보존해야 합니다. 기존 DB는 시작 시 누락된 테이블·열을 추가하는 방식으로 마이그레이션하며 기존 예약과 감지값을 초기화하지 않습니다.

## 현재 구현 범위

- 학생·관리자·시연 화면은 같은 SQLite DB를 사용하며, SSE로 새로고침 없이 상태를 공유합니다.
- 학생은 로그인 후 본인 예약만 예약·이동·반납할 수 있고, 관리자 작업과 카메라 입력은 별도 인증을 요구합니다.
- 학생 화면은 이용 가능/이용 중으로 단순화하고, 관리자 화면은 착석·미예약·자리비움·소지품·반납 대기를 구분합니다.
- 카메라 Owner ID는 실제 신원이나 학생 계정을 추정하지 않고, 두 시점의 같은 사람과 소지품을 연결하는 임시 추적 식별자로만 사용합니다.
- 열람실 카메라 각도·가림·낮은 FPS에 따라 검출과 Track ID가 끊길 수 있으며, 카메라 재설치 시 캘리브레이션과 ROI를 다시 등록해야 합니다.
- 홈 엠블렘 출처는 [서울과학기술대학교 UI 안내](https://www.seoultech.ac.kr/intro/symbol/logo/emblem/)입니다.

## 상태 판정

최종 발표 시연에서 사용한 시간 정책입니다. 모든 이탈 시간은 **사람이 좌석 구역을 벗어난 첫 관측** 기준이며, 설정값은 `seat_policy.py`에 있습니다.

| 상황 | 예약 | 학생 화면 | 관리자 화면 | 알림·처리 | LED |
| --- | --- | --- | --- | --- | --- |
| 착석 | 있음 | 이용 중 | 이용 중 | 없음 | OFF |
| 착석 | 없음 | 이용 중 | 미예약 이용 중 | 없음 | ON |
| 이용 후 이탈, 짐 있음, 20초 전 | 있음 | 이용 중 | 자리비움 | 17초에 예약자 복귀 알림 | OFF |
| 이용 후 이탈, 짐 있음, 20초 전 | 없음 | 이용 중 | 미예약 자리비움 | 개인 알림 없음 | OFF |
| 이용 후 이탈, 짐 있음, 20초 경과 | 무관 | 이용 중 | 자리비움 · 반납 대기 | 정리·빈 좌석 확인 후 관리자 반납 | OFF |
| 이용 후 이탈, 짐 없음, 10초 전 | 있음 | 이용 중 | 자리비움 | 5초에 예약자 복귀 알림 | OFF |
| 이용 후 이탈, 짐 없음, 10초 경과 | 있음 | 이용 중 | 퇴실 · 반납 대기 | 정리·빈 좌석 확인 후 관리자 반납 | OFF |
| 사람·짐 없음 | 없음, 대기 상태 아님 | 이용 가능 | 예약 가능 | 즉시 퇴실 처리 | OFF |
| 반납 대기 중 소지품 정리 | 무관 | 이용 중 | 반납 대기 | 관리자가 짐을 치운 뒤 앱에서 반납 → 즉시 이용 가능 | OFF(청소 인원 착석 감지 시 미예약이면 ON) |

- 시간 만료는 `return_pending`만 설정하며 **예약을 자동 해제하지 않습니다**. 관리자가 현장을 정리한 뒤 상세 화면의 반납(`force_return`)을 누르면 예약·대기·기존 감지 정보를 해제하고 즉시 이용 가능으로 표시합니다. 관리자 확인은 카메라의 다음 갱신을 기다리지 않으며, 이후 새 감지 입력은 정상 반영합니다. 본인의 예약 반납 기능도 유지합니다. 반납 대기 좌석은 확인 버튼으로도 다른 학생이 예약하거나 이동할 수 없습니다.
- 반납 대기는 관리자가 짐을 치우는 시간입니다. 빈 상태가 10초 이상 감지되어도 자동으로 열리지 않으며 **정리 후 관리자가 반납을 눌러야 즉시 이용 가능**으로 바뀝니다. 대기 중 학생이 예약을 직접 반납하거나 기존 `cleanup_pending` 상태인 경우에도 정리 차단은 유지하며 관리자 반납으로 해제합니다. 관리자는 잘못된 반납 요청/정리 요청을 취소(`cancel_cleanup`)할 수도 있습니다.
- 예약 후 아직 한 번도 착석하지 않았다면 이탈 타이머를 시작하지 않습니다. `reservation_used`는 이번 예약의 이용 이력이며 이전 사람의 기록을 새 예약에 적용하지 않습니다.
- 만료 전 사람이 돌아오면 이탈 타이머와 복귀 알림이 취소됩니다. 이미 반납 대기가 된 뒤에는 관리자에게 상태를 확인하고 요청을 취소하게 합니다. 짐 유무가 바뀌어도 최초 이탈 시각은 유지하며 짐 있음 17/20초, 짐 없음 5/10초 규칙을 다시 적용합니다.
- 처음부터 사람 없이 놓인 짐은 이용 이력 있는 자리비움으로 단정하지 않습니다. 미예약 소지품 안내 및 owner 연결 예외는 유지하며, 학생의 이용 가능 표시는 짐이 사라졌다는 뜻은 아닙니다.
- 카메라는 안정화 시간만큼 늦어지지 않도록 `absence_seconds`(현재 연속 이탈 경과 초)를 전송합니다. 부재 중 5초 간격으로 재확인하고 5/10/17/20초 경계에서도 전송합니다. 실제 반영에는 프레임·통신 지연이 있습니다. 입력 간격이 10초를 넘으면 오래된 상태로 반납 대기를 확정하지 않고 복구 후 다시 확인합니다.
- 시연 모드는 지정된 상태가 유지되는 것으로 취급하며 SSE 또는 다음 API 조회에서 만료를 반영합니다. 카메라 모드는 학생 앱이 닫혀 있어도 최신 관측 입력으로 반납 대기에 전환합니다.
- 예약·정리 변경과 이벤트 이력은 같은 트랜잭션에서 저장합니다. `departure_since`는 이번 이탈 기준 시각이며 `empty_since`/`bag_away_since`는 현재 짐 유무에 따라 이를 참조합니다. `cleanup_empty_since`는 기존 DB 호환을 위해 남겨 두며 자동 정리 완료 타이머로 사용하지 않습니다.

## 휴대폰 복귀 푸시 적용

1. Render에 변경된 코드를 배포합니다. `requirements.txt`의 `pywebpush` 설치와 `render.yaml`의 `SEAT_PUBLIC_URL=https://hello-flask-seat.onrender.com` 설정이 포함되어 있습니다. 카메라 프로그램도 함께 재시작해야 이탈 시각이 전달됩니다.
2. 휴대폰에서 같은 HTTPS 주소로 학생 로그인 후 홈 화면의 **휴대폰 복귀 알림 켜기**를 누르고 알림을 허용합니다. iPhone/iPad에서는 웹 앱을 홈 화면에 설치한 뒤 앱에서 허용해야 합니다. [WebKit 안내](https://webkit.org/blog/13878/web-push-for-web-apps-on-ios-and-ipados/)
3. 이후 앱을 닫아도 서버의 별도 푸시 작업이 예약자 기기로 복귀 알림을 전송합니다. 운영체제·네트워크·알림 차단 설정 때문에 정확히 17초/5초에 수신되는 것은 보장하지 않습니다. 전송 만료 시각은 관리자 반납 대기 전환 예정 시각이며, 늦게 수신되면 복귀 대신 현재 배정표 확인을 안내합니다.
4. VAPID 개인 키(`push_config`), 기기 구독(`push_subscriptions`), 발송 작업(`push_jobs`)은 같은 SQLite DB에 저장합니다. DB는 영구 저장소에 보존해야 합니다. 임시 파일시스템이 재배포 때 초기화되면 예약 계정·기기 구독·키도 사라집니다. 개인 키와 구독 URL을 공개하거나 저장소에 커밋하지 마세요.
5. 로그아웃/계정 변경 시 해당 세션에 연결된 기기의 이전 계정 구독을 해제합니다. 만료·반납·복귀·구독 해제가 확인된 작업은 발송하지 않습니다. 외부 푸시 통신은 카메라 요청 및 DB 트랜잭션 밖의 별도 작업에서 처리합니다.

검증: `.venv-linux/bin/python -m unittest test_auto_return test_cleanup test_departure_push -v`로 시간 경계와 모의 푸시 전송을 검사할 수 있습니다. 모의 전송 테스트는 실제 휴대폰 수신 검증과 다릅니다. 실제 수신 검증은 배포 후 알림을 허용한 기기로 수행해야 합니다.

## 시연 순서
1. /demo에서 시연 모드 선택 → 전체 초기화.
2. 학생 화면에서 1번 예약 → 시연에서 1번 '착석 + 짐': 빨강.
3. '사람 없음 + 짐': 빨강 유지 + 관리자와 시연 화면에 타이머.
4. 2번은 예약 없이 착석: 주황 + 경고.
5. 2번 '사람 없음 + 짐': 주황 + 타이머.
6. 2번 '사람·짐 없음': 파랑 + 경고 해제.
7. 관리자로 미예약 이용 좌석에 예약 권한 부여/해제: 색상 전환 확인.

## 카메라 프로그램용 API
GET /api/seats, GET /api/live는 좌석별 예약자 이름을 제외한 상태를 반환합니다. 로그인한 학생 자신의 이름은 viewer_name에 담깁니다. 관리자 인증 후 ?view=admin을 사용하면 예약자 이름(owner_name)을 조회합니다. server_time은 Unix 초입니다.
POST /api/action : JSON 객체. 모든 변경은 SQLite 트랜잭션으로 직렬화합니다.

카메라 입력을 쓰려면 `/demo`에서 **카메라 API 모드**로 전환합니다. 이 버튼은 서버가 카메라 입력을 받도록 모드만 바꾸며, 실제 카메라 연결·인식은 `vision/`의 프로세스를 별도로 실행해야 합니다. 관리자 API는 `admin` 계정의 HTTP Basic 인증을 요구합니다.
```python
import base64, json, os, urllib.request

payload = {'action':'detect', 'source':'camera', 'seat_id':1,
           'occupied':True, 'belongings':False}
token = base64.b64encode(
    f"admin:{os.environ['SEAT_ADMIN_PASSWORD']}".encode()
).decode()
req = urllib.request.Request('https://hello-flask-seat.onrender.com/api/action',
    data=json.dumps(payload).encode(), headers={
        'Content-Type':'application/json',
        'Authorization':'Basic ' + token,
    })
with urllib.request.urlopen(req) as response:
    print(response.read().decode())
```
seat_id는 1~288 정수. occupied와 belongings는 반드시 JSON true/false. 선택 필드 absence_seconds는 카메라가 확인한 현재 연속 이탈 경과 초(유한한 0~86400 숫자)입니다. 생략 시 서버 수신 시각부터 셉니다.
카메라 프로그램에서 순간적인 오검출을 안정화한 결과를 보내야 합니다. 서버는 받은 결과를 즉시 적용합니다. 입력 중단 시 마지막 상태를 유지하고 관리자에 마지막 입력 시각을 표시합니다.
`belongings`는 해당 좌석에서 감지된 짐의 유무입니다. `multiview.py`의 기본 좌석 관측은 `occupied`/`belongings`를 전송하고, `main.py --track-owners`의 추적 경로는 확정된 Owner ID가 있을 때 아래 선택 필드를 함께 전송합니다.
owner 추적 결과를 보내는 입력에서는 detect에 선택 필드 occupant_owner_id(착석한 사람의 카메라 owner), belongings_owner_id(짐 소유자의 카메라 owner)를 함께 보냅니다. 두 값은 같은 추적 ID 체계를 사용해야 하며 예약 계정 owner_id와는 별개입니다. 필드 생략은 기존 값 유지, null은 연결 해제입니다. occupied=false면 occupant_owner_id, belongings=false면 belongings_owner_id도 초기화됩니다. 추적 ID가 바뀌거나 연결이 해제되면 감지 여부가 같더라도 새 입력을 보내야 합니다.
서버는 짐만 있는 좌석의 belongings_owner_id가 다른 occupied 좌석의 occupant_owner_id와 같을 때 belongings_owner_elsewhere=true와 해당 좌석 번호 목록 belongings_owner_seat_ids를 반환합니다. 학생이 예약하려고 누르면 "8번 좌석 이용자의 소지품이 놓여 있습니다."처럼 번호를 안내하고 "그럼에도 예약하겠습니다" 버튼으로 확인받습니다. 원본 owner ID는 학생 API에 공개하지 않습니다. 사람의 실제 신원이나 예약 계정을 추정하지 않습니다.
belongings_pending_until은 짐만 있는 상태의 첫 수신 시점 + 3초(Unix 초)입니다. 반복 입력/새로고침으로 연장되지 않으며 짐이 사라지거나 사람이 앉으면 초기화됩니다. 학생 및 관리자 화면은 추가 SSE 입력이 없어도 기한에 맞춰 표시를 갱신합니다. 카메라 자체의 감지 안정화 시간은 이 3초와 별도입니다.
학생 화면은 이용 이력이 없는 짐만 있는 미예약 좌석과 다른 착석자의 소지품으로 연결된 미예약 좌석을 이용 가능 수에 포함합니다. 사용자가 떠나 짐이 남은 자리비움은 이용 중입니다. 반납 대기 및 정리 중에는 이용 가능 수에서 제외하고 새 예약과 자리 이동을 막습니다. 그 외 미예약 사용 중 좌석이나 소지품 좌석은 안내를 확인하고 `confirm_occupied=true`로 예약할 수 있습니다. 예약된 좌석은 다른 학생이 가져갈 수 없습니다. 학생 화면 문구는 실제 occupied/belongings 및 LED 판정을 변경하지 않습니다.
다른 동작: reserve/return/move(학생), grant/revoke/assign_owner/force_return/cancel_cleanup(관리자), mode(mode:demo 또는 camera), reset(시연 모드만).
200=성공, 400=잘못된 입력, 404=없는 좌석, 409=예약 충돌/모드 충돌.
입력 모드는 중복 입력 방지용이며 보안 인증 수단이 아닙니다. 네트워크 지연으로 순서가 뒤바뀌지 않도록 카메라 클라이언트는 요청을 순차 전송하세요.

## 테스트

각 모듈의 의존성을 설치한 환경에서 실행합니다.

```bash
# Flask 앱·좌석 정책·DB 동시성
python -m unittest -v

# 카메라 없이 비전 단위·회귀 테스트 (프로젝트 루트에서)
(cd vision && python -m unittest discover -s tests -v)

# 임시 Flask 서버→LED 브리지 연동
python -m unittest discover -s seat_led/tests -v

# 브라우저 예약·Push 로직 (Node.js가 있을 때)
node --test tests/*.cjs
```

실물 RealSense FPS·가림, ESP32 BLE 스캔·링 점등, 휴대폰 Push 수신은 로컬 자동 테스트가 아니라 해당 하드웨어와 배포 환경에서 별도로 확인합니다.


## 예약 데이터 저장

첫 실행 시 기존 seats 테이블에 누락된 좌석(1~288번 범위)과 소유자 열을 추가하고 visitors, reservation_events 테이블을 생성합니다. 기존 예약, 감지 상태, used 및 away_since를 덮어쓰거나 초기화하지 않습니다. 변경 이후 예약·반납·관리자 작업은 reservation_events에 별도 보관됩니다. 업데이트 전 과거 이벤트는 원본에 기록되지 않았으므로 복원하지 않습니다.
instance/seats.db.secret은 쿠키 서명을 위한 새 파일이며 자동 생성됩니다. 서버 재시작 이후 같은 이용자로 유지하려면 DB와 함께 보존하세요. 쿠키를 삭제하면 학생 계정으로 다시 로그인하세요.

### 본인 예약과 기존 예약
- 학생 화면 상단에 로그인한 학생 이름이 표시됩니다.
- 새 학생 예약은 현재 이용자 소유로 저장됩니다. 다른 이용자는 학생 화면/API에서 반납할 수 없습니다.
- 기존 익명 예약과 소유자 미지정 예약은 유지됩니다. 관리자의 '예약자 지정'에서 가입한 학생의 학번로 연결하세요. 예약이나 타이머를 해제할 필요가 없습니다.
- 시연 화면에서 학번 없이 예약을 부여하면 예약자 이름은 미확인으로 표시됩니다.

### 반납하기
- 반납하기: 본인이 예약한 좌석에 표시됩니다. 확인 창에서 확인해야 예약 권한이 해제됩니다.
- 반납은 감지값이나 소지품 귀속, 기존 부재 타이머를 임의로 삭제하지 않습니다.
- 학생 화면: 사람 있음 또는 이용 이력 있는 자리비움은 이용 중. 관리자 화면: 미예약 이용 중 또는 미예약 자리비움.
- 사람 없음 + 짐 있음 + 이용 이력 없음 → 학생 이용 가능, 예약 전 소지품 확인 안내.
- 사람·짐 없음 → 이용 가능. 단, 짐 관련 반납·정리 대기 좌석은 관리자가 정리 후 반납을 누를 때까지 이용 중입니다.
- 감지는 마지막 API 입력을 기준으로 판단합니다. 실제 카메라 연결은 별도 카메라 프로그램의 `--app-url` 설정이 필요합니다.

### 소지품 귀속 정보
기존 belongings는 **해당 좌석에 귀속되었거나 귀속을 아직 확인해야 하는 짐의 존재**를 뜻합니다. 반납한다고 짐 정보를 없애지 않습니다. detect 입력에 선택적으로 belongings_owner_id(추적 프로그램의 소유자 문자열 ID 또는 null)를 보낼 수 있습니다. 이 ID는 학생 계정 ID와 자동 연결하지 않으며, 짐을 옮기거나 주인을 추론하는 알고리즘도 아닙니다. 사람·짐이 모두 없다는 입력에서만 소지품 소유 정보도 해제합니다. 소유자가 불명확해도 실제 짐 정보는 유지합니다. 학생 표시 및 예약 확인 절차는 위 상태 판정을 따릅니다. 옆자리에 놓인 짐을 소유자의 원래 좌석에 귀속시키는 판단은 외부 카메라 프로그램이 담당합니다.

### 반납 시연
1. 학생 화면에서 1번 예약 → 반납하기 표시 확인.
2. 다른 브라우저/시크릿 창에서 같은 주소 접속 → 1번 반납 버튼이 없는지 확인.
3. 같은 브라우저의 /demo에서 1번 착석 + 짐 → 학생 화면에서 반납 확인 취소 → 예약 유지.
4. 다시 반납 확인 → 학생 이용 중, /admin에서 미예약 이용 중 확인.
5. 시연에서 사람 없음 + 짐 → 미예약 자리비움, 20초에 반납 대기. 관리자가 짐 정리 → 앱에서 반납 → 즉시 이용 가능.
6. 다시 예약/착석 후 사람·짐 없음 → 5초 알림, 10초 퇴실 · 반납 대기 → 관리자 반납으로 즉시 이용 가능.

### 자리 이동과 동시 접속
내 좌석 → 자리 이동 → 빈 책상 선택 → 해당 좌석으로 이동을 누릅니다. 학생 계정당 신규 예약은 1석입니다. 이동은 한 트랜잭션에서 원래 예약 해제와 목적지 예약을 처리합니다. 다른 사람이 먼저 목적지를 차지하면 기존 예약은 유지됩니다. 원래 좌석의 사람·짐·타이머는 그 자리에 남습니다.
API 예: {"action":"move","seat_id":1,"target_id":12}. 예약 주인이 다르면 403, 목적지 선점이면 409입니다.
두 사람을 시연하려면 일반 창과 시크릿 창 또는 서로 다른 기기를 사용합니다. 서로 다른 학생 계정으로 로그인하고 한쪽에서 예약·이동한 다음 상대 화면에서 새로고침 없이 확인합니다. 폰 두 대 모두 노트북 서버에 접근할 수 있어야 합니다.


## PWA 설치 안내
프로젝트에 manifest, 앱 아이콘, 설치 스크립트와 service worker를 추가했습니다. 앱을 여는 화면은 설치돼도 좌석 조회/예약은 Flask 서버가 켜져 있고 네트워크에 연결돼야 작동합니다. 학생 시작 화면과 정적 파일을 오프라인 보관하며 좌석 데이터/기능은 오프라인에서 동작하지 않습니다.

휴대폰에 설치하려면 모바일 브라우저에서 앱의 HTTPS 주소로 접속해야 합니다. 같은 Wi-Fi의 `http://노트북IP:5000`은 개발 테스트에는 쓸 수 있지만, 휴대폰 Service Worker·PWA 설치·Web Push 조건을 만족하지 않을 수 있습니다. 현재는 위 Render HTTPS 배포로 접속할 수 있으며, 예약·계정·Push 구독을 장기 보존하려면 영구 디스크를 추가해야 합니다.

- Android/Chrome: HTTPS 접속 후 화면의 '앱 설치' 버튼 또는 브라우저 메뉴의 '앱 설치'를 선택합니다.
- iPhone/Safari: 공유 메뉴 → '홈 화면에 추가'를 선택합니다. 홈 화면에 추가 옵션이 표시되지 않으면 HTTPS로 접속했는지 확인합니다.
- 로컬 확인: PC 브라우저의 http://127.0.0.1:5000 은 localhost 예외로 service worker 등록을 확인할 수 있습니다. 휴대폰의 localhost는 휴대폰 자신을 가리키므로 노트북 서버 주소로 사용하지 않습니다.
