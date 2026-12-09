# SeatSense · RGB-D 기반 열람실 좌석 관리 시스템

> 컴퓨터 비전 최종 프로젝트 · 6조 **조별우승**

| 바로가기 | 주소 |
| --- | --- |
| 최종 시연 앱 | [https://hello-flask-seat.onrender.com](https://hello-flask-seat.onrender.com/) |
| GitHub 저장소 | [Computer_vision_Termproject](https://github.com/geonwoo0407/Computer_vision_Termproject) |
| 관리자 시연 화면 | [Render `/demo`](https://hello-flask-seat.onrender.com/demo) |

> [!IMPORTANT]
> 실제 시연과 제출은 **Render HTTPS 앱**을 기준으로 합니다. `127.0.0.1:5000`은 선택적인 로컬 개발 환경에서만 사용합니다.

SeatSense는 열람실의 **미예약 착석**, **장시간 이석**, **소지품을 이용한 좌석 점유**를 줄이기 위한 시스템입니다. RealSense D435i 두 대의 관측 결과를 예약 정보와 결합해 학생·관리자 앱과 좌석 LED에 실시간으로 반영합니다.

## 1. 프로젝트 개요

| 현장 문제 | SeatSense의 처리 |
| --- | --- |
| 예약하지 않고 좌석 이용 | 카메라 점유 정보와 예약 정보를 비교해 관리자 화면과 LED로 알림 |
| 짐을 두고 장시간 이석 | 사람·소지품 유무와 이탈 시간을 확인해 복귀 알림 및 반납 대기 전환 |
| 옆 좌석에 놓인 소지품 | 두 시점의 추적 ID를 이용해 사람과 소지품의 연결 관계를 안내 |
| 앱과 실제 좌석 상태 불일치 | 카메라 관측을 Render 서버에 전송하고 SSE로 모든 화면을 갱신 |

### 시스템 구성

```mermaid
flowchart LR
    C[RealSense D435i × 2] -->|USB 3 · RGB-D| V[Jetson Orin Nano<br/>YOLO · Depth · Tracking]
    V -->|좌석 상태 전송| S[Render<br/>Flask + SQLite]
    S <-->|예약·상태 실시간 갱신| W[학생·관리자 PWA]
    S -->|Web Push| W
    S -->|좌석 상태 구독| L[Jetson LED Bridge]
    L -->|BLE| E[ESP32 + NeoPixel Ring]
```

| 영역 | 주요 기술 |
| --- | --- |
| 비전 | YOLO11n, RGB-D, 좌석 ROI, 상판 변화 감지, Optical Flow, Re-ID |
| 서버 | Flask, SQLite, SSE, Web Push |
| 앱 | 학생·관리자 웹 UI, PWA, 288석 배치도 |
| 하드웨어 | Jetson Orin Nano, RealSense D435i 2대, ESP32, NeoPixel Ring |
| 배포 | GitHub `main` → Render Blueprint → Gunicorn/HTTPS |

### 핵심 실험 결과

- 예약·미예약 착석, 짐을 둔 이석, 짐 없는 퇴실, 인접 좌석 소지품 경고를 카메라·앱·LED로 대조했습니다.
- 독립 검증점 312개에서 카메라 2의 Depth 선형 보정 후 평균 3D 오차가 **110.63 mm → 30.92 mm**로 감소했습니다.
- 같은 검증에서 재투영 RMSE가 **46.61 px → 7.92 px**로 감소했습니다.
- 결과는 해당 실험 배치 기준이며, 카메라 위치나 각도가 바뀌면 캘리브레이션과 좌석 ROI를 다시 등록해야 합니다.

## 2. 실행 방법

### 2.1 배포 앱 확인

별도의 설치 없이 [Render 앱](https://hello-flask-seat.onrender.com/)에 접속합니다.

| 경로 | 화면 |
| --- | --- |
| `/` | 학생 로그인, 좌석 조회·예약·이동·반납 |
| `/admin` | 좌석 상태, 미예약 이용, 자리비움, 반납 대기 관리 |
| `/admin/students` | 학생 계정 검색 |
| `/demo` | 수동 시연 모드와 카메라 API 모드 전환 |
| `/health` | 서버와 DB 상태 확인 |

관리자는 아이디 `admin`과 Render의 `SEAT_ADMIN_PASSWORD`로 로그인합니다. free plan이 휴면 상태였다면 첫 접속에 시간이 걸릴 수 있습니다.

### 2.2 전체 시스템 실행

아래 명령은 Jetson 환경, 카메라 좌석 등록 파일, LED 설정을 준비한 뒤 실행합니다.

```bash
# Jetson 터미널 1 · 카메라 추적 결과를 Render 앱에 전송
export SEAT_ADMIN_PASSWORD='same-password-as-render'
./vision/run_jetson.sh main --track-owners \
  --registered-seat-map output/reading_room/seats.npz \
  --app-url https://hello-flask-seat.onrender.com

# Jetson 터미널 2 · LED 상태 확인
.venv-linux/bin/python -m seat_led.jetson_led watch \
  --config seat_led/config.local.json --dry-run

# dry-run 결과가 정상이면 실제 BLE 제어
.venv-linux/bin/python -m seat_led.jetson_led watch \
  --config seat_led/config.local.json
```

실행 전 확인 사항:

1. `output/reading_room/seats.npz`를 현장에서 생성한 실제 좌석 등록 파일 경로로 바꿉니다.
2. `seat_led/config.local.json`의 `app_url`을 `https://hello-flask-seat.onrender.com`으로 설정합니다.
3. Jetson과 Render의 `SEAT_ADMIN_PASSWORD`를 동일하게 설정합니다.
4. 관리자 시연 화면에서 **카메라 API 모드**를 선택합니다.

## 3. 환경 구축

| 실행 환경 | 기준 환경 | 설치 파일 |
| --- | --- | --- |
| 웹앱 로컬 개발 | Python 3.10 이상, Windows/Ubuntu | `requirements.txt` |
| 비전 PC | Python 3.10 이상, 선택적 RealSense | `vision/requirements.txt` |
| Jetson 현장 시스템 | JetPack 6, Ubuntu 22.04, Python 3.10, CUDA 12.6 | `vision/requirements.jetson.txt` |
| LED 제어 | Jetson BlueZ, ESP32 DevKitC V4 | `seat_led/requirements.txt` + Arduino 펌웨어 |
| 웹앱 배포 | Render Web Service | `render.yaml` |

먼저 저장소를 복제합니다.

```bash
git clone https://github.com/geonwoo0407/Computer_vision_Termproject.git
cd Computer_vision_Termproject
```

<details>
<summary><strong>선택 사항 · 로컬 웹앱 실행</strong></summary>

최종 시연은 Render 앱을 사용합니다. 아래 절차는 코드 수정과 테스트를 위한 로컬 개발용입니다.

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

로컬 개발에서만 `http://127.0.0.1:5000`으로 접속합니다. DB와 세션 키는 첫 실행 시 `instance/`에 자동 생성됩니다.

</details>

<details>
<summary><strong>PC 비전 환경</strong></summary>

Linux CPU 환경:

```bash
source .venv-linux/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r vision/requirements.txt

# 카메라 없는 통합 시연
python vision/demo_local.py

# RealSense를 사용할 때
python -m pip install 'pyrealsense2>=2.54'
python vision/main.py --list-cameras
```

Windows 64-bit Python 3.12:

```powershell
cd vision
.\setup_windows.cmd
.\run_windows.cmd --list-cameras
.\run_windows.cmd
```

YOLO11n 가중치는 첫 실행 시 내려받으므로 최초 1회는 인터넷 연결이 필요합니다.

</details>

<details>
<summary><strong>Jetson Orin Nano 환경</strong></summary>

PC용 환경과 Jetson GPU 환경을 분리합니다. TensorRT 엔진은 실제로 실행할 Jetson에서 생성해야 합니다.

```bash
# Flask·LED 실행 환경
python3 -m venv .venv-linux
.venv-linux/bin/python -m pip install -r requirements.txt -r seat_led/requirements.txt

# Jetson 비전 환경
python3 -m venv --without-pip --system-site-packages .venv-jetson
.venv-linux/bin/python -m pip --python .venv-jetson/bin/python \
  install -r vision/requirements.jetson.txt

# FP16 TensorRT 엔진 생성 및 카메라 확인
./vision/run_jetson.sh export
./vision/run_jetson.sh main --list-cameras
./vision/run_jetson.sh main
```

`run_jetson.sh`는 CUDA/cuDSS 경로와 `config.jetson.json`을 적용합니다. TensorRT 로드에 실패하면 CPU로 자동 전환하지 않고 종료합니다.

</details>

<details>
<summary><strong>ESP32·LED 환경</strong></summary>

ESP32에는 `seat_led/firmware/SeatSenseRing/SeatSenseRing.ino`를 업로드합니다. 기준 라이브러리는 ESP32 by Espressif Systems 3.3.7과 Adafruit NeoPixel 1.15.6입니다.

```bash
sudo apt update
sudo apt install python3-venv bluez rfkill
.venv-linux/bin/python -m pip install -r seat_led/requirements.txt

# ESP32 탐색 및 좌석-링 설정
.venv-linux/bin/python -m seat_led.jetson_led scan
cp seat_led/config.example.json seat_led/config.local.json

# 단일 링 시험
.venv-linux/bin/python -m seat_led.jetson_led test-ring \
  --config seat_led/config.local.json --device esp32-a --ring 1
```

`config.local.json`의 ESP32 MAC 주소, 좌석 번호, 링 번호를 현장 구성에 맞게 수정합니다.

</details>

카메라 설치 순서는 **스테레오 보정 → 독립 오차 검증 → 좌석 ROI·빈 상판 등록 → 실시간 관측**입니다. 자세한 절차는 [현장 캘리브레이션 문서](vision/CALIBRATION.md)를 참고합니다.

## 4. 앱 연동 방식

사용자가 API 값을 직접 입력할 필요는 없습니다. Jetson과 Flask가 다음 과정을 자동으로 처리합니다.

1. RealSense 두 대가 같은 좌석을 서로 다른 방향에서 촬영합니다.
2. Jetson이 사람과 소지품을 검출하고 두 카메라 결과를 합칩니다.
3. 확정된 **좌석 번호·사람 유무·소지품 유무**만 Render 서버에 전송합니다.
4. Flask가 카메라 결과와 예약 정보를 비교해 좌석 상태를 결정합니다.
5. 결과를 학생·관리자 화면과 LED 브리지에 실시간으로 전달합니다.

| 연결 | 방식 | 역할 |
| --- | --- | --- |
| Jetson → Render | 인증된 HTTPS 요청 | 좌석 관측 결과 전달 |
| Render → 브라우저 | SSE | 288석 상태를 새로고침 없이 갱신 |
| Render → 휴대폰 | Web Push | 예약자 복귀 알림 |
| Render → Jetson → ESP32 | SSE + BLE | 미예약 착석 좌석의 LED 제어 |

카메라 영상 자체는 Render로 업로드하지 않습니다. Owner ID도 영상 안에서 같은 사람과 소지품을 연결하기 위한 임시 번호일 뿐 학생 계정이나 실제 신원과 연결하지 않습니다.

## 5. 좌석 상태 정책

| 상황 | 학생 화면 | 관리자 화면 | 알림·처리 | LED |
| --- | --- | --- | --- | --- |
| 예약 후 착석 | 이용 중 | 정상 이용 | 없음 | OFF |
| 미예약 착석 | 이용 중 | 미예약 이용 중 | 관리자 확인 | ON |
| 짐을 두고 이석 | 이용 중 | 자리비움 | 예약자는 17초에 복귀 알림 | OFF |
| 짐을 두고 20초 경과 | 이용 중 | 반납 대기 | 현장 정리 후 관리자 반납 | OFF |
| 예약 좌석에서 짐 없이 이석 | 이용 중 | 자리비움 | 예약자는 5초에 복귀 알림 | OFF |
| 짐 없이 10초 경과 | 이용 중 | 퇴실·반납 대기 | 관리자 확인 후 반납 | OFF |
| 사람·짐·예약 없음 | 이용 가능 | 예약 가능 | 즉시 이용 가능 | OFF |

> [!NOTE]
> 시간이 지나도 예약을 자동으로 삭제하지 않습니다. 현장 상태를 확인한 관리자가 반납을 눌러야 좌석이 다시 열립니다.

<details>
<summary><strong>상태 판정의 세부 원칙</strong></summary>

- 예약 후 한 번도 착석하지 않은 좌석에는 이탈 타이머를 적용하지 않습니다.
- 제한 시간 전에 사람이 돌아오면 복귀 알림과 이탈 타이머를 취소합니다.
- 처음부터 짐만 놓인 좌석과 이용자가 떠난 뒤 짐이 남은 좌석을 구분합니다.
- 카메라 연결이 오래 끊기면 기존 상태만으로 반납을 확정하지 않고 복구 후 다시 확인합니다.
- 소지품 소유자를 확인하지 못해도 짐이 있다는 사실은 유지합니다.

</details>

## 6. Render 배포와 데이터

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/geonwoo0407/Computer_vision_Termproject)

`render.yaml`의 배포 과정:

1. GitHub `main` 브랜치를 Render Blueprint에 연결합니다.
2. `requirements.txt`의 Flask, pywebpush, Gunicorn을 설치합니다.
3. Gunicorn `gthread` 1 worker·16 threads로 앱을 실행합니다.
4. `/health`로 서버와 DB 상태를 확인합니다.

| 환경변수 | 역할 |
| --- | --- |
| `SEAT_ADMIN_PASSWORD` | 관리자 로그인과 Jetson 카메라 인증 |
| `FLASK_SECRET_KEY` | 세션 쿠키 서명 |
| `SEAT_PUBLIC_URL` | Web Push 발신 주체 URL |
| `SESSION_COOKIE_SECURE` | HTTPS 전용 세션 쿠키 |
| `SEAT_DATABASE` | SQLite 저장 경로; 영구 디스크 사용 시 `/var/data/seats.db` |

> [!WARNING]
> 현재 free plan의 로컬 SQLite는 재배포·재생성 시 초기화될 수 있습니다. 장기 운영 시 Persistent Disk를 연결하고 `SEAT_DATABASE`를 지정해야 합니다.

<details>
<summary><strong>PWA와 휴대폰 알림</strong></summary>

- Android/Chrome: HTTPS 접속 후 **앱 설치**를 선택합니다.
- iPhone/Safari: 공유 메뉴에서 **홈 화면에 추가**를 선택합니다.
- iPhone/iPad의 Web Push는 홈 화면에 설치한 앱에서 알림을 허용해야 합니다.
- 앱 화면은 일부 정적 파일만 오프라인 저장하며 좌석 조회·예약은 네트워크 연결이 필요합니다.

</details>

## 7. 저장소 구성

| 경로 | 역할 |
| --- | --- |
| [`app.py`](app.py) | Flask 앱, SQLite 스키마, 로그인, 좌석 상태, SSE |
| [`seat_policy.py`](seat_policy.py) | 복귀 알림과 반납 대기 시간 정책 |
| [`seat_push.py`](seat_push.py) | Web Push 키·구독·발송 작업 |
| [`templates/`](templates) · [`static/`](static) | 학생·관리자 화면, 좌석 배치도, PWA |
| [`vision/main.py`](vision/main.py) | 비전 모듈 실행 진입점 |
| [`vision/camera.py`](vision/camera.py) · [`detector.py`](vision/detector.py) · [`depth.py`](vision/depth.py) | RGB-D 입력, YOLO 검출, 3D 좌표 계산 |
| [`vision/person_tracking.py`](vision/person_tracking.py) · [`person_reid.py`](vision/person_reid.py) | 사람 추적과 두 카메라 ID 통합 |
| [`vision/stereo_board.py`](vision/stereo_board.py) · [`stereo_geometry.py`](vision/stereo_geometry.py) | 스테레오 캘리브레이션과 공통 좌표계 변환 |
| [`vision/seat_fusion.py`](vision/seat_fusion.py) · [`seat_app.py`](vision/seat_app.py) | 좌석 관측 통합과 Render 전송 |
| [`vision/calibration_results/`](vision/calibration_results) | 캘리브레이션·Depth 보정·검증 결과 |
| [`seat_led/`](seat_led) | Jetson LED 브리지, ESP32 펌웨어, 좌석-링 설정 |
| [`render.yaml`](render.yaml) | Render 빌드·실행·환경변수 정의 |
| `test_*.py` · [`vision/tests/`](vision/tests) · [`seat_led/tests/`](seat_led/tests) | 웹앱·비전·LED 자동 테스트 |

상세 문서:

- [현장 캘리브레이션](vision/CALIBRATION.md)
- [비전 모듈](vision/README.md)
- [Jetson·ESP32 LED 연동](seat_led/README.md)
- [테스트 결과](TEST_RESULTS.md)

## 8. 시연 및 검증

### 권장 시연 순서

1. Render `/demo`에서 **시연 모드**를 선택하고 전체 상태를 초기화합니다.
2. 학생 화면에서 1번 좌석을 예약합니다.
3. 시연 화면에서 1번을 **착석 + 짐**으로 바꾸고 이용 중 표시를 확인합니다.
4. **사람 없음 + 짐**으로 바꾸고 자리비움 타이머를 확인합니다.
5. 2번 좌석을 미예약 착석으로 바꾸고 관리자 경고와 LED 조건을 확인합니다.
6. 사람·짐을 모두 제거해 좌석이 이용 가능으로 돌아오는지 확인합니다.
7. 반납 대기 좌석은 관리자가 확인 후 반납해야 다시 열리는지 확인합니다.

### 자동 테스트

전체 테스트는 웹앱·비전·LED 의존성을 모두 설치한 환경에서 실행합니다.

```bash
# 웹앱·좌석 정책·DB 동시성
python -m unittest -v

# 비전 단위·회귀 테스트
(cd vision && python -m unittest discover -s tests -v)

# Flask → LED 브리지 연동
python -m unittest discover -s seat_led/tests -v

# 브라우저 로직 (Node.js 설치 시)
node --test tests/*.cjs
```

| 검증 영역 | 현재 커밋 기준 확인 결과 |
| --- | --- |
| 웹앱·정책·DB | 87개 통과 |
| 비전 모듈 | 156개 통과 |
| LED 연동 | 11개 통과 |

실물 RealSense FPS·가림, ESP32 BLE 스캔·점등, 휴대폰 Push 수신은 해당 하드웨어와 배포 환경에서 별도로 확인합니다.

---

홈 화면 엠블렘 출처: [서울과학기술대학교 UI 안내](https://www.seoultech.ac.kr/intro/symbol/logo/emblem/)
