# SeatSense Vision Module

도서관 좌석 관측을 위한 RGB-D Vision 모듈입니다. RGB 영상과 RealSense
RGB-D 입력, YOLO 객체 검출, 객체별 거리/카메라 좌표, 좌석 ROI 후보,
바운딩 박스와 FPS 표시, JSONL 출력까지 구현되어 있습니다. 사람 추적과 소지품 소유자 후보를 계산하고, 앱에서 예약 정보와 함께 좌석 상태를 판단합니다.

두 카메라를 설치하면 **스테레오 보정 → 오차 검증 → 좌석 ROI 등록 → 실시간 관측** 순서로 진행합니다. 보정값은 `stereo.json`, 좌석 영역과 빈 좌석 기준 영상은 `seats.npz`에 저장합니다. [현장 캘리브레이션 절차](CALIBRATION.md)

실시간 관측을 Flask 앱과 ESP32 LED에 연결하는 방법은 [좌석 LED 안내](../seat_led/README.md)에 있습니다.

## 사람 ID와 두 카메라의 좌석 추적

`--track-owners`는 YOLO로 사람과 소지품을 검출하고, 사람 박스에서 OSNet 외형 특징을 추출해 추적합니다. 좌석 번호와 사람 ID는 별개입니다. 새 사람이 같은 자리에 앉으면 점유는 관측할 수 있고, 이전 사람의 ID를 복구하려면 여러 프레임에서 외형이 일치해야 합니다. 가림이나 유사한 복장으로 구별하기 어려운 동안 ID가 미확정으로 표시될 수 있습니다. 모델은 저장소에 포함돼 있습니다. [모델 정보](models/README.md)

두 카메라의 등록 결과가 `output/reading_room/seats.npz`에 있으면 아래 명령으로 시작합니다. 프로그램이 파일에서 카메라 시리얼, 좌석 번호, 책상 꼭짓점과 착석 영역을 읽습니다.

```bash
python main.py --track-owners --registered-seat-map output/reading_room/seats.npz
```


## Jetson에서 TensorRT로 실행

기존 `config.json`과 `.venv-linux`는 CPU 실행용으로 유지합니다. Jetson에서는
별도 `.venv-jetson` 환경과 `config.jetson.json`을 사용하는 실행기를 이용합니다.
모델은 같은 YOLO11n이고, confidence 0.35, image_size 640, 검출 클래스,
좌석 판단과 깊이 계산은 그대로입니다. 엔진은 FP16으로 최적화하므로 경계에
걸린 검출의 confidence와 좌표는 CPU FP32 결과와 조금 달라질 수 있습니다.
Jetson 설정의 `compiled_nms: true`는 torchvision의 컴파일된 NMS를 사용합니다.
기존 설정에서 이 항목을 생략하면 기존 Ultralytics 경로를 유지합니다.
책상 색 변화 계산은 세 채널 전용 합계·최댓값 연산으로 최적화했습니다.
기존 수식과의 정확한 배열 일치 및 연속 관측 결과를 회귀 테스트로 검사합니다.

저장소 루트에서 실행합니다. 상대 경로 인수는 `vision` 기준입니다.

```bash
# 실제 연결된 카메라 확인
./vision/run_jetson.sh main --list-cameras

# RGB-D 검출 및 화면 표시 (카메라가 여러 대면 --serial 번호 지정)
./vision/run_jetson.sh main

# 현장에서 등록한 좌석 ROI로 두 카메라 실행
./vision/run_jetson.sh multiview live output/reading_room/seats.npz --profile

# 종료 조건이 있는 실제 카메라 시험: 초기 10프레임 이후 전체 처리 FPS 출력
./vision/run_jetson.sh multiview live output/reading_room/seats.npz --no-display --profile --max-frames 310

# 기존 API 연결은 같은 명령에 --app-url http://127.0.0.1:5000 추가
# SEAT_ADMIN_PASSWORD는 기존 방식으로 환경변수에 설정
```

위 명령은 현장 절차에서 생성한 좌석 파일을 사용합니다. 다른 폴더에 등록했다면 해당 NPZ 경로를 넣습니다. 실행 직후 `YOLO backend=TensorRTBackend device=cuda:0`이 출력되는지
확인하세요. `input_fp16` 표시는 입력 텐서 형식이며, 내부 FP16 계산 여부와는 다릅니다.
엔진을 불러오지 못하면 오류로 종료하며 CPU로 자동 전환하지 않습니다.

반복 검증 명령:

```bash
./vision/run_jetson.sh test -v
./vision/run_jetson.sh benchmark output/ubuntu-smoke.mp4 --frames 100 --output output/jetson/new_benchmark.json
```

벤치마크는 저장된 영상을 메모리에 읽은 뒤 워밍업을 제외하고 검출 호출 전체를
측정합니다. 보고서에는 백엔드, 평균/중앙값/p95 지연, 전처리·추론·후처리 시간,
입력별 검출 결과가 포함됩니다. 이 FPS에는 카메라 대기·좌석 판단·화면·HTTP 전송이
포함되지 않으므로 실제 운영 FPS는 `multiview live --profile`로 확인합니다.
두 카메라의 `Pipeline` FPS는 합계이며 화면 FPS는 카메라별입니다.

환경을 다시 만들 때는 **JetPack 6 / CUDA 12.6 / Python 3.10**이 필요합니다.
JetPack이 설치한 TensorRT 10.3을 사용하며 시스템 패키지를 교체하지 않습니다.
기존 `.venv-linux`의 pip를 이용하면 시스템에 `ensurepip`가 없어도 구성할 수 있습니다.

```bash
python3 -m venv --without-pip --system-site-packages .venv-jetson
.venv-linux/bin/python -m pip --python .venv-jetson/bin/python install -r vision/requirements.jetson.txt
./vision/run_jetson.sh export
```

실행기는 cuDSS 라이브러리 경로도 설정하므로 GPU 작업에는 `run_jetson.sh`를
사용하세요. 엔진 생성은 원본 `yolo11n.pt`를 `output/jetson`으로 복사한 뒤
해당 Jetson에서 수행합니다. 기존 파일이 있으면 덮어쓰지 않습니다. 재생성 시
`export --output-dir output/jetson_new`로 생성하고 설정의 모델 경로를 바꿉니다.
엔진은 GPU·TensorRT 버전에 종속되므로 노트북에서 만든 엔진을 복사해 쓰지 않습니다.

공식 설치 및 엔진 안내: https://docs.ultralytics.com/guides/nvidia-jetson/

2026-12-01 로컬 검증 결과 (Orin Nano Super 8GB, 기존 15W 모드):

| 측정 | 결과 |
| --- | --- |
| 기존 CPU 검출 처리 | 1.73 FPS |
| TensorRT 검출 처리, 저장 영상 160회 | 37.49 FPS |
| 카메라 1대 + 화면 + 좌석 6개 + JSONL, 초기 10회 제외 300회 | 28.35 FPS |
| 회귀 테스트 | CPU/GPU 환경 각각 34개 통과 |
| 저장 입력 검출 비교 | 48개 박스 모두 대응, 최소 IoU 0.9826 |

위 FPS는 한 카메라에서 측정한 값입니다. 검출 비교는 저장된 표본에 한정되며 전체 정확도 평가를
대체하지 않습니다. 장면과 다른 실행 프로그램에 따라 FPS는 달라집니다.

## Windows에서 실행

64비트 Python 3.12가 설치된 Windows에서 PowerShell을 열고 이 README가 있는
`vision` 폴더로 이동합니다. 처음 한 번 `.\setup_windows.cmd`를
실행하면 이 폴더의 `.venv`에 CPU용 PyTorch, OpenCV, RealSense와 시연용 Flask를 설치합니다.
RealSense D435/D435i 두 대를 연결한 뒤 `.\run_windows.cmd`를 실행하면 시리얼
번호 순서대로 `camera_1`, `camera_2`에 배정하고 두 RGB-D 입력으로 YOLO를
실행합니다. 미리보기 창에서 **Q**로 종료합니다. 자동 선택 모드에서 USB 2로
연결된 카메라가 있으면 기본 30 FPS를 최대 15 FPS로 낮춥니다.
YOLO가 처음 실행될 때 기본 모델 `yolo11n.pt`를 내려받으므로 인터넷 연결이 필요합니다.

```powershell
.\setup_windows.cmd
.\run_windows.cmd --list-cameras
.\run_windows.cmd
.\run_windows.cmd --dual-realsense --camera-only --no-display --max-frames 100
.\run_windows.cmd --input-type video --source "C:\Videos\sample.mp4" --no-display --max-frames 10 --jsonl output\detections.jsonl
```

카메라 없이 시연하려면 아래 명령으로 로컬 Flask 앱을 실행합니다. 터미널에
나오는 관리자 주소와 임시 로그인 정보를 사용한 뒤 Enter를 누르면 시연이 시작됩니다.
판정 결과만 보려면 두 번째 명령을 실행합니다.

```powershell
.\.venv\Scripts\python.exe demo_local.py
.\.venv\Scripts\python.exe multiview.py demo
```

카메라 두 대를 직접 고르거나 순서를 지정하려면 `--list-cameras`에 표시된
시리얼을 `--serials`에 순서대로 적습니다. 아래 숫자는 예시입니다.

```powershell
.\run_windows.cmd --input-type realsense --serials 948522070995 148522071908 --fps 15
```

아래의 체커보드, 두 카메라 보정, 상판 실험도 사용할 수 있습니다.
PowerShell에서 아래 예시의
`python`은 `.\.venv\Scripts\python.exe`로 바꾸고, 줄 끝의 `\`는 빼고
한 줄로 입력합니다. 현재 시각이 들어간 파일명은
`"output/fusion_$(Get-Date -Format yyyyMMdd_HHmmss).jsonl"`처럼 지정합니다.

## PC 환경 준비

Python 3.10 이상을 권장합니다. `vision/` 폴더에서 다음 명령을 실행합니다.

```bash
python -m pip install -r requirements.txt
```

RealSense 입력을 쓸 때만 `python -m pip install 'pyrealsense2>=2.54'`를 추가로 실행합니다.

Linux에서 CUDA 패키지 없이 CPU 전용으로 가볍게 설치하려면 PyTorch를 먼저
설치한 뒤 나머지 의존성을 설치합니다.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r requirements.txt
```

기본 모델은 가벼운 `yolo11n.pt`이며 첫 실행 때 Ultralytics가 모델 파일을
다운로드합니다. 기본 장치는 CPU입니다. CUDA가 설정된 PyTorch 환경에서는
`--device 0`으로 GPU를 선택할 수 있습니다.

## Jetson Ubuntu 22.04 · Python 3.10

저장소 최상위 폴더에서 실행합니다. 웹앱과 비전 모듈은 같은 가상환경을 사용합니다.
새 환경에서 `venv`가 `ensurepip` 오류를 내면 Ubuntu의 `python3.10-venv` 패키지가 필요합니다.

```bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0
python -m pip install -r requirements.txt -r vision/requirements.txt
```

카메라 없이 웹앱 연동을 시연하거나, RGB 동영상에서 YOLO 검출 결과를 확인할 수 있습니다.

```bash
python vision/demo_local.py
python vision/main.py --input-type video --source /path/to/video.mp4 \
  --model vision/yolo11n.pt --no-display --max-frames 10 \
  --jsonl vision/output/detections.jsonl
```

두 번째 명령에는 실제 동영상 경로를 넣습니다. 모델 파일이 없으면 첫 실행에 다운로드합니다.
RealSense를 쓰려면 `python -m pip install 'pyrealsense2>=2.54'`를 실행하고 카메라를 USB 3 포트에 연결합니다.
`python vision/main.py --list-cameras`로 시리얼을 확인한 뒤 아래 RGB-D 진단 명령에 넣습니다.
Jetson GPU로 실행하려면 [NVIDIA Jetson용 PyTorch 설치 안내](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)에 따라 JetPack에 맞는 CUDA 지원 환경을 준비합니다.

## 실행

두 카메라의 현장 설정과 실시간 실행 명령은 [현장 캘리브레이션 절차](CALIBRATION.md)에 있습니다. 아래 예제는 단일 카메라 시험과 좌석 관측의 앱 연동을 다룹니다.

### RealSense 한 대로 7번 좌석 시험

이 폴더에서 `main.py --list-cameras`로 실제 시리얼을 확인하고, 화면에 책상과 의자가
보이도록 카메라를 고정합니다. 아래의 `CAMERA_SERIAL`을 실제 시리얼로 바꿉니다.

```bash
../.venv-linux/bin/python multiview.py register-seats output/seat7_single.npz --serials CAMERA_SERIAL --seats 7
../.venv-linux/bin/python multiview.py live output/seat7_single.npz --app-url http://127.0.0.1:5000
```

등록 창에서 빈 책상과 의자를 보여준 뒤 **F**를 누르고, 상판 모서리 네 점을 둘레
순서로 선택한 다음 착석한 사람의 몸통 중앙이 들어올 영역을 지정합니다. 카메라를
옮기거나 교체하면 새 파일에 다시 등록합니다. 한 대 모드에서는 의자 영역의 YOLO
사람 검출과 등록된 소지품 검출을 사용합니다. Flask의 카메라 API 모드와 Jetson
LED 제어는 [연동 안내](../seat_led/README.md)를 참고하세요.

### 두 시점의 RGB 관측을 SeatSense 앱으로 보내기

**삼각대 없이 앱까지 시연**하려면 개발 PC에서 아래 명령을 실행합니다.

```bash
python demo_local.py
```

터미널에 뜬 로컬 관리자 주소를 열고 이번 시연용 아이디와 비밀번호로 로그인합니다.
배치도의 1번 좌석을 보면서 터미널에서 Enter를 누르면 두 시점의 모의 영상이 약
23초간 재생 처리됩니다. 빈자리, 한쪽에서 사람이 보임, 한쪽 상판만 변함, 두
상판의 같은 위치가 변함, 다시 비워짐 순서입니다. 사람 박스는 모의 입력이며
상판 변화 검출·두 시점 결합·앱 API·화면 실시간 갱신은 실제 코드를 실행합니다.
시연은 기존 Flask 앱을 임시 DB와 임시 비밀번호로 실행합니다. 끝난 뒤 Enter로
닫습니다. `--seat 138`처럼 시험 번호를 바꿀 수 있습니다. 기본값은 저장소 루트의
`app.py`입니다. Ubuntu에서는 해당 루트에 `.venv-linux/bin/python`이 있으면 그
가상환경을 사용하고, 그 외에는 시연 명령을 실행한 Python을 사용합니다.
다른 앱 경로나 Python이 필요하면
`--app`과 `--flask-python`으로 지정합니다.

앱 없이 판정만 확인할 때는 `python multiview.py demo`를 실행합니다.
`--jsonl output/demo.jsonl`을 추가하면 카메라별 사람·소지품 후보, 상판 변화
영역, 두 시점의 판정이 기록됩니다. 각 실행에는 새 파일명을 사용합니다.

**두 영상에서 좌석 ROI를 직접 등록**하려면 양쪽에서 보이는 좌석을 지정합니다. 아래 1번은
예시 번호입니다. 실제 좌석 번호를 여러 개 공백으로 구분해 넣을 수 있습니다.

```bash
python multiview.py register-seats output/reading_room.npz \
  --serials 948522070995 148522071908 --seats 1
python multiview.py live output/reading_room.npz \
  --jsonl "output/fusion_$(date +%Y%m%d_%H%M%S).jsonl"
```

1. 상판과 의자를 비우고 첫 카메라 창에서 **F**를 누릅니다. 빈 영상 15장의
   중앙값이 기준 영상이 됩니다.
2. 한 좌석이 사용하는 상판의 꼭짓점 네 개를 둘레를 따라 A, B, C, D 순으로
   누른 뒤 **Enter**를 누릅니다. **R**로 다시 선택할 수 있습니다. 이어서
   그 좌석에 앉은 사람의 몸통과 의자가 들어올 범위를 드래그하고 **Enter**를 누릅니다.
3. 두 번째 카메라에서도 **같은 실제 좌석과 같은 물리적 꼭짓점 A, B, C, D**를
   같은 순서로 선택합니다. 반대쪽에서 보면 A가 화면의 오른쪽에 있을 수 있습니다.
   등록한 ROI는 시리얼 번호에 연결됩니다. 카메라 구도가 바뀌면 ROI와 빈 기준 영상을 다시 등록합니다.
4. 먼저 `live` 창에서 좌석 윤곽과 카메라별 판정을 확인합니다. 실제 앱에 보내려면
   앱의 `/demo`에서 **카메라 API 모드**를 선택하고 아래처럼 서버 주소를 지정합니다.
   비밀번호는 앱에서 설정한 관리자 비밀번호입니다.

```bash
read -rsp 'SeatSense 관리자 비밀번호: ' SEAT_ADMIN_PASSWORD && echo
export SEAT_ADMIN_PASSWORD
python multiview.py live output/reading_room.npz --app-url http://127.0.0.1:5000
```

Windows PowerShell에서는 다음 명령을 사용합니다.

```powershell
$env:SEAT_ADMIN_PASSWORD = [System.Net.NetworkCredential]::new('', (Read-Host 'SeatSense 관리자 비밀번호' -AsSecureString)).Password
.\.venv\Scripts\python.exe multiview.py live output/reading_room.npz --app-url http://127.0.0.1:5000
```

원격 앱에는 HTTPS 주소를 사용합니다. 앱은 `POST /api/action`의
`action=detect`, `source=camera`, `seat_id`, `occupied`, `belongings`를 받아
`/api/live`로 화면에 전달합니다. 소유자나 예약 변경 요청은 보내지 않습니다.

| 수업 기법 | 실제로 쓰이는 곳 |
| --- | --- |
| L01 배경 추출·영상 차분, L02 필터링·임계값·모폴로지 | 빈 상판과 비교하고 작은 변화 영역을 제거합니다. 기존 `DeskChangeDetector`를 양쪽에 재사용합니다. |
| L03 색 정보 | 밝기 차이와 채널 비율 변화를 함께 검사합니다. 밝기만 달라진 영역은 불확실할 수 있습니다. |
| L05 평면 호모그래피 | 카메라마다 상판 네 대응점으로 `getPerspectiveTransform`을 구하고 `warpPerspective`로 160×96 상판 영상에 정렬합니다. 사람과 의자의 위치는 각 카메라의 원본 RGB 영상에서 판단합니다. |
| 사전학습 객체 검출 | 전체 영상에서 사람과 등록된 소지품을 찾습니다. 중심점이 두 좌석에 겹치면 해당 좌석의 증거를 불확실로 둡니다. 의자 박스는 상판 가림의 단서로 사용합니다. |

두 카메라의 호스트 수신 시각 차이가 기본 0.5초 이내인 프레임을 한 번씩
짝지어 비교합니다. 한쪽에서만 사람이나 등록된 짐을 봐도 해당 관측을 사용할 수
있습니다. 미등록 물체는 양쪽 상판에서 변화 영역이 작은 쪽 면적의 25% 이상
겹칠 때 짐 후보가 됩니다. 어느 쪽에도 알려진 짐이 없고 두 상판 모두 변화가
없을 때만 짐 없음으로 처리합니다. 한쪽에만 생긴 차분, 가림, 미수신 등으로
사람·짐 중 하나라도 확정할 수 없으면 새 앱 상태를 보내지 않습니다.
기본값은 최소 세 쌍의 연속 관측과 사람·짐 있음 2초, 모두 없음 5초입니다.
현장 조정 전의 시작값입니다. 자동 반납과 짐의 소유자 결정은 별도 단계입니다.

### 단일 카메라 및 RGB-D 진단

현재 `config.json`은 USB 3.2로 연결된 RealSense 시리얼 `948522070995`
한 대를 640×480@30으로 사용하도록 설정되어 있습니다.

연결된 RealSense 목록만 확인할 때는 YOLO를 로드하지 않습니다.

```bash
python main.py --list-cameras
```

RealSense RGB-D 입력만 100프레임 진단할 때도 YOLO를 로드하지 않습니다.

```bash
python main.py --camera-only --serial 948522070995 \
  --no-display --max-frames 100
```

초기 자동 노출 및 Depth 안정화를 위해 기본 30프레임은 측정에서 제외합니다.
진단 결과에는 수신 프레임, 누락 프레임, timeout, 측정 FPS, 유효 Depth 비율,
Color/Depth timestamp 차이와 timestamp 역행 횟수가 표시됩니다.

두 대를 동시에 진단하려면 각 카메라가 단독 테스트를 통과한 뒤 serial을
명시합니다. 카메라마다 독립 pipeline과 크기 1의 최신 프레임 큐를 사용합니다.
미리보기는 `camera_1`, `camera_2` 별도 창으로 생성되어 좌우로 배치됩니다.
각 창의 FPS는 해당 카메라가 실제로 처리된 FPS이며, JSON의 `pipeline_fps`에는
두 카메라를 합친 전체 처리 FPS가 별도로 기록됩니다.

```bash
python main.py --camera-only \
  --serials 948522070995 148522071908 \
  --no-display --max-frames 100
```

```bash
python main.py
```

시리얼을 명시해서 실행하려면:

```bash
python main.py --input-type realsense --serial 948522070995
```

일반 웹캠 0번:

```bash
python main.py --input-type video --source 0
```

RGB 동영상 파일:

```bash
python main.py --input-type video --source path/to/video.mp4
```

화면 없이 10프레임만 처리하고 팀원 연동용 JSONL을 저장하는 스모크 테스트:

```bash
python main.py --input-type video --source path/to/video.mp4 \
  --no-display --max-frames 10 \
  --jsonl output/detections.jsonl
```

미리보기에서 `q`를 누르면 정상 종료합니다. 모델, confidence, 입력 장치와
대상 클래스는 `config.json`에서 바꿀 수 있고 주요 실행 옵션은 CLI에서
덮어쓸 수 있습니다.

## COCO 의자 검출

고정한 카메라의 전체 RGB 영상에서 의자를 찾습니다. 영역 지정 없이 실행하면
검출된 의자마다 하늘색 박스와 `chair` 신뢰도가 표시됩니다.

```bash
python main.py --chair-only --serial 948522070995 \
  --jsonl "output/chair_coco_$(date +%Y%m%d_%H%M%S).jsonl"
```

빈 의자를 책상 안쪽에 넣고, 반쯤 빼고, 옆으로 돌린 뒤 각 위치에서 잠시 멈춰
같은 의자에 박스가 뜨는지 확인합니다. 마지막에 가방을 올려 가려진 상태도
비교할 수 있습니다. `q`로 종료하면 검출이 없었던 프레임까지 JSONL에 남습니다.
각 프레임의 의자 위치와 신뢰도를 기록하며, 의자 위 소지품 판정은 별도 실험입니다.

## 책상 한 구역에서 미등록 물체 실험

책상 상판을 비우고 실행하면 실시간으로 구도를 맞출 수 있습니다. 이 실험은 RealSense 컬러
스트림으로 선택한 구역을 촬영하고, 빈 상판과의 RGB 변화로 물체 후보를 표시합니다.

```bash
session="output/library_$(date +%Y%m%d_%H%M%S)"
python desk.py record "$session" --serial 948522070995
python desk.py replay "$session"
```

1. `LIVE` 창을 보며 카메라를 움직입니다. 원하는 구도에 카메라를 고정한 뒤
   창에서 **F**를 누르면 그 순간의 화면이 멈춥니다.
2. 멈춘 화면에서 빈 상판을 드래그하고 **Enter**를 누릅니다. 선택 중 **c**를 누르면
   실시간 화면으로 돌아갑니다. 확정 후에는 기준 영상을 준비하는 약 3초간 책상을 비워 둡니다.
3. `READY`에서 **R**을 누르면 저장이 시작됩니다. 구도를 다시 잡으려면 **B**를 누릅니다.
   `REC`가 뜨면 천을 놓고 손을 뗍니다.
   10초 정도 그대로 뒀다가 치워 보세요. 그림자만 드리우는 구간도 비교해 보세요.
4. 영상 창에서 **Q**를 누르면 종료합니다. 기본은 초당 약 5프레임, 최대 150프레임입니다.
   다음 촬영에는 새 폴더 이름을 사용합니다.
5. `replay`는 저장된 기준과 관측 프레임을 순서대로 읽어 같은 검사를 수행합니다.
   이전 RGB-D 녹화도 동일한 명령으로 컬러 영상만 재생·판정합니다.
   터미널로만 확인하려면 `--no-display`를 붙입니다.

키 입력을 받을 GUI가 없는 환경에서는 `record --no-display`에 `--roi X Y W H`를 함께
지정하면 기준 수집 후 자동으로 녹화합니다.

`reference.npz`는 15개 표본의 픽셀별 중앙값과 serial, 원본 해상도, ROI 좌표를
보관합니다. 각 `frame_*.npz`에는 `color_bgr`(uint8), 프레임 번호,
컬러 타임스탬프(ms)가 들어갑니다. 좌표는
ROI 왼쪽 위를 원점으로 사용합니다. 카메라 위치나 각도가 달라지면 새 기준을 촬영합니다.

빈 상판과 비교해 RGB 채널 값과 채널 간 색 비율이 함께 변한 영역을 구합니다.
같은 위치에서 3개 표본 연속 변화가 나타나고 열림·닫힘 연산
후 연결된 영역이 ROI의 1% 이상(최소 12픽셀)이면 `object_candidate`로 표시합니다.
`uncertain`은 밝기만 변하거나 색 변화가 아직 충분히 지속되지 않은 경우 등이며,
`no_change`는 유의한 변화가 관측되지 않은 경우입니다. 머무르는 손도 물체 후보가
될 수 있습니다. 이 실험의 출력은 상판 관측용이며 기존 YOLO 좌석 JSON과는 독립적입니다.

## 출력 인터페이스

`VisionDetector.process_frame(...)`는 JSON 직렬화가 가능한 `dict`를
반환합니다. 각 detection에는 class, confidence, bbox, center, `depth_m`,
`position_3d_m`, 유효 depth 픽셀 수와 좌석 후보가 들어갑니다. RGB 영상처럼
depth가 없는 입력은 거리와 3D 위치를 `null`로 둡니다. 임의의 Tracking ID는
만들지 않습니다.

객체 거리는 bbox 중앙 50% 영역에서 0.1~10m 사이의 유효 픽셀 median으로
계산합니다. 유효 픽셀이 20개보다 적거나 0/포화값뿐이면 임의 거리로
대체하지 않고 `null`을 반환합니다. 3D 위치는 해당 카메라 좌표계 기준이며,
두 카메라의 공통 좌표 변환은 포함하지 않습니다.

`seat_rois.json`은 12석 편집용 템플릿입니다. 현재 좌표는 실제 현장 보정값이
아니므로 `calibrated`가 `false`이며 좌석 후보를 만들지 않습니다. 실제 화면에
맞춰 rectangle/polygon 좌표를 수정한 뒤 `calibrated`를 `true`로 바꾸고 다음과
같이 실행합니다.

```bash
python main.py --seat-rois seat_rois.json
```

COCO 사전학습 모델은 `person`, `chair`, `backpack`, `handbag`, `suitcase`, `laptop`,
`cell phone`, `book`을 지원하며 현재 검출 대상으로 설정했습니다. `book`은
COCO class 73이지만 작은 객체라 실제 도서관 환경에서 성능 검증이 필요합니다.

## 파일 역할

- [stereo_board.py](stereo_board.py)와 [stereo_points.py](stereo_points.py)는 각각 체커보드와 RGB-D 대응점으로 두 카메라의 외부 파라미터를 계산하고 검증합니다.
- [stereo_geometry.py](stereo_geometry.py)는 보정값을 읽고 각 카메라의 관측을 공통 좌표계로 변환합니다.
- [roi_projection.py](roi_projection.py)는 좌석 영역을 반대편 영상에 투영합니다. [multiview.py](multiview.py)는 좌석을 등록하고 [seat_fusion.py](seat_fusion.py)의 두 시점 관측을 앱에 전달합니다.

- `main.py`: CLI 실행과 화면/JSONL 출력
- `camera.py`: 웹캠, RGB 동영상, 단일/다중 RealSense RGB-D 입력
- `depth.py`: bbox 중앙 영역 median depth와 3D 좌표 계산
- `detector.py`: YOLO 추론과 검출 결과 데이터 구성
- `seat_roi.py`: ROI 겹침 후보와 좌석별 기본 관측 생성
- `config.json`: 모델 및 검출 설정
- `seat_rois.json`: 12개 좌석 ROI 편집 템플릿
- `requirements.txt`: 최소 실행 의존성

## 현재 확인한 환경

- Python 3.13.13 / OpenCV 5.0.0 / NumPy 2.5.1
- PyTorch 2.15.0+cpu / Ultralytics 8.4.215
- 웹캠 0번에서 실제 1프레임 입력 및 YOLO 추론 정상
- 샘플 RGB 영상 2프레임 처리, 사람 검출 및 JSONL 저장 정상
- USB 3.2 RealSense `948522070995`의 정렬된 RGB-D 640×480@30 수신 정상
- 실제 카메라 RGB-D+YOLO 통합 10프레임 및 JSONL 출력 정상(CPU 평균 약 12 FPS)
- 현재 테스트 화면에는 지원 객체가 없어 객체별 실제 depth 표본은 미확인
- 모의 depth로 거리, 3D 위치와 ROI 후보 출력 정상
- 미리보기 창과 `q` 종료는 자동 테스트하지 않음
- 2026-11-20 USB 3.2 RealSense 2대 각각 warm-up 30 + 측정 100프레임 정상
- 단일 진단에서 양쪽 모두 약 30 FPS, 누락/timeout/timestamp 역행 0
- 듀얼 RGB-D 동시 진단에서 양쪽 100프레임, queue drop 0
- 듀얼 YOLO26 CPU 경로에서 카메라별 serial/frame ID 분리 및 JSONL 출력 정상
- 듀얼 YOLO26 CPU 40프레임 테스트에서 queue drop은 camera_1 51,
  camera_2 52로 측정됨. 합산 60 FPS 입력보다 CPU 추론이 느린 것이 원인이며,
  최신 프레임을 유지하고 오래된 프레임을 버리는 동작은 정상
