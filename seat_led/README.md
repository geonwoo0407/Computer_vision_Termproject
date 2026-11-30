# SeatSense Jetson·ESP32 좌석 LED

RealSense 두 대의 RGB 영상은 기존 `computer_vision_term/multiview.py`와
`seat_fusion.py`로 처리합니다. 영상 프로그램은 좌석별로 안정화된 관측을
`POST /api/action`에 보냅니다. Flask가 점유와 예약 상태를 관리하고, Jetson의
LED 프로그램은 `GET /api/live`에서 받은 최종 상태에 맞춰 ESP32에 명령을 보냅니다.

LED는 **사람이 있고 예약이 없을 때**만 켜집니다. 빈 좌석, 예약하고 착석한 좌석,
사람 없이 짐만 있는 좌석은 꺼집니다. 앱의 `warning`에는 짐이나 이석도 포함되므로
물리 LED는 `occupied`와 `reserved`만 사용합니다. 영상 프로그램에서 같은
`detect` 형식을 유지하면 이후 객체 추적을 붙여도 LED 브리지를 그대로 쓸 수 있습니다.

## ① Arduino IDE로 첫 번째 링 시험

1. 첫 번째 링의 **LED 소자 개수**를 직접 세거나 구매 페이지에서 확인합니다. 12개
   링이 같은 개수인 구성입니다. [led_settings.h](firmware/SeatSenseRing/led_settings.h)의
   `LEDS_PER_RING`에 **링 한 개의 LED 개수**를 입력합니다. 현재 구성은 링당
   `12`개입니다. 링을 바꾸면 실제 개수도 다시 확인합니다. 값이 `0`이면 시리얼
   안내를 출력하고 DATA 제어를 건너뜁니다.
2. GPIO18을 1번 링 **DIN** 쪽에 연결하고, 링의 DOUT→다음 DIN 순서로 1~12번을
   정합니다. 5V 외부 전원과 GND는 각 링에 병렬로 연결하고 ESP32와 LED의 GND를
   공통으로 연결합니다. GPIO18은 DATA 출력입니다. 5V NeoPixel 호환 링에는
   74AHCT125 같은 3.3V→5V 로직 레벨 변환기를 사용합니다. 기본 `PIXEL_TYPE`은
   WS2812 호환 RGB, GRB 순서, 800kHz입니다. 실제 링이 RGBW이거나 색 순서가 다르면
   소자 사양에 맞춰 바꿉니다. [Adafruit NeoPixel 배선 안내](https://learn.adafruit.com/adafruit-neopixel-uberguide/best-practices)
3. Arduino IDE 환경설정의 추가 보드 매니저 URL에
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`을 추가합니다.
   보드 매니저에서 **esp32 by Espressif Systems 3.3.7**을 설치하고 **ESP32 Dev Module**을
   선택합니다. 라이브러리 매니저에서는 **Adafruit NeoPixel 1.15.6**을 설치합니다.
   BLE 라이브러리는 ESP32 보드 패키지에 포함되어 있습니다. [Espressif 보드 설치 안내](https://docs.espressif.com/projects/arduino-esp32/en/latest/installing.html)
4. [SeatSenseRing.ino](firmware/SeatSenseRing/SeatSenseRing.ino)를 열고
   배선 시험을 하려면 `led_settings.h`에서 `LED_TEST_ONLY = true`로 설정합니다.
   USB 데이터 케이블로 DevKitC V4를 연결하고,
   **Tools → Port**에서 해당 COM 포트를 선택해 **Upload**합니다. 연결이 불안정하면
   **Upload Speed**를 115200으로 설정합니다. 시리얼 모니터도 115200으로 엽니다.
5. 업로드 후 또는 EN/RESET을 한 번 누르면 전체를 끈 다음, **1번 링만** 낮은
   밝기(8/255)로 약 0.8초 켰다가 끕니다. 링 하나가 전부 켜지는지와 2번 링이
   꺼져 있는지 확인합니다.
6. 시험이 끝나면 `LED_TEST_ONLY = false`로 바꿔 다시 업로드합니다. 이 모드에서는
   모든 링을 끄고 `SeatSense-A`로 BLE 광고를 시작합니다. 시연 색과 밝기는
   `ON_RED`, `ON_GREEN`, `ON_BLUE`, `DEMO_BRIGHTNESS`에서 바꿉니다.

링 1개가 N픽셀이면 링 `r`의 제어 범위는 `(r-1)*N`부터 `r*N-1`까지입니다.
예를 들어 N=12이면 링 1은 0~11, 링 2는 12~23입니다. 하나의 체인으로 전체 버퍼를
전송할 때 지정한 링의 구간만 수정하므로 다른 링은 상태를 유지합니다.

## ② Jetson에서 BLE 단독 제어

Jetson에 이 프로젝트의 소스 폴더를 복사합니다. 아래 명령은 Jetson Linux의
프로젝트 루트(`app.py`가 있는 폴더)에서 실행하며 Python 3.10 이상을 사용합니다.

```bash
sudo apt update
sudo apt install python3-venv bluez rfkill
sudo systemctl start bluetooth
rfkill list bluetooth
bluetoothctl list
bluetoothctl power on
bluetoothctl show

python3 -m venv .venv-linux
.venv-linux/bin/python -m pip install -r requirements.txt -r seat_led/requirements.txt
.venv-linux/bin/python -m seat_led.jetson_led scan
```

`bluetoothctl show`의 `Powered: yes`와 `scan`에 뜬 ESP32 MAC 주소를 확인합니다.
`rfkill`에 소프트웨어 차단이 표시되면 `sudo rfkill unblock bluetooth` 후 전원을
다시 켭니다. Jetson에 Bluetooth 어댑터가 있으면 해당 어댑터가 `bluetoothctl list`에
표시됩니다. Bleak은 Linux에서 BlueZ와 D-Bus를 사용합니다. [Bleak Linux 백엔드](https://bleak.readthedocs.io/en/latest/backends/linux.html)

```bash
cp seat_led/config.example.json seat_led/config.local.json
nano seat_led/config.local.json
```

[예시 설정](config.example.json)의 MAC은 자리표시자입니다. `devices.esp32-a.address`를
`scan`에서 읽은 주소로 바꾸고, `seats`에 실제 앱의 좌석 ID를 입력합니다. 예시는
앱 7번→ESP32 A의 링 1, 앱 8번→같은 장치의 링 2입니다. 현재 구성처럼 링 12개를
장치 하나에 연결했다면 각 항목의 `device`를 `esp32-a`로 두고 링 번호만 구분합니다.
ESP32가 추가되면 `devices`에 이름과 MAC을 하나 더 등록합니다. 링 번호는 장치마다
1~12이며 다른 장치에서 동일한 번호를 쓸 수 있습니다. 다른 서버에서 Flask를
실행하면 `app_url`에 해당 서버의 기본 주소를 입력합니다.

카메라와 Flask 없이 BLE 동작만 시험하려면 같은 장치의 `watch` 또는 `hold`를
종료하고 아래 명령을 실행합니다.

```bash
.venv-linux/bin/python -m seat_led.jetson_led test-ring --config seat_led/config.local.json --device esp32-a --ring 1
```

링 1을 10초간 켠 뒤 끄며, ESP32가 두 명령을 모두 확인하면 `TEST_PASS`가 나옵니다.
실제 점등은 링을 보고 확인합니다. 켜진 시간을 바꾸려면 `--seconds 20`처럼 지정합니다.

각 명령을 따로 보내려면 아래처럼 실행합니다.

```bash
.venv-linux/bin/python -m seat_led.jetson_led set --config seat_led/config.local.json --device esp32-a --ring 1 on
.venv-linux/bin/python -m seat_led.jetson_led set --config seat_led/config.local.json --device esp32-a --ring 1 off
```

링 1을 계속 켜두고 시험하려면 실행 중인 `watch`를 먼저 Ctrl+C로 종료한 뒤 실행합니다.

```bash
.venv-linux/bin/python -m seat_led.jetson_led hold --config seat_led/config.local.json --device esp32-a --ring 1
```

`HOLD_ON`은 ESP32가 ON을 적용했다는 응답입니다. `hold`는 실행 중 같은 ON을
다시 보내고, 연결이 끊기면 재연결을 시도합니다. Ctrl+C는 명령 재전송만 멈추므로
링을 끄려면 위의 `set ... off` 명령을 실행합니다. 시험을 끝내고 자동 제어로
돌아가려면 `hold`를 멈춘 뒤 `watch`를 다시 실행합니다.

이어서 링 독립 제어를 확인합니다. 마지막에는 링 2만 켜져 있어야 합니다.

```bash
.venv-linux/bin/python -m seat_led.jetson_led set --config seat_led/config.local.json --device esp32-a --ring 1 on
.venv-linux/bin/python -m seat_led.jetson_led set --config seat_led/config.local.json --device esp32-a --ring 2 on
.venv-linux/bin/python -m seat_led.jetson_led set --config seat_led/config.local.json --device esp32-a --ring 1 off
```

`stage=scan`은 광고를 찾거나 스캔하는 단계, `stage=connect`는 GATT 연결·특성
확인 단계, `stage=write`는 명령 전송 또는 펌웨어 응답 단계의 실패입니다.
단독 시험을 끝낸 뒤에는 같은 방법으로 링 2도 끌 수 있습니다.

## ③ 앱 실행 → 좌석 등록 → 카메라 live → LED dry-run → BLE

**터미널 1에서 Flask를 먼저 실행합니다.**

```bash
read -rsp 'SeatSense 관리자 비밀번호: ' SEAT_ADMIN_PASSWORD; echo
export SEAT_ADMIN_PASSWORD
.venv-linux/bin/python app.py
```

브라우저에서 `http://127.0.0.1:5000/demo`를 열고 사용자 `admin`으로 로그인한 뒤
**카메라 API 모드**를 선택합니다. 다른 PC의 앱에 영상 결과를 보낼 때는 기존
`multiview.py`가 지원하는 HTTPS 앱 주소를 사용합니다. BLE 브리지는 읽기 전용
`/api/live`에 접속합니다.

**터미널 2에서 카메라 환경을 준비하고 2D 좌석 영역을 등록합니다.**

JetPack에 맞는 NVIDIA PyTorch, 호환 torchvision, RealSense Python 바인딩을 먼저
준비합니다. 예를 들어 JetPack 6.x에서는 RealSense의 Python 3.10 휠을 사용합니다.
시스템 Python에 JetPack용 패키지를 설치한 경우 다음처럼 `--system-site-packages`로
재사용합니다. [NVIDIA Jetson PyTorch 설치](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) · [RealSense Jetson 휠](https://pypi.org/project/pyrealsense2/)

```bash
cat /etc/nv_tegra_release
python3 --version
cd computer_vision_term
python3 -m venv --system-site-packages .venv-linux
.venv-linux/bin/python -c 'import torch, torchvision; print(torch.__version__, torch.cuda.is_available())'
.venv-linux/bin/python -m pip install -r requirements.txt
.venv-linux/bin/python main.py --list-cameras

read -rp '첫 번째 RealSense 시리얼: ' CAM1
read -rp '두 번째 RealSense 시리얼: ' CAM2
.venv-linux/bin/python multiview.py calibrate output/library_2d.npz --serials "$CAM1" "$CAM2" --seats 7 8
```

위 좌석 번호 7과 8은 예시입니다. 양쪽에서 같은 책상과 의자가 보이게 카메라를
고정하고, 빈 상판 상태에서 **F**를 누릅니다. 각 좌석의 상판 꼭짓점 A·B·C·D를
둘레 순서로 찍고 Enter, 의자와 착석한 몸통이 들어갈 영역을 드래그하고 Enter를
누릅니다. 두 번째 카메라 화면에서도 같은 물리적 꼭짓점 순서와 좌석 번호를
사용합니다. `--stereo`를 생략하면 체커보드 JSON 검사를 건너뜁니다. 저장된
`.npz`에 시리얼, 2D 영역, 빈 상판 기준 영상이 들어갑니다. 영상 설정이나
카메라 구도를 바꾸면 다시 등록합니다. [기존 2D 등록 안내](../computer_vision_term/README.md)

같은 터미널에서 카메라 live를 실행합니다. `config.json`의 장치 기본값은
CPU입니다. CUDA 사용 가능 여부를 확인한 Jetson은 별도 설정 복사본에서
`"device": "0"`을 지정하고 `--config`에 그 파일을 넘길 수 있습니다.

```bash
read -rsp '앱에서 사용한 관리자 비밀번호: ' SEAT_ADMIN_PASSWORD; echo
export SEAT_ADMIN_PASSWORD
.venv-linux/bin/python multiview.py live output/library_2d.npz --app-url http://127.0.0.1:5000
```

GUI가 없는 Jetson에서는 2D 영역을 GUI 환경에서 등록한 뒤 같은 영상 설정과
시리얼로 `live --no-display`를 실행할 수 있습니다.

### 두 RealSense의 추적 결과를 앱에 보내기

추적 ID도 보려면 터미널 2에서 `multiview.py` 대신 아래 명령을 실행합니다.
프로젝트 루트에서 이 명령을 실행하고 Flask와 같은 관리자 비밀번호와 두 시리얼을 입력합니다.

```bash
read -rsp '앱에서 사용한 관리자 비밀번호: ' SEAT_ADMIN_PASSWORD
echo
export SEAT_ADMIN_PASSWORD
read -rp '첫 번째 RealSense 시리얼: ' CAM1
read -rp '두 번째 RealSense 시리얼: ' CAM2
cd computer_vision_term
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 ../.venv-linux/bin/python main.py \
  --input-type realsense --track-owners --serials "$CAM1" "$CAM2" \
  --setup-seats 7 --save-seat-rois "output/roi_$(date +%Y%m%d_%H%M%S)" \
  --app-url http://127.0.0.1:5000
```

`f`로 화면을 고정한 뒤 양쪽 화면에서 같은 자리의 아랫몸통 영역과 책상 상판을
등록합니다. **Start tracking**을 누르면 앱 7번에 착석과 짐 관측이 전송됩니다.
추적 ID가 남아 있어도 사람이 자리에서 떠나고 짐만 남으면 착석 해제를 보냅니다.
체커보드 보정 파일 없이 실행할 수 있으며 프레임 로그의 `app_seat_fusion`에서
좌석 판정을 확인할 수 있습니다.

**터미널 3에서 프로젝트 루트로 이동해 먼저 dry-run을 실행합니다.**

```bash
.venv-linux/bin/python -m seat_led.jetson_led watch --config seat_led/config.local.json --dry-run
```

대상을 매핑한 좌석에 예약 없이 앉아 `STATE`와 `SEND_DRY_RUN ... desired=ON`을
확인합니다. 사람이 떠나 상태가 안정되면 OFF가 나옵니다. 빈 상태에서 학생으로
로그인해 예약하고 다시 착석하면 `STATE ... occupied=true reserved=true desired=OFF`
가 표시됩니다. 이미 OFF라면 같은 명령은 반복하지 않습니다. 예약 중 착석한 채
반납해서 `reserved=false`가 되면 ON으로 바뀝니다.

**dry-run을 Ctrl+C로 종료한 다음 실물 BLE 제어를 시작합니다.**

```bash
.venv-linux/bin/python -m seat_led.jetson_led watch --config seat_led/config.local.json
```

SSE가 끊기면 최신 스냅샷을 다시 받을 때까지 새 명령을 보류합니다. BLE가
다시 연결되면 해당 ESP32에 매핑된 링을 최신 앱 상태로 맞춥니다. 다른 장치나
매핑에 없는 링은 제어 대상에서 제외됩니다. 펌웨어는 연결이 끊겨도 마지막
링 상태를 유지하고, 재부팅하면 전체를 끕니다. `SEND_OK`는 ESP32가 명령을
받아 적용했다고 응답했다는 뜻입니다.

### 카메라나 ESP32 없이 앱과 dry-run 시험

앱을 먼저 켜고 프로젝트 루트에서 예시 설정을 그대로 쓸 수 있습니다.

```bash
.venv-linux/bin/python -m seat_led.jetson_led watch --config seat_led/config.example.json --dry-run
```

앱 `/demo`에서 시연 모드를 사용해 7번 좌석의 상태를 바꾸거나, 카메라 API 모드에서
터미널 2의 `live` 대신 아래 명령으로 기존 모의 영상 흐름을 실행합니다.

```bash
# computer_vision_term 폴더에서, 앱 관리자 비밀번호가 설정된 터미널
.venv-linux/bin/python multiview.py demo --seat 7 --app-url http://127.0.0.1:5000
```

### BLE 명령 규격

| 용도 | UUID | 형식 |
| --- | --- | --- |
| 서비스 | `ac1b0d10-1412-4b80-a91f-9c044b6b3d10` | 스캔 필터 |
| 명령 특성 | `ac1b0d11-1412-4b80-a91f-9c044b6b3d10` | Write with response, `[요청 번호, 링 번호, 상태]` |
| 상태 특성 | `ac1b0d12-1412-4b80-a91f-9c044b6b3d10` | Read, `[결과, 요청 번호, 링 번호, 상태]` |

모든 필드는 부호 없는 1바이트입니다. 링 번호는 1~12, 상태는 0(OFF) 또는 1(ON),
결과는 0(적용), 1(거부), 2(아직 명령 없음)입니다. 잘못된 번호·상태·길이는 LED
버퍼를 변경하지 않습니다.

### 모의 검증 명령

Flask와 비전 의존성이 설치된 Python으로 프로젝트 루트에서 실행합니다.

```bash
python -m unittest discover -s seat_led/tests -v
```

테스트는 임시 Flask DB와 로컬 HTTP 서버에서 학생 일반 예약과 반납, 두 링의
독립 제어, 기존 `multiview.py demo`에서 LED dry-run까지의 흐름을 확인합니다.
실물에서는 단독 링의 픽셀 개수·색 순서, Jetson에서의 BLE 스캔과 응답, 링 1·2의
독립 점등, RealSense 두 대의 실제 RGB와 좌석 영역을 확인합니다.
