# 두 카메라 보정과 좌석 등록

열람실 앞뒤의 카메라가 같은 좌석을 가리키도록 두 단계로 설정합니다. 체커보드로 **카메라 2에서 카메라 1로 가는 3D 변환**을 구합니다. 이어서 각 책상의 번호와 영역을 영상에 등록합니다. 실시간 관측에서 한쪽이 가려져도 같은 좌석 번호에 반대편 관측을 합칠 수 있습니다.

## 1. 카메라 설치와 보드 준비

두 카메라를 최종 위치에 고정하고 두 영상에 같은 인쇄면 전체가 보이는 곳에 보드를 놓습니다. 한 모서리 여백에 표시를 해두면 반대편 영상에서도 첫 코너를 구별하기 쉽습니다. 내부 교차점 수를 세고 여러 칸의 길이를 자로 잰 뒤 칸 수로 나눠 한 칸의 크기를 mm로 구합니다.

아래는 Ubuntu PC에서 비전 환경을 활성화한 뒤 프로젝트 루트에서 시작하는 예입니다. 처음에는 아래 결과 폴더를 사용합니다. 재촬영할 때는 `run_dir`을 새 폴더명으로 바꾸고, 보정부터 등록까지 같은 터미널에서 실행합니다. 아래 시리얼과 좌석 번호는 현장 값으로 바꿀 수 있습니다. [실행 환경](README.md)

```bash
cd vision
run_dir=output/reading_room
cam1=948522070995
cam2=148522071908
mkdir -p "$run_dir"
python main.py --list-cameras
```

## 2. 스테레오 보정

다음 명령은 동아리방 실험에서 사용한 **내부 코너 15×8, 한 칸 35.5 mm** 보드의 예입니다. 다른 보드는 실측값을 넣습니다. A4에서 시작하려면 `python stereo_board.py pattern output/board.pdf --inner 9 6 --square-mm 25`로 출력물을 만들고, 인쇄 후 확인한 규격을 촬영 명령에도 사용합니다.

```bash
python stereo_board.py capture "$run_dir/stereo.json" \
  --serials "$cam1" "$cam2" --inner 15 8 --square-mm 35.5 --pairs 20
```

1. 보드를 정지시키고 **F**를 누릅니다. 두 영상의 A와 B가 각각 같은 실제 교차점을 가리키는지 확인합니다. 순서가 뒤집힌 영상은 **1** 또는 **2**로 바로잡고 **Enter**로 채택합니다.
2. 카메라는 고정한 채 보드 위치, 거리, 기울기를 바꿔 약 20쌍을 모읍니다. **G**로 계산하고 쌍별 재투영 오차를 확인한 뒤 **S**로 저장합니다. 공장 내부 파라미터를 고정하고 추정한 회전과 이동은 `P_cam1 = R_2to1 @ P_cam2 + t_2to1_m` 형태로 저장됩니다.

두 RGB 프레임의 호스트 도착 시각 차이가 80 ms 이내인 쌍을 사용합니다. 계산에서는 쌍별 재투영 RMS가 2 px를 넘는 쌍을 오차가 큰 순서로 제외합니다. 최소 6쌍과 전체의 70%를 유지할 수 없으면 보드를 다시 촬영합니다.

## 3. 독립 자세에서 오차 확인

```bash
python stereo_board.py validate "$run_dir/stereo.json" --csv "$run_dir/validation.csv"
```

보정에 사용하지 않은 자세에서 **F → A/B 확인 → Enter**를 반복하고 **Q**로 마칩니다. 실제 좌석이 보이는 거리에서 두 카메라가 같은 코너에 대해 얼마나 다른 3D 위치를 내는지 확인합니다.

검증 CSV에는 두 카메라의 측정 시각, 유효 Depth 표본 수, 공통 XYZ, 축별
오차(cam2 측정 − cam1 측정), 3D 거리 오차, 보드 기울기, 별도 자세의
재투영 오차가 남습니다. 콘솔에는 유효점 수와 평균·최대·RMSE가 표시되고
유효점이 있으면 거리·기울기별 오차 그래프 PNG가 생성됩니다. 점 깊이는
정렬된 컬러 좌표의 5×5 패치에서 최소 5개 유효 표본의 중앙값으로 구합니다.
Depth 홀은 결측으로 남깁니다. 두 측정의 일치도를 실제 절대 위치에 대한
정확도로 해석하지 않습니다.

## 4. 좌석 영역을 반대편 영상에 투영

보드를 치우고 빈 책상과 의자를 그대로 둡니다. 같은 시리얼 순서와 같은 구도로, 이번에 검증한 JSON을 지정합니다. 아래 22~27번은 등록할 앱 좌석 번호의 예입니다.

```bash
python multiview.py register-seats "$run_dir/seats.npz" \
  --serials "$cam1" "$cam2" --seats 22 23 24 25 26 27 \
  --stereo "$run_dir/stereo.json" --auto-project
```

1. **F**를 눌러 두 카메라에서 빈 좌석의 RGB와 Depth를 15쌍 수집합니다.
2. 카메라 1에서 책상 꼭짓점 네 개를 둘레 순서로 클릭하고 **Enter**를 누릅니다. 이어서 의자와 착석한 사람의 몸통이 들어갈 영역을 드래그하고 **Enter**를 누릅니다.
3. 확인 화면에서 카메라 2의 노란 책상 윤곽과 파란 착석 영역이 해당 좌석에 맞는지 봅니다. **Enter**로 채택하거나 **R**로 그 좌석을 다시 지정합니다. **F**는 기준 영상부터 다시 촬영하고, **Q**는 저장 전 종료합니다.

책상 영역은 카메라 1의 유효 Depth로 상판 평면을 추정하고, 각 꼭짓점의 광선과 평면이 만나는 3D 점을 카메라 2로 투영합니다. 평면 RMSE는 상판 깊이 표본이 그 평면에 얼마나 잘 맞는지 나타냅니다.

착석 영역은 의자와 사람을 함께 포함하므로 높이와 깊이가 달라집니다. 사각형 안에서 측정한 깊이의 10~90백분위 범위를 반대편 영상에 투영해 영역을 추정합니다. 저장 전에는 의자의 위치를, 실시간 시험에서는 앉은 사람의 몸통이 들어오는지 확인합니다.

## 5. 실시간 관측

```bash
python main.py --track-owners --registered-seat-map "$run_dir/seats.npz"
```

두 시점의 좌석 번호와 투영된 책상·착석 영역을 읽어 수동 등록과 같은 YOLO·OSNet 사람 추적 및 소지품 연결을 실행합니다. 보정은 등록 때 사용하며, 공통 3D 좌표로도 추적하려면 실행할 때 같은 `--stereo "$run_dir/stereo.json"`을 추가합니다. 각 좌석에 한 번씩 앉아 해당 좌석 번호의 관측이 바뀌는지 확인합니다. 앱 전송 시 같은 명령에 `--app-url http://127.0.0.1:5000`을 추가합니다. [앱 인증과 LED 연결](../seat_led/README.md)

**Jetson**에서는 같은 `vision/` 폴더와 출력 경로에서 아래와 같이 실행합니다. 실행기는 Jetson 가상환경과 `config.jetson.json`을 선택합니다. 위에서 설정한 `run_dir`, `cam1`, `cam2`를 사용합니다.

```bash
./run_jetson.sh board capture "$run_dir/stereo.json" --serials "$cam1" "$cam2" --inner 15 8 --square-mm 35.5 --pairs 20
./run_jetson.sh board validate "$run_dir/stereo.json" --csv "$run_dir/validation.csv"
./run_jetson.sh multiview register-seats "$run_dir/seats.npz" --serials "$cam1" "$cam2" --seats 22 23 24 25 26 27 --stereo "$run_dir/stereo.json" --auto-project
./run_jetson.sh main --track-owners --registered-seat-map "$run_dir/seats.npz"
```

## 두 영상에서 좌석을 직접 등록하는 경우

두 영상에 같은 상판 꼭짓점 A·B·C·D와 착석 영역을 각각 지정할 수도 있습니다. 보정 파일을 제공하면 에피폴라 기하로 수동 대응점의 일관성을 검사합니다. 보정 없이 2D 좌석 등록만 시험하려면 `--stereo` 인수를 생략합니다. 이때 두 영상은 입력한 좌석 번호로 연결됩니다.

```bash
python multiview.py register-seats "$run_dir/seats_manual.npz" \
  --serials "$cam1" "$cam2" --seats 22 23 24 25 26 27 --stereo "$run_dir/stereo.json"
```

## 동아리방 측정 결과

2026년 12월 2일 설치에서 얻은 보정행렬과 독립 검증 요약을 보관합니다. 카메라 위치나 각도가 바뀐 열람실에서는 그 설치의 보정값과 좌석 영역을 새로 구합니다. [보정행렬](calibration_results/club_room_2026-12-02/stereo.json) · [검증 오차 요약](calibration_results/club_room_2026-12-02/validation_summary.json)

| 검증 회차 | 카메라 2 깊이 보정 | 유효점 / 전체 | 평균 3D 차이 | RMSE | 최대 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 첫 측정 | 0 mm | 312 / 360 | 110.63 mm | 112.25 mm | 160.98 mm |
| 재측정 | 0 mm | 624 / 720 | 146.14 mm | 205.64 mm | 803.03 mm |
| 깊이 보정 적용 | +107 mm | 584 / 600 | 29.94 mm | 31.71 mm | 60.48 mm |

세 행은 서로 다른 촬영에서 얻은 값입니다. `config.jetson.json`은 시리얼 `148522071908`의 유효 깊이에만 0.107 m를 더합니다. 이 값은 동아리방에서 측정한 두 카메라의 상대 차이로 정했습니다. 새 설치에서는 깊이 설정을 확인하고 독립 자세에서 다시 측정합니다. RGB-D 기준점으로 변환을 구한 경우에는 깊이 보정량이 달라지면 변환도 다시 구합니다.

## 체커보드 대신 RGB-D 기준점으로 보정

두 영상에 보이는 정지 마커의 3D 대응점으로 회전·이동을 구하는 방법입니다. 평균을 뺀 3D 좌표에 SVD 기반 Kabsch 알고리즘을 적용합니다. 출력 JSON은 위 좌석 등록과 같은 형식이며, 오차는 계산에 쓰지 않은 다른 마커로 검증합니다. Jetson에서는 아래의 `python stereo_points.py` 대신 `./run_jetson.sh points`를 사용합니다.

**현장 준비**

- 카메라 두 대와 책상을 고정합니다. 다른 카메라 실행 프로그램은 먼저 종료합니다.
- 책상 안쪽에 작고 무광인 테이프를 붙이고 선택할 중심점을 표시합니다.
  계산용 1~4번과 별도 검증용 5~7번을 준비합니다. 모든 점이 두 카메라에 보여야 합니다.
- 점을 책상 전체에 두 방향으로 넓게 분산합니다. 일직선이나 한쪽 구석에 몰지 않습니다.
  검증 점도 가능하면 삼각형처럼 분산하고 계산 점에서 최소 2cm 떨어뜨립니다. 검증에서는 점이 일직선이거나 분산 범위가 작아도 오차를 계산하지만, 그 결과가 확인하는 공간 범위는 좁습니다.
  번호를 화면상 순서가 아니라 같은 실제 마커의 번호로 맞춥니다.
- 책상 모서리, 유리/반사 부분, 손이 가린 위치는 피합니다. 움직이는 대상은 이 방식에 쓰지 않습니다.

프로젝트의 `vision/` 폴더에서 같은 터미널을 사용합니다. 체커보드 방식과 구별해 측정 결과를 저장합니다.

```bash
TABLE_CAL_DIR="output/table_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$TABLE_CAL_DIR"

python stereo_points.py capture "$TABLE_CAL_DIR/stereo.json" \
  --serials 948522070995 148522071908 --points 4
```

1. 두 화면에서 마커가 보이고 카메라가 안정되면 **F**를 누릅니다. 새 프레임 15쌍의 Depth를 수집합니다.
2. 안내에 따라 **왼쪽 1번 → 오른쪽 같은 1번 → 왼쪽 2번 → 오른쪽 같은 2번** 순으로 4번까지 클릭합니다.
3. **Enter**로 측정·계산합니다. **R**은 선택 초기화, **C**는 취소 후 새로 촬영, **Q**는 종료입니다.
4. 터미널에 점별 대응으로 계산한 회전·이동과 fit RMSE/최대 오차가 나옵니다.
   잘못 선택했으면 **F**로 다시 시작합니다. **S**를 눌러 저장합니다.
5. 저장 성공은 독립 검증 성공을 의미하지 않습니다. 카메라와 테이블을 움직이지 않고 다음 단계를 수행합니다.

```bash
python stereo_points.py validate "$TABLE_CAL_DIR/stereo.json" \
  --csv "$TABLE_CAL_DIR/validation.csv" --points 3 --first-label 5
```

**F → 왼쪽 5번/오른쪽 5번 → 6번/6번 → 7번/7번 → Enter**로 검증합니다.
저장된 변환을 다시 맞추지 않고 적용해서 평균·최대·RMSE 오차를 mm 단위로 출력하고,
선택 픽셀·원래 3D 위치·축별 오차·Depth 유효 표본 수를 CSV에 저장한 뒤 종료합니다.
계산 때 쓴 점 근처를 다시 선택하면 거부합니다. 다른 위치의 새 검증점을 사용하세요.
검증을 반복하려면 새 CSV 파일명을 지정합니다.

계산/검증용 점을 모두 선택하고 Enter를 누르면 성공 여부와 관계없이, 계산 전에 `stereo.capture-*.npz` 또는 `stereo.validate-*.npz` 진단 자료를 저장합니다. 원본 RGB, 여러 프레임의 정렬 Depth, 클릭 좌표, 3D 좌표와 카메라 설정이 포함됩니다. 같은 이름의 PNG에는 선택점 번호를 표시합니다. 파일은 현재 출력 폴더에만 저장하며 기존 파일을 덮어쓰지 않습니다. 실패 시 `Diagnostic capture saved:` 경로로 원본을 분석할 수 있습니다. 점 사이 거리의 카메라별 차이도 터미널에 출력합니다.

기본 `--max-error-mm 30`은 최대 대응 오차를 보는 초기 진단 기준이며 절대 정확도 보장이 아닙니다.
캘리브레이션 계산에서 이를 초과하면 저장을 막고, 검증에서 초과하면 CSV는 남기고 종료 코드 2를 반환합니다.
Depth는 각 점의 5×5 패치와 여러 프레임의 중앙값을 우선 사용하고, 실패하면 중심 3×3 패치를 같은 30mm 기준으로 검사합니다. 3×3에서도 클릭 중심의 유효 Depth·변동·주변과의 일치도를 확인합니다. 사용한 패치 크기는 화면·터미널·저장 데이터에 남습니다. 유효 Depth 부족,
깊이 혼합/변동과 중복 점을 거부합니다. 변환을 계산하는 단계에서는 좁거나 일직선인 배치도 거부하며, 저장된 변환을 평가하는 검증 단계에는 이 배치 제한을 적용하지 않습니다. 잘못된 대응점을 임의로 제외하지 않습니다.
`Depth varies too much`가 뜨면 해당 클릭을 채택하지 않습니다. 메시지에 카메라·점 번호, 패치 전체 depth 차이(spread), 프레임 사이 변화(frame drift)를 mm로 표시합니다. 기준 30mm는 그대로 유지합니다. `Enter`를 반복해도 고정된 데이터는 바뀌지 않으므로 손을 치우고 `C → F`로 새로 촬영하세요. 테이블 테두리에서 충분히 안쪽의 무광 표식을 선택하세요.
평면 위 검증 결과만으로 다른 거리·높이의 정확도를 보장하지 않습니다. 필요하면 별도 높이에서도 검증하세요.

## 객체 좌표 출력

```bash
python main.py --serials "$cam1" "$cam2" --stereo "$run_dir/stereo.json" --jsonl "$run_dir/objects_common.jsonl"
```

객체별 `position_3d_m`은 원래 카메라의 RGB 광학 좌표, `position_common_m`은
1번 RGB 광학 좌표입니다. 유효 Depth가 부족하면 좌표는 null입니다. 함께
기록되는 검출 신뢰도·유효 Depth 픽셀 수·시리얼·시각을 추적 모듈에 전달합니다.
좌석 등록에서는 각 A/B/C/D의 양방향 에피폴라 선 거리 중 큰 값이 5 px를
넘으면 대응점을 다시 선택합니다. 같은 선 위의 다른 점도 통과할 수 있어
물리적인 A/B/C/D 순서를 직접 확인해야 합니다. 카메라가 이동하면 새로
보정해야 하고, 시리얼·RGB 스트림 설정이 바뀌면 저장한 설정과 대조합니다.

`stereo_geometry.load_calibration(path)`로 결과를 읽은 뒤
`cal.get_camera_intrinsics(serial)`, `cal.pixel_to_3d(serial, (u,v), depth_m, timestamp)`,
`cal.transform_to_common_frame(serial, xyz_m)`를 호출할 수 있습니다.
`pixel_to_3d`는 유효 여부·시각·공통 XYZ를 반환하며 입력 Depth는 해당 RGB
픽셀에 정렬된 광학축 깊이(m)입니다. 표준 Brown 모델은 OpenCV로, 계수가 있는
inverse Brown 모델은 RealSense SDK 역투영으로 처리합니다. 변환을 지원하지
않는 모델은 이름과 함께 오류를 냅니다. [OpenCV 보정·3D 복원](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [RealSense 좌표계와 역투영](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)
