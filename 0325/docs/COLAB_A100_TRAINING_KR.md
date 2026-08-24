# Colab A100 V8 학습

## 목적

현재 로컬 V8 frontal2d 학습을 Google Colab A100으로 옮긴다.

- 현재 작업 트리의 코드를 그대로 스냅샷으로 사용한다.
- HDTF의 145만 개 ROI JPEG를 Drive에서 직접 읽지 않는다.
- 데이터를 tar shard로 Drive에 저장한 뒤 Colab 로컬 SSD에 해제한다.
- clip 단위 `geometry81.npy`, `pose6.npy`, `mouth_projection63.npy`를 사용한다.
- Drive의 `checkpoint_last.pth`가 있으면 자동으로 재개한다.

## 1. 로컬 번들 생성

로컬 학습이 checkpoint를 저장하는 순간과 겹치지 않도록 epoch 종료 직후 실행하는
것이 가장 안전하다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim

.\0325\scripts\prepare_colab_v8_bundle.ps1
```

기본 출력:

```text
C:\LipSyncAnim_ColabBundle\v8_frontal2d_v2
```

데이터 tar는 이미 압축된 JPEG와 float NPY가 대부분이므로 무압축 2 GiB shard로
만든다. gzip 압축보다 생성 및 해제가 빠르고 용량 이득도 거의 없다.

## 2. Google Drive 업로드

로컬 출력 폴더 전체를 다음 Drive 위치에 업로드한다.

```text
MyDrive/LipSyncAnimColab/v8_frontal2d_v2
```

`bundle_manifest.json`, `lipsyncanim_v8_code.tar.gz`, 모든
`hdtf_v8_data_*.tar`가 함께 있어야 한다.

### Colab 직접 업로드 방식

현재 notebook의 기본 모드는 Drive dataset이 아니라 Colab 직접 업로드다.

먼저 2 GiB가 넘는 tar를 브라우저 업로드용 part로 분할한다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\split_colab_bundle_for_upload.ps1
```

그다음 다음 순서로 진행한다.

1. notebook의 GPU 확인 cell까지 실행한다.
2. Colab 왼쪽 `Files` 패널에서 업로드를 선택한다.
3. 아래 ColabUpload 폴더의 파일을 모두 `/content`에 업로드한다.
4. 다음 bundle 해제 cell을 실행한다.

업로드할 로컬 폴더:

```text
C:\LipSyncAnim_ColabUpload\v8_frontal2d_v2
```

큰 archive는 1.5 GiB 이하 part로 나뉜다. notebook은 part를 디스크에 다시
결합하지 않고 tar의 표준 입력으로 연결해 바로 해제한다. 직접 업로드한 part는
압축 해제가 모두 성공한 뒤 `/content`에서 자동 삭제된다. 학습 checkpoint만
Drive에 보존한다. Colab 런타임이 bundle 해제 전에 종료되면 직접 업로드를
처음부터 다시 해야 한다.

### Colab 직접 업로드 방식

현재 notebook의 기본 모드는 Drive dataset이 아니라 Colab 직접 업로드다.

먼저 2 GiB가 넘는 tar를 브라우저 업로드용 part로 분할한다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\split_colab_bundle_for_upload.ps1
```

그다음 다음 순서로 진행한다.

1. notebook의 GPU 확인 cell까지 실행한다.
2. Colab 왼쪽 `Files` 패널에서 업로드를 선택한다.
3. 아래 ColabUpload 폴더의 파일을 모두 `/content`에 업로드한다.
4. 다음 bundle 해제 cell을 실행한다.

업로드할 로컬 폴더:

```text
C:\LipSyncAnim_ColabUpload\v8_frontal2d_v2
```

큰 archive는 1.5 GiB 이하 part로 나뉜다. notebook은 part를 디스크에 다시
결합하지 않고 tar의 표준 입력으로 연결해 바로 해제한다. 직접 업로드한 part는
압축 해제가 모두 성공한 뒤 `/content`에서 자동 삭제된다. 학습 checkpoint만
Drive에 보존한다. Colab 런타임이 bundle 해제 전에 종료되면 직접 업로드를
처음부터 다시 해야 한다.

## 3. Colab 실행

다음 notebook을 Colab에서 연다.

```text
0325/colab/train_v8_frontal2d_a100.ipynb
```

런타임 GPU를 A100으로 선택한 후 위에서 아래로 실행한다. notebook은 다음을
자동으로 수행한다.

1. Drive mount 및 A100 확인
2. tar shard를 `/content` 로컬 SSD에 순차 복사 및 해제
3. 최소 dependency 설치
4. compact V8 dataset smoke test
5. V8 학습 또는 checkpoint 재개

기본 A100 설정:

```text
batch_size=48
num_workers=8
train_samples_per_epoch=40000
val_samples_per_epoch=4000
save_every=5
```

A100 40 GB에서 OOM이 발생하면 `BATCH_SIZE=40`으로 낮춘다. VRAM 여유가
충분하면 56, 64 순서로 올리되, 첫 100 batch의 처리량이 실제로 증가하는지
확인한다.

## 4. 재개 규칙

notebook의 `EPOCHS`는 추가 epoch가 아니라 최종 목표 epoch다.

예를 들어 checkpoint가 epoch 4이고 `EPOCHS=30`이면 epoch 5부터 30까지
수행한다. 재개 checkpoint 우선순위는 다음과 같다.

1. Drive output의 `checkpoint_last.pth`
2. 로컬 번들에 포함된 `checkpoint_local_last.pth`
3. 둘 다 없으면 처음부터 학습

기본 Drive output:

```text
MyDrive/LipSyncAnimColab/runs/v8_frontal2d_v2
```

## 예상 용량

현재 측정값:

| 구성 | 용량 |
|---|---:|
| ROI JPEG | 10.314 GiB |
| wav2vec layer-6 | 8.302 GiB |
| frontal2d compact metadata 전체 | 1.725 GiB |
| speed cache | 0.011 GiB |
| 코드 및 checkpoint | 약 0.2 GiB |

train/val clip만 선택하므로 실제 bundle은 전체 합계보다 조금 작다. Drive와
Colab 로컬 디스크에 각각 최소 25 GiB, 작업 여유를 포함하면 35 GiB 이상을
확보하는 편이 좋다.
