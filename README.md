# Scent Blend

좋아하는 향수 두 개를 고르면, 두 향수를 VAE 잠재공간의 확률 구름으로 바꾸고, 두 구름이 겹치는 영역에 가장 가까운 향수 5개를 추천하는 웹 앱입니다.

- 중간 진행 보고서: `docs/progress_report.md`
- 제품 명세서: `docs/scent_blend_proposal_KR.txt`, `docs/scent_blend_proposal_EN.txt`
- 앱 화면 캡쳐: `results/screenshots/`
- 실험 결과: `results/evaluation.json`, `results/figures/`

## 폴더 구조

```
data/parfumo.csv            원천 데이터 (Parfumo, TidyTuesday 2024-12-10)
data/processed/             전처리 결과 (X.npy는 용량 때문에 zip에서 제외 → preprocess.py로 재생성)
ml/preprocess.py            노트 정규화, 어휘집(493종), 3채널 멀티-핫 입력(1,479차원)
ml/train_vae.py             Keras VAE 학습 (β 어닐링), 잠재 평균·로그분산 저장
ml/blend.py                 가우시안 곱 겹침, 바타차리야 겹침 점수, KL 순위, MMR
ml/evaluate.py              어코드 기반 오프라인 평가 (베이스라인, β, 잠재 차원 비교)
ml/precompute.py            앱용 사전계산 (PCA 3D 좌표, 구름 색, 표시 이름)
ml/figures.py               보고서 그림, 노트 최근접 확인
models/                     encoder.keras, decoder.keras, app/ (서버가 읽는 파일), latent_*/train_result.json
server/app.py               FastAPI 백엔드 (+ web/dist 정적 서빙)
web/                        React + Three.js 프론트엔드 (빌드 결과 web/dist 포함)
tests/test_blend.py         단위 테스트 (pytest)
tools/capture.py            Playwright로 앱 화면 캡쳐
```

## 실행

```bash
pip install -r requirements.txt

# 1) 데이터·모델 (models/app이 이미 있으면 서버 실행만 해도 됨)
python ml/preprocess.py
python ml/train_vae.py --beta 0.25 --tag _b025 --save_main            # 본 모델 (16차원, 약 3분 / CPU)
python ml/train_vae.py --dims 2 3 8 32 --epochs 30 --beta 0.25 --tag _b025      # 잠재 차원 비교 (선택)
python ml/train_vae.py --dims 16 --epochs 30 --beta 0.25 --tag _b025_e30        # 비교용 16차원 (선택)
python ml/train_vae.py --beta 1.0                                      # β=1 비교 (선택)
python ml/evaluate.py
python ml/precompute.py
python ml/figures.py

# 2) 프론트엔드 빌드 (web/dist가 이미 포함되어 있으면 생략 가능)
cd web && npm install && npm run build && cd ..

# 3) 서버
uvicorn server.app:app --port 8000
# 브라우저에서 http://localhost:8000

# 테스트
python -m pytest -q tests
```

개발 모드: `uvicorn server.app:app --port 8000` 실행 후 `cd web && npm run dev` (Vite가 /api를 8000번으로 프록시).

## 데이터 출처

Parfumo 커뮤니티 데이터 (TidyTuesday 2024-12-10). 교육 목적 사용. 상업적 이용 시 별도 라이선스 검토 필요.
