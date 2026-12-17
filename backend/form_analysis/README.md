# form_analysis — Step C: フォーム類似度解析・時系列比較

補正済み 3D 骨格（Step A: `skeleton_correction` → Step B: 平滑化）を入力に、
自分の過去のスイングから作った基準（テンプレート）と比べて
「どのフェーズで・どの部位の形がズレたか」「どこでスピードが落ちたか」を出す。

## パイプライン

```
骨格 JSON ─ preprocess ─────────────────────────────── features ──── phases ───── scoring ─→ 結果 JSON
           Step A: 補間・腰原点・体幹長正規化             C1 角度・高さ   C2 キーフレーム  C3 区切り付き DTW
                   + SkeletonRefiner で z 補正            ・角速度など    で区間に分割      C4 z 値・テンポ・
           Step B: スパイク除去 → 30fps → Savitzky-Golay                                    速度ピーク比
           利き手: 左利きは左右反転して右利きに揃える
```

| ファイル | 役割 |
|---|---|
| `preprocess.py` | JSON（データセット形式 / `bone_track.py` 形式）の読み込み、Step A・B、利き手の正規化 |
| `features.py` | shape 特徴 14 個（肘・脇・膝・股関節の角度、手首の高さ・位置、体幹の傾き、肩と骨盤のひねり差）と speed 特徴 6 個（膝の伸展、骨盤・体幹の回転、上腕・前腕の角速度、手首速度） |
| `phases.py` | 種目ごとのキーフレーム検出。フォア/バック: 動き出し→テイクバック頂点→インパクト→フィニッシュ。サーブ: 動き出し→トロフィー→ラケットダウン→インパクト→フィニッシュ |
| `alignment.py` | 帯域制約付き DTW、キーフレームで区切った DTW、DBA（DTW で揃えながら平均） |
| `scoring.py` | テンプレートとの比較。フェーズ×部位のスコア、ズレの大きい項目、テンポ、速度ピーク比、運動連鎖（参考値） |
| `templates.py` | テンプレートの作成（外れ値除外・クラスタリング・ランキング・DBA）と保存 |
| `analyzer.py` | `FormAnalyzer`（推論クラス） |
| `api.py` | FastAPI ルーター（`POST /analyze`, `GET /templates`） |
| `build_templates.py` | データセット → テンプレート |
| `evaluate.py` | 1 本抜き検証・種目の判別・人工的な崩しの検出テスト |

## 別のプロジェクトで使う（パッケージとしてインストール）

`form_analysis` と、前処理・補正モデルに使う `skeleton_correction` をまとめて `tennis-form-analysis` としてインストールできる。
テンプレート（`templates/*.json`）と、テンプレート作成に使った補正モデル（`templates/refiner.pt`）も同梱している。

```bash
# CPU だけの環境では先に: pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "tennis-form-analysis[api] @ git+https://github.com/Akutsu-Mitsunori/tennis-motion-analysis-backend"
# requirements.txt に書く場合も同じ 1 行。ローカルの clone からなら: pip install -e "/path/to/repo[api]"
```

```python
from form_analysis import FormAnalyzer
analyzer = FormAnalyzer.from_dir()      # 同梱のテンプレート + 補正モデル
result = analyzer.analyze(pose_json, motion="forehand", view="side_right", handedness="right")

# FastAPI に組み込む（extra の [api] が必要）
from form_analysis.api import router as form_router
app.include_router(form_router, prefix="/form")   # POST /form/analyze, GET /form/templates
```

自分のデータでテンプレートを作る場合（補正モデルは同梱のものを使い、出力フォルダにコピーされる）:

```bash
form-analysis-build --data-dir my_pose_json/ --out-dir my_templates/
```

| 環境変数 | 意味 | 既定 |
|---|---|---|
| `FORM_ANALYSIS_TEMPLATE_DIR` | `FormAnalyzer.from_dir()` と API が読むテンプレートのフォルダ | 同梱の `form_analysis/templates/` |
| `FORM_ANALYSIS_REFINER_CKPT` | Step A の補正モデル (.pt) | テンプレートと同じフォルダの `refiner.pt` |

テンプレートと補正モデルは組で使うこと。補正モデルが見つからないと補正なしで解析し、`warnings` に警告が入る（スコアは大きく下がる）。

## 使い方（このリポジトリ内で開発するとき）

```bash
pip install -r skeleton_correction/requirements.txt      # numpy / scipy / torch
python skeleton_correction/train_prototype.py             # Step A の補正モデル（約 40 秒）
python -m form_analysis.build_templates                   # テンプレート作成（約 3 秒）
python -m form_analysis.evaluate                          # 検証（約 45 秒）
```

```python
from form_analysis import FormAnalyzer
analyzer = FormAnalyzer.from_dir()                        # 起動時に 1 回
result = analyzer.analyze(pose_json, motion="forehand", view="side_right", handedness="left")
```

FastAPI: `app.include_router(form_analysis.api.router, prefix="/form")`

## 設計上の判断

- **手法**: データが 42 本（1 人）なので、深層学習による埋め込みではなく「特徴量 + 区切り付き DTW + テンプレートのばらつきで割った z 値」にした。
  データを追加しても再学習は不要で、`build_templates` を再実行するだけ。結果は部位とフェーズの単位で説明できる。
  データが数百本を超えたら、1D-CNN による埋め込みを全体スコアに併用する余地がある。
- **形と速さを分けて比べる**: DTW で時間を揃えるとスピードの低下も吸収されて消えるので、速度は揃える前の実時間でピーク値を比べる。
- **ベストを決めずに基準を作る**: `typical`＝外れ値以外の全クリップの平均（普段の自分）。`best`＝「代表性 0.4 + 手首速度 0.4 + 運動連鎖 0.2」の総合評価で上位半分の平均。
- **視点別テンプレート**: 単眼 3D では、Step A で補正しても**特徴量の分散の 5〜9 割が撮影視点の違いで説明された**。
  クラスタリングの結果もフォームの型ではなく視点で分かれた。そこで視点ごとにテンプレートを作り、入力と同じ視点のものと比べる。
  視点別のばらつきは 4〜6 本からの推定で不安定なので、全視点から推定した値へ縮小推定している。
- **利き手**: 左利きは左右反転して右利きの基準と比べる。利き手側の手首が体に隠れる視点では自動判定が当てにならない
  （データセットでは右利きの 4 本が左と出た）ので、ユーザープロフィールで `handedness` を指定する。
  自動判定は左右の差が大きいときだけ確定し、それ以外は右利き扱いにして警告を返す。
- **新しい種目**: `phases.MOTION_CONFIG` に `backhand` / `backhand_one_hand` / `backhand_two_hand` を登録済み（区切り方はフォアと同じ）。
  JSON の `"motion"` にこの名前を入れてデータを追加し、`build_templates` を再実行すれば使える。

## 検証結果（`python -m form_analysis.evaluate`, 2026-12-16 時点のデータ）

| | フォア (23本) | サーブ (17本) |
|---|---|---|
| 1 本抜き検証: 同じ視点のテンプレートでの平均点 | 85.3（最低 39.2 = forehand_012、手首が隠れて追跡が不安定） | 89.8（最低 79.4） |
| 別の種目のテンプレートで採点したときの平均点 | 34.7 | 15.9 |
| 誤った指摘（普段のスイング 1 本あたり）: 形 / 速度 | 1.2 / 0.6 | 2.2 / 1.8 |
| 30% 遅く振ったスイング: 手首速度の低下を検出 / テンポの変化を検出 | 12/23 / 7/23 | 11/17 / 17/17 |
| メインのフェーズで肘を 30° 曲げたとき: 検出 / 測定された差 | 19/23 / 28.5° | 6/17 / 33.4° |

わかっている限界:
- 肘の角度は、普段のスイングどうしでも 1 標準偏差で 11〜13° 揺れる（単眼 3D の測定誤差を含む）。
  サーブの加速局面は肘が急に伸びる区間で、肘の変化の一部を DTW がタイミングのズレとして吸収してしまうため、30° の変化の検出率が低い。
- フォアのフォワードスイングは 0.27±0.15 秒と区切り位置のばらつきが大きく、テンポ（区間の長さ）の判定は弱い。スイングの遅れは速度の比で見るほうが確実。
- 運動連鎖（骨盤→体幹→上腕→前腕→手首の速度ピークの順序）は、普段のフォアの 3 割で「崩れ」と判定されるほどノイズが大きい。そのため `kinetic_chain` として値を返すだけで、指摘（`flags`）には入れていない。
- テンプレートは Step A の補正モデル（`skeleton_correction/outputs/best.pt`）を通したデータで作っている。モデルを再学習したらテンプレートも作り直すこと（`build_templates` が使ったモデルを `templates/refiner.pt` にコピーする）。

## 出力（抜粋）

```json
{
  "overall_similarity": 95.2,          // 0-100。rms_z=1 → 88, 2 → 61, 3 → 32
  "typicality_percentile": 66.7,       // 基準に使ったスイングの何 % より基準に近いか
  "speed_index": 0.97,                 // 速度ピークの比（幾何平均）。1 = 普段どおり
  "worst_phase": "follow_through",
  "phases": [{"name": "forward_swing", "similarity": 95.0, "query_frames": [27, 35],
              "joints": [{"group": "trunk", "score": 90.8, "rms_z": 0.88}, ...],
              "deviations": [{"feature": "trunk_lean", "mean_diff": 3.3, "unit": "deg", "z": 1.04}, ...],
              "tempo": {"duration_s": 0.267, "template_s": 0.272, "ratio": 0.98},
              "speeds": [{"feature": "wrist_speed", "peak": 7.4, "template_peak": 7.5, "ratio": 0.99}, ...]}],
  "kinetic_chain": {"segments": [...], "order_ok": false},
  "flags": [...],                      // 指摘（重い順）
  "summary": ["総合類似度 95 点（基準に使ったスイングの 67% より基準に近い）。", "目立った崩れはありません。"],
  "warnings": [], "elapsed_ms": 14.8
}
```
