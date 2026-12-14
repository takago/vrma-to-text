# vrma-to-text v0.5.0

VRMAの身体動作を英語で説明する独立したPython CLI・REST APIです．標準では短い説明（M2T），`--detailed` では動作指示の列（M2DT）を生成します．追加学習，外部LLM，FusionVRM，text-to-vrmaの起動は不要です．入力ファイルを外部へ送信しません．

## v0.4.0からの更新

既存のモデルと仮想環境を再利用できます．v0.4.0の配布版をそのまま使っている場合は次のコマンドで更新できます．ソースに手を加えている場合は別ディレクトリに展開して差分を確認してください．

```bash
cd ~/Downloads
unzip -o vrma-to-text-v0.5.0.zip
cd vrma-to-text
source .venv/bin/activate
python -m pip install -r requirements-api.txt
python -m vrma_to_text.server --mode both
```

新規導入では先に下記の「起動」で仮想環境と重みを準備し，追加で requirements-api.txt をインストールします．CLI単体はAPI依存パッケージ不要です．

## 常駐REST API

既定は127.0.0.1の28002番ポートでM2Tだけを読み込みます．`--mode both` はM2TとM2DT，`--mode m2dt` は詳細版だけをロードします．`--models` と `--device` はCLIと共通です．起動時の読み込み完了後に別端末から実行します．

```bash
cd ~/Downloads/vrma-to-text
curl -fsS http://127.0.0.1:28002/health
curl -fsS -F file=@wave.vrma http://127.0.0.1:28002/v1/motions/describe
curl -fsS -F file=@wave.vrma -F detailed=true http://127.0.0.1:28002/v1/motions/describe
```

POSTはmultipart/form-dataで，fileが必須，detailedの既定値はfalseです．返却JSONのtextは全区間の英文，durationは秒数，segmentsは開始・終了秒と説明，truncatedを含む配列です．processing_msは変換・推論の処理時間で，通信とキュー待ちは含みません．GET /healthは常駐モデル，デバイスとバージョンを返します．認証なしのローカル起動では [Swagger UI](http://127.0.0.1:28002/docs) が使えます．

1ファイル16 MiB，60秒までです．一時ファイルは変換後に削除します．実行は1件ずつ，実行中を含めて最大4件です．満杯なら429，未ロードのモードは409，サイズ超過は413，拡張子違いは415，形式不正や時間超過は422です．

別マシンから呼び出す場合はサーバーとクライアントに同じ `VRMA_TO_TEXT_API_KEY` を設定してください．サーバーは `--host 0.0.0.0` 指定時にキーを必須とし，全ルートで `Authorization: Bearer ...` を検証します．curlには `-H "Authorization: Bearer $VRMA_TO_TEXT_API_KEY"` を追加します．認証時はドキュメントも保護されます．HTTP自体は暗号化されないため，信頼できるネットワーク内で使うかTLS終端を用意してください．

## LLMのFunction Calling

同梱クライアントがOpenAI互換Chat Completionsに `describe_motion` を登録します．LLMのツール要求を受けるとクライアントが指定済みのVRMAを解析APIに送信し，結果をtoolメッセージとしてLLMに返します．VRMAやローカルパスはLLMに送りません．ファイル名をツール引数として受け付けず，1回の対話で解析は1回です．質問と英文の解析結果は指定したLLMに渡ります．

```bash
cd ~/Downloads/vrma-to-text
source .venv/bin/activate
export OPENAI_BASE_URL=http://127.0.0.1:28765/v1
export OPENAI_MODEL='利用するモデルID'
# ゲートウェイが認証を必要とする場合
read -rsp 'LLM API key: ' OPENAI_API_KEY && echo
export OPENAI_API_KEY
python -m vrma_to_text.llm wave.vrma
python -m vrma_to_text.llm wave.vrma 'どちらの手を動かしている？'
```

OPENAI_BASE_URL は /v1 までを指定します．Ollamaの場合は環境に合わせて例として http://127.0.0.1:21434/v1 を指定できます．モデルIDは /v1/models の一覧から選びます．ツール呼び出しをサポートするモデルとサーバー設定が必要です．モデルが呼び出しを返さない場合は解析せずエラーとします．解析先は `VRMA_TO_TEXT_URL` または `--motion-url` で設定します（既定 http://127.0.0.1:28002，/v1 なし）．詳細版は `--detailed` を付けます．

v0.5.0は選択したファイルを解析します．FusionVRMからの自動録画や，Gatewayへのツールの永続登録は行いません．実モデルのHTTP推論と，模擬Chat Completionsサーバーとの往復を確認しました．実際のLLMによるツール選択と日本語回答は環境依存です．

## 起動

Linux，Python 3.12を想定します．ZIPを展開して実行します．

```bash
cd vrma-to-text
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m vrma_to_text.weights
python vrma_to_text.py wave.vrma
python vrma_to_text.py wave.vrma --detailed
```

CUDAを使う場合は上記のCPU版torchの行を，環境に対応した[PyTorchのインストールコマンド](https://pytorch.org/get-started/locally/)に置き換えます．既定はCUDAが利用可能ならCUDA，それ以外はCPUです．`--device cpu` または `--device cuda` でも指定できます．動作確認はLinux x86_64，Python 3.12，PyTorch 2.8.0+cpu，Transformers 4.57.3です．CUDA実機は未検証です．

### モデルの準備

初回の取得にはGoogle DriveとHugging Faceへの接続が必要です．両モデルを合わせて約1.87 GB，通常版のみで約0.97 GBです．PyTorch等の容量は別です．取得後はローカルファイルのみで推論できます．

```bash
python -m vrma_to_text.weights --mode m2t
python -m vrma_to_text.weights --mode m2dt
python -m vrma_to_text.weights --check
```

- 既定の保存先はプロジェクト直下の `models/` です．取得と推論の両方に `--models DIR` または環境変数 `VRMA_TO_TEXT_MODELS` が使えます．
- `--mode vq` でVQ-VAEと正規化統計量だけを取得します．`--check` は既定で全ファイルを照合するため，一部のみ取得した場合は同じ `--mode` を指定してください．
- SHA-256の一覧は `vrma_to_text/weights.json` です．再実行時は一致するファイルを再利用します．通信が途切れた場合は再実行してください．既存ファイルが不一致の場合に限り，`--force` で再取得・置換できます．取得元が更新されて照合できない場合は停止します．
- Google Driveの制限でダウンロードできない場合は，[配布ZIP](https://drive.google.com/file/d/1tOw9wiu6jkzBy-bLe2iy47KAjE50DgjP/view)の `pretrained_vqvae/t2m.pth` を `models/pretrained_vqvae/t2m.pth` に置き，取得コマンドを再実行してください．

## 使い方と実測例

```bash
python vrma_to_text.py wave.vrma
python vrma_to_text.py wave.vrma --detailed --json
python vrma_to_text.py wave.vrma --tokens-only
python vrma_to_text.py wave.vrma --features-only --features-out wave.npy
python vrma_to_text.py wave.npy
```

同梱の `wave.vrma` は右手を振って下ろす4秒の合成動作です．`make_sample.py` から生成しました．ファイル名はモデルへ渡しません．通常版のCPU出力は次の通りです．

> a person is waving their right hand and then puts it back down

詳細版の先頭は次の通りです．

> Raise your right arm to shoulder level and bend your right elbow. Move your left hand to your left thigh.

詳細版では左手を動かしていないのに同様の指示が繰り返されました．左右，姿勢，順序の誤りもあり得ます．概略の読み取りには通常版を推奨します．詳細版の改行はモデルが生成した区切りで，時刻や関節の実測値を表しません．`<Motionless>` は静止を示すモデル出力です．

- `--json` はバージョン，fps，フレーム数，次元数，モード，デバイス，区間ごとの開始・終了秒，トークン，説明文，長さ上限で打ち切られたかを出力します．トークンのみの場合は説明文と打ち切りフラグを省きます．
- `--features-only` はモデル不要です．`--features-out` は未正規化の20fps，形状 (T, 263) のNumPy配列を新規保存します．既存ファイルは上書きしません．入力の .npy も同じ未正規化形式です．
- 長い動作は196フレーム（9.8秒）以下のほぼ均等な区間に分割し，各区間を独立して説明します．4の倍数に足りない分は末尾の特徴を複製します．区間をまたぐ動作は説明が途切れます．

## 変換と検証範囲

1. バイナリglTF 2のVRMC_vrm_animationから最初のアニメーションの身体回転とhips移動を取り出します．LINEAR回転は球面線形補間し，STEPとCUBICSPLINEにも対応します．
2. Y上向き，正面+Z，Tポーズ基準の22関節固定骨格に適用します．腰の初期高さで移動量を補正し，床と初期方位をそろえます．腰の運動4，局所位置63，6次元回転126，速度66，接地4を連結します．N+1姿勢からNフレームを得ます．体格，関節長，接地は近似です．HumanML3Dの元データと完全に同じ特徴になる保証はありません．
3. 平均と標準偏差で正規化し，学習済みVQ-VAEのエンコーダーと512語のコードブックで毎秒5トークンに変換します．M2TまたはM2DTのT5で貪欲復号します．
4. FusionVRMの起き上がり試料A，B，C（各6秒，非同梱）でCPU推論を確認しました．同じ特徴量から，公式実装のCUDA固定の初期化をCPU用に変更して得た90トークンと本実装の90トークンはすべて一致しました．これはエンコーダーの照合であり，VRMA変換精度の保証ではありません．

| 試料 | 通常版の実出力 |
|---|---|
| A | a person stands up from laying on the ground |
| B | a person stands up from the ground. |
| C | a person gets up from the floor on their hands and knees |

対象は正規化済みの標準階層で，内蔵バッファのfloat32トラック，身体動作0.05〜600秒，128 MiB以下です．ノードの独自の初期回転・行列，外部バッファ，sparse accessorは対象外です．独自の階層・スケールは再現しません．欠けた回転は単位回転とし，指，表情，視線，物体との接触は解析しません．非常に短いクリップや静止姿勢でも動作が生成される場合があります．

## テスト

```bash
python -m pip install -r requirements-api.txt pytest httpx
python -m pytest -q
TEST_MODELS=./models python -m pytest -q
```

前者はモデル不要の16件，後者はCPU上の実モデル2件を加えた18件です．

## 配布元と利用条件

このZIPにはモデル重み，学習データ，外部プロジェクトのソースを同梱していません．配布物ごとに利用条件を確認してください．VQ-VAEを含む一式の商用利用・再配布可否は未確認です．

- [MG-MotionLLM](https://github.com/BizhuWu/MG-MotionLLM) の公開VQ-VAEと入出力規約を利用します．別配布のT2M-GPTのnet_best_fid.pthはエンコーダー・コードブックのハッシュが異なるため使用しません．
- [M2T](https://huggingface.co/wbz0505/m2t-ft-from-GSPretrained-base) と [M2DT](https://huggingface.co/wbz0505/m2dt-ft-from-GSPretrained-base) から推論に必要なファイルを取得します．
- [T2M-GPT](https://huggingface.co/vumichien/T2M-GPT/tree/main/meta) から取得するmean.npyとstd.npyは，MG-MotionLLMの評価用アーカイブ内のt2m/VQVAEV3_CB1024_CMT_H1024_NRES3/metaとSHA-256で一致を確認しました．
