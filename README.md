# vrma-to-text

VRMアニメーション（`.vrma`）を読み取り，身体の動きを英語で説明します．学習済みモデルをダウンロードすれば，ローカルのCPUまたはGPUで解析できます．追加学習は不要です．

同梱の [wave.vrma](wave.vrma) は右手を振って下ろす4秒間のサンプルです．通常版の出力例を示します．

> a person is waving their right hand and then puts it back down

| 目的 | 使い方 |
|---|---|
| コンテナでAPIを起動する | [Docker Compose](#docker-compose) |
| ファイルを1本ずつ解析する | [CLI](#cli) |
| モデルを常駐させて繰り返し解析する | [REST API](#rest-api) |
| 動作を連続で解析する | [SSEとWebSocket](#ストリーム解析) |
| 動きについて日本語で質問する | [Function Calling](#function-calling) |

CLIとREST APIは単独で使えます．Function Callingを使う場合のみ，別途OpenAI互換のLLMが必要です．

## クイックスタート

LinuxとPython 3.12で通常版（M2T）を試す手順です．初回はGoogle DriveとHugging Faceから約0.97 GBのモデル関連ファイルを取得します．

CUDAを使う場合は以下のCPU版torchの行を，環境に対応した[PyTorchのインストールコマンド](https://pytorch.org/get-started/locally/)に置き換えます．

```bash
git clone https://github.com/takago/vrma-to-text.git
cd vrma-to-text
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m vrma_to_text.weights --mode m2t
python vrma_to_text.py wave.vrma
```

冒頭のような英文が表示されれば準備完了です．以降の例はリポジトリ直下で実行します．新しい端末では `source .venv/bin/activate` で仮想環境を有効にしてください．

既定はCUDAが利用可能ならCUDA，それ以外はCPUです．`--device cpu` または `--device cuda` でも指定できます．動作確認はLinux x86_64，Python 3.12，PyTorch 2.8.0+cpu，Transformers 4.57.3です．CUDA実機は未検証です．

## Docker Compose

APIだけを使う場合は，ホストにPython環境を用意せずに起動できます．Linux x86_64，Docker Compose v2.30以降，OpenSSLを想定しています．既存のサーバーを同じポートで実行している場合は先に停止してください．

リポジトリ直下で以下を実行します．初期化スクリプトは `models/` を作成し，ランダムなAPIキーと実行ユーザーのUID・GIDを `.env` に保存します．既存の `.env` は上書きしません．

```bash
sh docker-init.sh
```

### CPUで起動

```bash
docker compose up -d --build
docker compose logs -f
```

### NVIDIA GPUで起動

NVIDIA Container ToolkitとCUDA 12.8対応のドライバーを用意してください．GPU版ではPyTorchのcu128ビルドを使用します．GPUが使えない場合は起動に失敗します．

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
docker compose logs -f
```

ログに `Application startup complete` が表示されたら，Ctrl+Cでログ表示だけを終了します．CPU版とGPU版を切り替えるときは，使用する構成で再ビルドしてください．

### 接続確認

初期化直後の設定で，リポジトリ直下から実行する例です．通常のDocker起動では全エンドポイントに認証が必要です．以降のcurl例にも同じ認証ヘッダーを追加してください．

```bash
export VRMA_TO_TEXT_API_KEY="$(sed -n 's/^VRMA_TO_TEXT_API_KEY=//p' .env)"
curl -fsS -H "Authorization: Bearer $VRMA_TO_TEXT_API_KEY" http://127.0.0.1:28002/health
curl -fsSN -H "Authorization: Bearer $VRMA_TO_TEXT_API_KEY" -F file=@wave.vrma http://127.0.0.1:28002/v1/motions/stream
docker compose exec vrma-to-text python realtime_client.py
```

### 設定とモデルの保存

| `.env` の項目 | 既定値 | 用途 |
|---|---|---|
| `VRMA_MODE` | `m2t` | 通常版は `m2t`，詳細版は `m2dt`，両方は `both` |
| `VRMA_MODEL_DIR` | `./models` | ホスト側の既存ディレクトリをコンテナの `/models` にマウント |
| `VRMA_OFFLINE` | `0` | `1` では起動時にモデルを取得せず，ファイルの整合性のみ確認 |
| `VRMA_HOST` | `127.0.0.1` | ホスト側の公開アドレス |
| `VRMA_PORT` | `28002` | ホスト側のポート |
| `VRMA_UID`，`VRMA_GID` | 初期化時のユーザー | モデル保存先に書き込み可能なユーザーを指定 |

起動時に必要なファイルのSHA-256を検証し，不足分だけを取得します．既存のCLIと同じモデルを利用できます．重みとAPIキーはイメージに含めません．`.env` を変更したら，選択した構成の起動コマンドを再実行してください．同名のシェル環境変数は `.env` より優先されます．

停止には `docker compose down` を使います．ホスト上のモデルは残ります．同じComposeネットワーク内の別サービスからは `http://vrma-to-text:28002` で接続できます．

## Motion-API向けの内部接続

単独運用と内部運用のどちらかを選びます．通常の `compose.yaml` は従来どおりキー必須です．内部用の `compose.internal.yaml` は単独で指定してください．通常版と重ねるとポート公開の設定が残るため，併用しないでください．

内部用は `MOTION_INTERNAL=1` を明示し，ポートをホストに公開しません．キーを同時に渡すと起動を拒否します．Origin付きのブラウザー要求も拒否します．接続時のHostには以下のサービス名を使用してください．

| サービス | アドレス | API |
|---|---|---|
| 生成 | `http://text-to-vrma:8787` | `POST /v1/motions`（JSON入力，VRMAまたはNDJSON出力） |
| 認識 | `http://vrma-to-text:28002` | `POST /v1/motions/describe`（multipart入力，JSON出力），`POST /v1/motions/stream`（SSE出力） |
| 連続認識 | `ws://vrma-to-text:28002` | `/v1/motions/realtime`（独立したVRMAを時系列で送信） |

`GET /health` は両サービスで使用できます．生成のNDJSONの途中データはVRMAではありません．完成したバイナリを渡すには `format=vrma` と `stream=false` を指定します．

### 起動

同じDockerホスト上で，管理下のサービスだけを接続する専用ブリッジを一度作成します．

```bash
docker network create motion-backends
```

既定のネットワーク名は `MOTION_NETWORK` で両サービス共通に変更できます．Composeの `external: true` は作成済みネットワークを共有する指定です．初回モデル取得のため外向き通信は許可されます．同じネットワークのコンテナやDockerホストからはキーなしで利用できるため，信頼できないサービスを接続しないでください．別ホスト経由の利用には通常版と認証を使ってください．

このリポジトリ直下で実行します．既存のモデルを再利用するには `VRMA_MODEL_DIR` に書き込み可能な保存先を指定します．コンテナ内のUID・GIDは既定で1000です．

```bash
mkdir -p models
export VRMA_UID=$(id -u) VRMA_GID=$(id -g)
docker compose -f compose.internal.yaml up -d --build --wait --wait-timeout 1800
docker compose -f compose.internal.yaml exec vrma-to-text python realtime_client.py
```

認識にもGPUを使用する場合は起動時に `-f compose.internal.yaml -f compose.gpu.yaml` を指定してください．停止は `docker compose -f compose.internal.yaml down` です．

### 生成から認識までの結合テスト

両サービスがhealthyになったら実行します．ホストのスクリプトを標準入力から渡すため，コンテナ内へのコピーは不要です．

```bash
docker compose -f compose.internal.yaml exec -T vrma-to-text python - < check_backends.py
```

ARDYに右手を振る4秒の動作を要求し，VRMAを認識側へ送ります．SSEで説明文と終了通知を受信すると `OK` が表示されます．説明の妥当性は表示内容から判断してください．

## CLI

短い説明には通常版（M2T）を使います．動作の手順を詳しく読みたい場合は，詳細版（M2DT）を追加します．両方のモデル関連ファイルは合計約1.87 GBです．

```bash
python -m vrma_to_text.weights --mode m2dt
python vrma_to_text.py wave.vrma --detailed
```

詳細版の先頭は次の通りです．

> Raise your right arm to shoulder level and bend your right elbow. Move your left hand to your left thigh.

詳細版では左手を動かしていないのに同様の指示が繰り返されました．左右，姿勢，順序の誤りもあり得ます．概略の読み取りには通常版を推奨します．詳細版の改行はモデルが生成した区切りで，時刻や関節の実測値を表しません．`<Motionless>` は静止を示すモデル出力です．

### JSON，トークン，特徴量の出力

```bash
python vrma_to_text.py wave.vrma --json
python vrma_to_text.py wave.vrma --tokens-only
python vrma_to_text.py wave.vrma --features-only --features-out wave.npy
python vrma_to_text.py wave.npy
```

- `--json` はバージョン，fps，フレーム数，次元数，モード，デバイス，区間ごとの開始・終了秒，トークン，説明文，長さ上限で打ち切られたかを出力します．トークンのみの場合は説明文と打ち切りフラグを省きます．
- `--features-only` はモデル不要です．`--features-out` は未正規化の20fps，形状 (T, 263) のNumPy配列を新規保存します．既存ファイルは上書きしません．入力の .npy も同じ未正規化形式です．
- 長い動作は196フレーム（9.8秒）以下のほぼ均等な区間に分割し，各区間を独立して説明します．4の倍数に足りない分は末尾の特徴を複製します．区間をまたぐ動作は説明が途切れます．

## REST API

通常版を常駐させるには，仮想環境にAPI用パッケージを追加してサーバーを起動します．

```bash
python -m pip install -r requirements-api.txt
python -m vrma_to_text.server
```

既定の接続先は `http://127.0.0.1:28002` です．起動が完了したら別の端末でリポジトリ直下に移動し，次のコマンドを実行します．

```bash
curl -fsS http://127.0.0.1:28002/health
curl -fsS -F file=@wave.vrma http://127.0.0.1:28002/v1/motions/describe
```

詳細版も使う場合は，CLIの手順でM2DTを取得し，サーバーを停止して `python -m vrma_to_text.server --mode both` で起動し直します．詳細版だけを常駐させる場合は `--mode m2dt` を指定します．

```bash
curl -fsS -F file=@wave.vrma -F detailed=true http://127.0.0.1:28002/v1/motions/describe
```

POSTはmultipart/form-dataで，fileが必須，detailedの既定値はfalseです．返却JSONのtextは全区間の英文，durationは秒数，segmentsは開始・終了秒と説明，truncatedを含む配列です．processing_msは変換・推論の処理時間で，通信とキュー待ちは含みません．GET /healthは常駐モデル，デバイスとバージョンを返します．認証なしのローカル起動では [Swagger UI](http://127.0.0.1:28002/docs) が使えます．

1ファイル16 MiB，60秒までです．一時ファイルは変換後に削除します．実行は1件ずつ，実行中を含めて最大4件です．満杯なら429，未ロードのモードは409，サイズ超過は413，拡張子違いは415，形式不正や時間超過は422です．

### 別のマシンからの接続

別マシンから呼び出す場合はサーバーとクライアントに同じ `VRMA_TO_TEXT_API_KEY` を設定してください．サーバーは `--host 0.0.0.0` 指定時にキーを必須とし，全ルートで `Authorization: Bearer ...` を検証します．curlには `-H "Authorization: Bearer $VRMA_TO_TEXT_API_KEY"` を追加します．認証時はドキュメントも保護されます．HTTP自体は暗号化されないため，信頼できるネットワーク内で使うかTLS終端を用意してください．

## ストリーム解析

同じREST APIサーバーで利用できます．導入済みの環境でも `python -m pip install -r requirements-api.txt` を実行してからサーバーを再起動してください．既定はM2Tです．詳細版には `--mode both` で起動して `detailed=true` を指定します．

| 入力 | 方式 | エンドポイント |
|---|---|---|
| 完成したVRMAをまとめて解析 | 通常のHTTP応答 | `POST /v1/motions/describe` |
| 完成したVRMAから区間ごとに結果を取得 | SSE | `POST /v1/motions/stream` |
| 時間順に届くVRMAを連続解析 | WebSocket | `/v1/motions/realtime` |

### 共通の解析設定

20fpsにそろえた関節位置を保持し，区間ごとにモデルの入力を作り直します．モデルの再学習は不要です．同じ区間から複数の文を生成することや，前後で説明が変わることがあります．

- `window` は解析する直近の秒数（既定4），`hop` は何秒おきに解析するか（既定2）です．0.05秒刻みで `0.2 ≤ hop ≤ window ≤ 9.8` を指定できます．短い区間では認識精度が落ちることがあります．
- 既定では0〜2秒，0〜4秒，2〜6秒と進みます．6.5秒で終了すると最後に2.5〜6.5秒も解析します．重複は `window - hop` 秒です．通常の間隔に満たない末尾は重複が増えます．
- `start` と `end` は入力開始からの秒数です．文を生成した時刻や，動作そのものの開始・終了時刻ではありません．`truncated` は出力長上限に達したことを示します．

### SSEでファイルを解析

```bash
curl -fsSN -F file=@wave.vrma -F window=4 -F hop=2 \
  http://127.0.0.1:28002/v1/motions/stream
```

16 MiB，600秒までのファイルを受信してから解析し，結果ができた区間から順番に送ります．各イベントは `data: {"type":"caption","start":0.0,"end":2.0,"text":"...","truncated":false}` の形式です．正常終了は `data: [DONE]`，応答開始後の失敗は `type=error` です．プロキシを挟む場合は応答のバッファリングとタイムアウト設定を確認してください．

### WebSocketで動作を連続送信

別の端末で仮想環境を有効にして実行します．引数なしでは同梱サンプルと同じ動きを2秒ずつのVRMAに分けて送信します．

```bash
python realtime_client.py
```

手持ちの連続するクリップを待ち時間なしで全区間解析する例です．

```bash
python realtime_client.py --interval 0 \
  --url 'ws://127.0.0.1:28002/v1/motions/realtime?window=4&hop=2&policy=all' \
  part01.vrma part02.vrma part03.vrma
```

1. 接続後に `type=ready` を待ちます．設定はURLのクエリに指定します．認証時は接続ヘッダーにBearerキーを付けます．同梱クライアントは `VRMA_TO_TEXT_API_KEY` を参照します．Originヘッダー付きのブラウザー接続は拒否します．
2. バイナリメッセージ1件につき単独で再生できるVRMAを1本送ります（各16 MiB，10秒以内）．ファイルのバイト列を途中で切った断片には対応しません．各チャンクは時刻0から始め，前の終端姿勢と次の先頭姿勢を一致させてください．腰の移動は同じ座標系で連続させます．重複する境界姿勢は1回だけ使います．時刻は各クリップを20fpsに丸めて積算します．
3. 送信と並行して `type=caption` のJSONを受信します．`policy=latest`（既定）は実行中の推論を続け，待機中の解析区間を最新の1件に置き換えます．入力姿勢の履歴は保持します．`policy=all` は待機枠が空くまで受信を待ち，全区間を順番に返します．
4. 終了時はテキストメッセージ `{"type":"end"}` を送り，`{"type":"done","duration":4.0,"skipped":0}` を受け取るまで接続を維持します．skippedは省略した待機区間数です．途中切断時は端数を解析しません．不正な入力や120秒の入力待ちでエラー終了します．再接続時は履歴をリセットします．

text-to-vrmaのNDJSONに含まれる途中の `chunk` は関節トラックのJSONです．WebSocketへそのまま送ることはできません．完成版を使う場合は `final.vrma_base64` をデコードして通常のRESTまたはSSEに渡します．

通常のREST要求とストリームは合計4枠を共有します．接続中のストリームは各1枠を使い，推論は全方式を通して1件ずつ実行します．同梱のLLMクライアントは従来の単発解析を使います．

## Function Calling

REST APIを起動した状態で，別の端末から同梱のクライアントを実行します．以下のURLとモデルIDは利用環境に合わせて変更してください．認証が不要ならAPIキーの入力と設定は省略できます．

```bash
source .venv/bin/activate
export OPENAI_BASE_URL=http://127.0.0.1:28765/v1
export OPENAI_MODEL='利用するモデルID'
# ゲートウェイが認証を必要とする場合
read -rsp 'LLM API key: ' OPENAI_API_KEY && echo
export OPENAI_API_KEY
python -m vrma_to_text.llm wave.vrma
python -m vrma_to_text.llm wave.vrma 'どちらの手を動かしている？'
```

同梱クライアントがOpenAI互換Chat Completionsに `describe_motion` を登録します．LLMのツール要求を受けるとクライアントが指定済みのVRMAを解析APIに送信し，結果をtoolメッセージとしてLLMに返します．VRMAやローカルパスはLLMに送りません．ファイル名をツール引数として受け付けず，1回の対話で解析は1回です．質問と英文の解析結果は指定したLLMに渡ります．

OPENAI_BASE_URL は /v1 までを指定します．Ollamaの場合は環境に合わせて例として http://127.0.0.1:21434/v1 を指定できます．モデルIDは /v1/models の一覧から選びます．ツール呼び出しをサポートするモデルとサーバー設定が必要です．モデルが呼び出しを返さない場合は解析せずエラーとします．解析先は `VRMA_TO_TEXT_URL` または `--motion-url` で設定します（既定 http://127.0.0.1:28002，/v1 なし）．詳細版は `--detailed` を付けます．

クライアントは選択したファイルを解析します．FusionVRMからの自動録画や，Gatewayへのツールの永続登録は行いません．実モデルのHTTP推論と，模擬Chat Completionsサーバーとの往復を確認しました．実際のLLMによるツール選択と日本語回答は環境依存です．

## モデルの管理

両方のモデルをまとめて取得し，ファイルの整合性を確認できます．

```bash
python -m vrma_to_text.weights
python -m vrma_to_text.weights --check
```

- 既定の保存先はプロジェクト直下の `models/` です．取得と推論の両方に `--models DIR` または環境変数 `VRMA_TO_TEXT_MODELS` が使えます．
- `--mode vq` でVQ-VAEと正規化統計量だけを取得します．`--check` は既定で全ファイルを照合するため，一部のみ取得した場合は同じ `--mode` を指定してください．
- SHA-256の一覧は `vrma_to_text/weights.json` です．再実行時は一致するファイルを再利用します．通信が途切れた場合は再実行してください．既存ファイルが不一致の場合に限り，`--force` で再取得・置換できます．取得元が更新されて照合できない場合は停止します．
- Google Driveの制限でダウンロードできない場合は，[配布ZIP](https://drive.google.com/file/d/1tOw9wiu6jkzBy-bLe2iy47KAjE50DgjP/view)の `pretrained_vqvae/t2m.pth` を `models/pretrained_vqvae/t2m.pth` に置き，取得コマンドを再実行してください．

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

前者はモデル不要の27件，後者はCPU上の実モデル2件を加えた29件です．

## 配布元と利用条件

このZIPにはモデル重み，学習データ，外部プロジェクトのソースを同梱していません．配布物ごとに利用条件を確認してください．VQ-VAEを含む一式の商用利用・再配布可否は未確認です．

- [MG-MotionLLM](https://github.com/BizhuWu/MG-MotionLLM) の公開VQ-VAEと入出力規約を利用します．別配布のT2M-GPTのnet_best_fid.pthはエンコーダー・コードブックのハッシュが異なるため使用しません．
- [M2T](https://huggingface.co/wbz0505/m2t-ft-from-GSPretrained-base) と [M2DT](https://huggingface.co/wbz0505/m2dt-ft-from-GSPretrained-base) から推論に必要なファイルを取得します．
- [T2M-GPT](https://huggingface.co/vumichien/T2M-GPT/tree/main/meta) から取得するmean.npyとstd.npyは，MG-MotionLLMの評価用アーカイブ内のt2m/VQVAEV3_CB1024_CMT_H1024_NRES3/metaとSHA-256で一致を確認しました．

## v0.9.0 — VRMAを経由しない認識入力

`POST /v1/motions/describe-poses` はEngineの姿勢履歴を受け付けます．JSONの `positions` は20 FPS，形状 `[5..197,22,3]`，関節順は `vrma_to_text.vrma.BONES`，0.9m基準の腰高さに正規化した座標です．オプションの `detailed` でモデルを選択できます．既存のHumanML3D固定骨格への変換と特徴量抽出，推論予約を共用します．従来のファイル/SSE/WebSocket APIも維持しています．連続認識の窓管理と最新優先制御はVRM-Motion-Engine v0.11.0が担当します．
