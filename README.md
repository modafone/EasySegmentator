# EasySegmentator

Segment Anything Model 3（SAM3, `facebook/sam3`）で画像をセグメンテーションし、マスク画像をローカルに保存する Windows 用デスクトップアプリケーションです（Python / PySide6）。

![screenshot](docs/screenshot.png)

※ このスクリーンショットは画面構成の例です。合成した CT 風データを使い、SAM3 の代わりにダミーの処理（box 内のしきい値処理）でマスクを作っています。SAM3 の実際の出力ではありません。

## 機能

- **画像の読み込み**: 1 枚または複数枚。ファイル選択、フォルダ選択、ドラッグ＆ドロップ
  - カラー画像: PNG / JPEG / BMP / TIFF / WebP / GIF
  - DICOM: CT などの単一フレーム・マルチフレーム、拡張子なしのファイル、JPEG / JPEG-LS / JPEG 2000 / RLE 圧縮。同じシリーズのスライスは位置順に並べます
  - NIfTI: `.nii` / `.nii.gz`。ボリュームを 1 スライス 1 画像として読み込みます（4D はボリュームごと）
- **セグメンテーション（SAM3）**
  - Automatic（全自動: 画像全体に格子状の点を置いてすべての物体を抽出）
  - Point（左クリック: 対象 / 右クリック: 対象外、オブジェクト番号ごとに 1 マスク）
  - Bounding box（box 1 個につき 1 マスク）
  - Text（英語の短い名詞句。一致する物体をすべて抽出）
  - 現在の画像だけ、またはすべての画像に対して実行
- **Bounding box の編集**
  - 入力済み box の各辺・角をマウスでドラッグして位置を変更
  - Shift + ドラッグで box 全体を移動、右クリック / Delete で削除
  - box は画像ごとに保持され、Previous Image / Next Image で切り替えても消えません
  - 「Copy from previous image」「Copy from next image」ボタンで、隣の画像の box を表示中の画像にコピー
- **表示**
  - 2D 表示（操作画面）と、複数の画像のマスクを積み上げた 3D 表示（CT に限らず、カラー画像でも表示）
  - Window Width (WW) / Window Level (WL) の調整、CT 用プリセット
- **保存**（PNG、保存先フォルダを指定）
  - `<画像名>_mask.png`: 2 値マスク（255 / 0）
  - `<画像名>_label.png`: ラベル画像（画素値 = オブジェクト番号、256 個以上のときは 16 bit）
  - `<画像名>_objNNN.png`: オブジェクト別マスク（任意）
  - `<画像名>_overlay.png`: 表示画像にマスクを重ねた画像（任意）

## セットアップ（Windows）

1. 64 bit 版の Python 3.13 または 3.12 をインストール（https://www.python.org/downloads/）
2. `setup.bat` を実行（`.venv` を作成し、PyTorch と依存パッケージをインストール。CPU 版 / CUDA 12.6 版を選択）
3. `run.bat` を実行

手動で行う場合:

```bat
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m easysegmentator
```

### SAM3 モデルの入手（初回のみ）

`facebook/sam3` は利用申請が必要なモデルです（約 3.4 GB）。

1. https://huggingface.co/facebook/sam3 で利用申請し、承認を受ける
2. https://huggingface.co/settings/tokens でアクセストークン（Read）を作成
3. アプリのメニュー［Model］→［Set Hugging Face token...］で登録

初回の実行時に自動でダウンロードされます。ダウンロード済みのフォルダを使う場合は［Model］→［Set model location...］で指定できます。

## 操作

画面上の表示（メニュー、ボタン、メッセージ）は英語です。

| 操作 | 内容 |
| --- | --- |
| Previous Image / Next Image、PageUp / PageDown、Ctrl + ホイール | 画像の切り替え |
| ホイール / 中ボタンドラッグ | 2D の拡大縮小 / 移動 |
| ドラッグ（Bounding box モード） | 新しい box を入力 |
| box の辺・角をドラッグ | その辺・角の位置を変更 |
| Shift + box 内をドラッグ | box 全体を移動 |
| 右クリック / Delete | box を削除 |
| 左クリック / 右クリック / Ctrl + クリック（Point モード） | 対象点 / 対象外点 / 点を削除 |
| F5 | 現在の画像でセグメンテーションを実行 |
| Ctrl + S | マスク画像を保存 |

DICOM / NIfTI 画像は、表示中の WW / WL で 8 bit に変換した画像を SAM3 に入力します。WW / WL を変えると結果も変わります。

### NIfTI

- ファイルに保存された 3 番目の軸に沿ってスライスします。画像名の `[slice NNN]` はその軸の番号（0 始まり）です。
- 向きはファイルの affine から決め、DICOM ビューアと同じ向きで表示します（アキシャル: 画面の左が患者の右、上が前。コロナル・サジタル: 上が頭側）。affine が使えないファイルは RAS+ とみなします。
- NIfTI には撮像装置の種類が記録されないため、CT 用プリセットは NIfTI では常に選べます。
- 保存されるマスク PNG は表示と同じ向きの 2D 画像です。NIfTI 形式でのマスク保存には対応していません。

### 3D 表示で積み上げる画像

- DICOM シリーズ・NIfTI ボリュームを表示中: そのスライスを、ファイルに記録された画素の大きさとスライス間隔で積み上げます。
- それ以外の画像（PNG / JPEG、単独の DICOM など）を表示中: 表示中の画像と同じ大きさの画像を、一覧の順に積み上げます。大きさの違う画像は含めません。画像どうしの間隔は「3D: image spacing」（画素単位、初期値 1）で指定します。

3D 表示の色はオブジェクト番号で決まります。Bounding box（box の順番）と Point（オブジェクト番号）ではスライス間で番号が対応しますが、Automatic と Text ではスライスごとに番号が付くため対応しません。その場合は「3D: show all objects as one」を使ってください。

## テスト

```
python -m pip install pytest
python -m pytest
```

SAM3 を呼び出す部分は、ランダムな重みの極小モデル（transformers の実際の SAM3 クラス）で動かしています。入出力の形とプロンプトの受け渡しを確かめるもので、セグメンテーションの精度は確かめていません。

## 検証していないこと

開発は Linux 上で行いました。次の点は未確認です。

- `facebook/sam3` の実際の重みでの動作と精度、処理時間、必要メモリ
- 実際の撮像データから作られた NIfTI ファイルでの向き（テストは nibabel で作成した合成ファイルのみ）
- Windows での動作（`setup.bat` / `run.bat` を含む）
- GPU（CUDA 版 PyTorch）での動作
