# SKYPORT 空港3Dモデル

このディレクトリのGLBは、空港平面をもとにSKYPORT用に制作した建物モデルです。窓、屋根、駐車場、管制塔、搭乗橋のメッシュと素材は `scripts/airports/build-airport-models.py` から生成しています。建物の高さや細部は現地資料と以前の表示を参考にした推定を含みます。

| ICAO | 空港 | 建物の平面データ                                           |
| ---- | ---- | ---------------------------------------------------------- |
| RJOO | 伊丹 | `public/itm/airport.json`                                  |
| RJBB | 関空 | `public/kix/airport.json`                                  |
| RJFF | 福岡 | `public/fuk/airport.json`                                  |
| RJTT | 羽田 | `scripts/airports/terminal-footprints/rjtt-buildings.json` |
| ROAH | 那覇 | `scripts/airports/terminal-footprints/roah-buildings.json` |

建物外形、地上の平面、羽田の海岸線は © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)（[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)）。羽田と那覇の建物外形には元の地物IDを記載しています。

羽田と那覇の滑走路・誘導路とエプロンの表示データは、以前にそれぞれ [Haneda Fix 1.4.6 · karuchie](https://flightsim.to/addon/12425/rjtt-tokyo-international-airport-revised-based-on-the-new-new-aerodrome-chart) と [Naha · KAZE / Kuro](https://flightsim.to/addon/5768/naha-bouhatei/) のレイアウトから生成したものです。

福岡の国際線増築部の外装資料は、[三晃金属工業の施工事例](https://www.sankometal.co.jp/magazine/338/series/index.html)です。

伊丹の 4F 展望デッキ「ラ・ソーラ」、中央棟段状立面、車寄せ・モノレール連絡通路の形状確認には Wikimedia Commons の現地写真（`Osaka Itami Airport south observation deck.jpg`・`Osaka Itami Airport north observation deck.jpg`・`大阪国際空港展望デッキ ラ・ソーラ Observation deck -La Sora - panoramio.jpg`・`Itami Airport terminal.jpg`）を参照しました。配布 GLB 内のテクスチャ（屋根の立平葺き・木目デッキ・看板文字等）はすべて `scripts/airports/` で手続き生成した独自素材です。

リポジトリからGLBを再生成するには、NumPy、Pillow 10.1以降、Shapely 2.1以降を入れた環境で `python scripts/airports/build-airport-models.py` を実行します。ICAOコードを渡すと対象空港を指定でき、`--output` で出力先を選べます。
