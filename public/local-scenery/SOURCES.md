# 個人利用版の空港シーナリー

提供された MSFS アドオンの施設を、SKYPORT の座標に合わせて GLB に変換しています。モデルの権利は各作者に帰属します。

| ICAO | 空港 | アドオン                                                                                                                                      |
| ---- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| RJOO | 伊丹 | [Osaka Intl Airport Japan · KADO](https://flightsim.to/addon/51064/osaka-intl-airport-japan)                                                  |
| RJBB | 関空 | [Kansai International Airport · nsajid](https://flightsim.to/addon/55970/rjbb-kansai-international-airport)                                   |
| RJFF | 福岡 | [Fukuoka Airport Domestic Terminal · Homohageki](https://flightsim.to/addon/15388/rjff-fukuoka-airport-domestic-terminal)                     |
| RJTT | 羽田 | [Haneda Fix 1.4.6 · karuchie](https://flightsim.to/addon/12425/rjtt-tokyo-international-airport-revised-based-on-the-new-new-aerodrome-chart) |
| ROAH | 那覇 | [Naha · KAZE / Kuro](https://flightsim.to/addon/5768/naha-bouhatei/)                                                                          |

伊丹・関空・福岡の施設は、既存のゲーム内の滑走路や誘導路と合わせて表示します。羽田と那覇の滑走路・誘導路は、それぞれのアドオンのレイアウトから生成しています。

羽田の第1・第2・第3ターミナルと駐車場、福岡の国際線ターミナル本館の形状は、国土交通省「3D都市モデル（Project PLATEAU）」をゲーム座標に変換して使用しています。羽田は東京都大田区の2025年度LOD2の写真テクスチャを含みます。福岡は福岡市博多区の2024年度LOD2を使用し、外装と収録範囲外の増築部は施工資料を参照して制作しました。元のタイルと建物IDは `scripts/airports/plateau-terminals.json` に記録しています。

- [PLATEAU 3D Tiles データ仕様](https://docs.plateauview.mlit.go.jp/datasets/3d-tiles/) · [PLATEAU 利用条件](https://www.mlit.go.jp/plateau/site-policy/)
- [福岡空港国際線ターミナルの増改築工事（三晃金属工業）](https://www.sankometal.co.jp/magazine/338/series/index.html)

羽田の海岸線、那覇の外装の補修、伊丹と福岡の補完部分の輪郭は、© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)（[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)）を使用しています。羽田と那覇の加工済み外形と地物IDは `scripts/airports/terminal-footprints/`、伊丹と福岡の外形はゲーム用の `airport.json` に収録しています。
