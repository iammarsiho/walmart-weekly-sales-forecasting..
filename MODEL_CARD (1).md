# Model Card: Prediksi Weekly Sales Walmart

## Artefak (folder models/)
| Berkas | Isi |
|---|---|
| gru.keras | **Model terpilih**: GRU 64, Dropout 0.2, Dense 32, output 1 |
| lstm.keras | LSTM 64, Dropout 0.2, Dense 32, output 1 |
| mlp.keras | MLP (64,32), Tanh, tanpa dropout |
| ridge.joblib | Ridge alpha=10 dengan fitur lag |
| scalers.joblib | StandardScaler fitur (x) dan target (y), fit hanya pada train |
| metadata.json | Urutan fitur, split, rentang train, metrik, seed, versi library, hash data |

## Cara memuat
Dari folder proyek:

    pip install -r requirements.txt
    python src/load_model.py          # model terpilih (GRU)
    python src/load_model.py ridge    # ridge | mlp | lstm | gru

Skrip menghitung ulang MAE test dan membandingkannya dengan metadata.json. Versi Python/library yang berbeda dapat menggagalkan pemuatan berkas joblib.
Muat .joblib hanya dari sumber tepercaya, karena pemuatannya dapat mengeksekusi kode.

## Masukan dan keluaran
- Unit: satu store pada satu minggu. Keluaran: Weekly_Sales (USD).
- Fitur (urutan wajib): Store, Holiday_Flag, Temperature, Fuel_Price, CPI, Unemployment, Month_Sin, Month_Cos, Lag_1, Lag_2, Lag_4, Rolling_Mean_4, Rolling_Std_4
- Ridge/MLP: 1 baris fitur ter-scaling. LSTM/GRU: 4 minggu berurutan (termasuk minggu target).
- Keluaran MLP/LSTM/GRU harus di-inverse dengan scaler y. Keluaran Ridge sudah dalam USD.

## Data dan split kronologis
- Train 2010-03-05 s.d. 2012-01-06; validation 2012-01-13 s.d. 2012-06-01; test 2012-06-08 s.d. 2012-10-26.

## Kinerja (seed 42, USD)
| Model | Val MAE | Test MAE | RMSE | R2 | MAPE (%) |
|---|---|---|---|---|---|
| RIDGE | 78,243 | 58,074 | 78,166 | 0.9784 | 6.33 |
| MLP | 60,077 | 47,894 | 67,158 | 0.9841 | 5.15 |
| LSTM | 52,473 | 45,066 | 63,693 | 0.9857 | 4.64 |
| GRU | 53,159 | 39,590 | 57,964 | 0.9881 | 3.90 |
| Naive (minggu lalu) | - | 51,924 | 78,534 | 0.9782 | 5.00 |

Stabilitas 3 seed (rata-rata MAE validation / test): GRU 53.867 / 41.837; LSTM 58.562 / 47.882; MLP 62.212 / 48.793.
GRU dipilih dari rata-rata MAE validation.

## Batasan penggunaan
- Hanya untuk prototipe akademik dan alat bantu keputusan; tidak untuk pemesanan stok otomatis.
- Hanya 45 store pada data latih; tidak untuk store baru atau produk/departemen.
- Prediksi satu minggu ke depan; butuh penjualan aktual sampai minggu sebelumnya.
- Suhu, harga BBM, CPI, dan pengangguran minggu target dianggap diketahui. Dalam operasi nyata nilainya harus diperkirakan.
- Test tidak mencakup Thanksgiving atau Natal, sehingga kinerja pada puncak musim belum teruji.
- Data 2010-2012; jangan dipakai pada kondisi sekarang tanpa latih ulang.
- Jangan dipakai bila input di luar rentang train (lihat metadata.json) atau data tidak lengkap.
- Dataset tidak memuat stok, sehingga risiko stockout tidak terukur.
