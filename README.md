# Kitsune — Maç Öncesi 1X2 Futbol Tahmin Sistemi

11 hedef ligde (pilot: Süper Lig `T1` ve Premier League `E0`) **T−24s** (`T-24h`) ve **T−45dk** (`T-45m`) kesim anlarında sızıntısız (`available_at <= cutoff_at`) 1X2 olasılıkları üreten, DuckDB/Parquet tabanlı deney ve üretim çerçevesi.

## Yerel Ortamda Kurulum ve Çalıştırma (CPU)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .
pytest tests -v
python scripts/run_experiments.py --mode synthetic --out-dir artifacts
```

## Paket Yapısı

- `src/kitsune/config.py`: 11 hedef lig, destek ligleri, ufuklar (`T-24h`, `T-45m`), sınıf sırası (`A, D, H`) ve geçiş eşikleri.
- `src/kitsune/data/`: 7 kanonik tablo şeması, DuckDB/Parquet deposu, `available_at <= cutoff_at` zaman sözleşmesi, Football-Data.co.uk alıcısı ve pilot kapsama denetimi.
- `src/kitsune/features/`: Kesim-duyarlı Elo, takım formu (shrinkage + eksik veri ayrımı), kadro/oyuncu gücü, `T-24h` çoklu 11 senaryosu, dinlenme/seyahat/hava/hakem ve marjsız piyasa oranları.
- `src/kitsune/models/`: `classes_` hizalı olasılık sözleşmesi, Sınıf Frekansı, Elo olasılığı, Beta Lojistik Regresyon, Dixon–Coles, Zengin Ağaç Modeli (LightGBM/HGB), Piyasa Düzeltme Adayı, Yedek Model Yönlendirici ve Sıcaklık Kalibrasyonu.
- `src/kitsune/evaluation/`: Doğal log-loss, `A, D, H` sıralı RPS, Brier, güvenilirlik eğrisi, walk-forward katları, 5/10/15/20 sezon derinlik deneyi, blok bootstrap (%95 GA) ve `0.003` geçiş kapısı.
- `src/kitsune/pipeline/live.py`: Günlük/maç günü `T-24h` ve `T-45m` kesim tahmin üretimi, erteleme yeniden planlaması ve sürümleyici sonuç puanlama.
