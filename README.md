# Kitsune — Maç Öncesi Futbol Tahmin Platformu

Kitsune; maç sonucu (1X2), Alt/Üst, gol aralığı ve karşılıklı gol olasılıkları üreten Python tabanlı bir futbol tahmin platformudur. Elo, takım formu, maç istatistikleri ve kadro sinyallerini kullanır; sonuçları web arayüzü, REST API ve OpenAI biçimli bir sohbet endpoint'i üzerinden sunar.

## Özellikler

- **Beş tahmin modeli:** Rich 1X2, Elo 1X2, Pulse (Alt/Üst), Spectrum (gol aralığı) ve Sync (KG Var/Yok).
- **16 hedef lig ve UEFA karşılaşmaları:** ligler arası Elo düzeltmesi ve takım eşleştirme.
- **Maç seçimi:** gelecek fikstürleri listeleme, takım arama, lig filtresi ve manuel maç girişi.
- **Kadro desteği:** ESPN üzerinden resmi/tahmini kadro, yedek derinliği ve özel kadro seçiminin tahmine etkisi.
- **Kullanıcı hesabı:** giriş/kayıt, günlük tahmin kotası ve SQLite üzerinde tahmin geçmişi.
- **Zaman kesimli özellikler:** maçtan 24 saat ve 45 dakika önceki kesimlere göre geçmiş veri seçimi.
- **Deney altyapısı:** DuckDB/Parquet, walk-forward değerlendirme, kalibrasyon, bootstrap ve model geçiş kontrolleri.

## Kurulum

Python **3.10 veya üzeri** gerekir. Dağıtım yapılandırmasında Python 3.12 kullanılır. Komutları depo kökünde çalıştırın.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Alternatif olarak `uv` ile:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .
```

Temel bağımlılıklar: NumPy, pandas, SciPy, scikit-learn, LightGBM, joblib, DuckDB ve PyArrow. Arayüz statik HTML/CSS/JavaScript kullanır; Node.js derleme adımı yoktur.

## Web uygulamasını çalıştırma

```bash
python scripts/run_server.py --host 127.0.0.1 --port 8000
```

- Tanıtım sayfası: `http://127.0.0.1:8000/` — kısa, statik giriş; API veya model hazırlığını beklemez.
- Tahmin uygulaması: `http://127.0.0.1:8000/app`
- API kökü: `http://127.0.0.1:8000/v1`
- Sağlık durumu: `http://127.0.0.1:8000/health`

Sunucu portu açtıktan sonra veriyi ve modelleri arka planda hazırlar. `/health` yanıtındaki `status`, başlangıç sırasında `initializing`, başarılı yüklemeden sonra `ok`, hata durumunda `error` olur. Endpoint hata halinde de HTTP 200 döndürdüğünden gövdedeki `status` ve `error` alanlarını kontrol edin.

```bash
python scripts/run_server.py \
  --data-dir data \
  --artifacts-dir artifacts \
  --train-from-season 2020/21 \
  --host 127.0.0.1 \
  --port 8000
```

### Veri ve model yükleme

1. Resolver, `data/parquet_lake` altındaki `fixture_version` ve `team_match` tabloları varsa onları okur; aksi halde `data/maclar.csv` kullanır.
2. Servis `artifacts/serving_models.joblib` içindeki modelleri yükler.
3. Eksik modeller varsa mevcut geçmiş verisiyle eğitir ve bundle dosyasını günceller. Bu nedenle ilk hazırlık daha uzun sürebilir; model dizininin yazılabilir olması gerekir.

`data/maclar.csv` ve `artifacts/serving_models.joblib` depoda izlenir. Veri veya model değiştirirken, eski Parquet dosyalarının yeni CSV'nin önüne geçebileceğini ve mevcut bundle'ın veri güncellenince otomatik olarak bütünüyle yeniden eğitilmediğini dikkate alın.

## Görsel kimlik

Kitsune'nin çokgen tilki simgesi ve küçük harfli **kitsune** yazısı, turuncu/krem/mürekkep paletini kullanır. Landing sayfası ve tahmin uygulaması koyu mürekkep zemin, krem metin ve turuncu vurgularla koyu tema kullanır.

| Renk | Kod | Kullanım |
| --- | --- | --- |
| Turuncu | `#E8642C` | Logo, ana eylemler ve vurgular |
| Krem | `#FBF3E8` | Logo detayı ve koyu tema metinleri |
| Koyu mürekkep | `#14110F` | Landing ve uygulama zemini |

Logo `web/pages/logo.svg`, uygulama simgesi `web/pages/favicon.svg`, beş modele ait simgeler `web/pages/model-icons/` içindedir. Landing modelleri birer kısa açıklamayla listeler; aynı simgeler uygulamada model sekmelerinde ve tahmin özetlerinde kullanılır. Space Grotesk yazı tipi Latin ve Türkçe karakterleri destekleyen Latin-ext dosyalarıyla yerelden sunulur; font lisansı `web/pages/fonts/OFL.txt` dosyasındadır. Her iki sayfanın koyu tema değişkenleri ortak `styles.css` içinde tanımlanır; landing düzeni `landing.css` içinde yer alır.

## Modeller

| Model | Model kimliği | Çıktı |
| --- | --- | --- |
| Kitsune Rich v1 | `kitsune-rich-v1` | Elo ve genişletilmiş form özellikleriyle 1X2; kadro olasılık düzeltmesi |
| Kitsune Elo v1 | `kitsune-elo-v1` | Lig gücüne göre düzeltilmiş Elo tabanlı 1X2 |
| Kitsune Pulse v1 | `kitsune-pulse-v1` | Maç toplamında 1.5/2.5/3.5/4.5; ev ve deplasman takımında 0.5/1.5 Alt/Üst |
| Kitsune Spectrum v1 | `kitsune-spectrum-v1` | Ayrık gol bantları ve örtüşebilen popüler gol aralıkları |
| Kitsune Sync v1 | `kitsune-sync-v1` | Karşılıklı gol: KG Var / KG Yok |

Eski Alt/Üst, Gol Aralığı ve KG Var/Yok model kimlikleri sohbet isteklerinde geriye uyumluluk için kabul edilir; yanıtlar yeni kimlikleri kullanır. Önceden kaydedilmiş tahmin geçmişleri okunurken de yeni kimliklere dönüştürülür.

Rich model LightGBM kullanır; kodda scikit-learn HistGradientBoosting alternatifi bulunur. Deney altyapısında ayrıca sınıf frekansı, lojistik regresyon, Dixon–Coles, piyasa düzeltmesi ve kalibrasyon bileşenleri vardır. Deneydeki her özellik ailesi veya kalibrasyon adımı web servisinde otomatik olarak kullanılmaz.

İç 1X2 sınıf sırası **`A, D, H`** (deplasman, beraberlik, ev sahibi) şeklindedir. API alanları `p_away`, `p_draw`, `p_home` olarak adlandırılır. Gösterilen adil oranlar model olasılıklarından türetilir.

## Lig kapsamı

| Kod | Lig |
| --- | --- |
| `T1` | Süper Lig |
| `E0` / `E1` | Premier League / Championship |
| `D1` / `D2` | Bundesliga / 2. Bundesliga |
| `SP1` / `SP2` | La Liga / La Liga 2 |
| `I1` / `I2` | Serie A / Serie B |
| `F1` / `F2` | Ligue 1 / Ligue 2 |
| `N1` | Eredivisie |
| `P1` | Primeira Liga |
| `B1` | Pro League |
| `SC0` | Scottish Premiership |
| `G1` | Greek Super League |

UEFA fikstürleri `UCL`, `UEL` ve `UECL` kodlarıyla desteklenir. Veri modelinde yükselme geçmişi, kupalar ve milli maçlar için ek destek yarışması kodları da bulunur. Canlı fikstür/kadro kapsamı dış sağlayıcıdaki veri bulunabilirliğine bağlıdır.

## REST API

| Yöntem | Endpoint | İşlev |
| --- | --- | --- |
| GET | `/health` | Hazırlık durumu, maç/takım sayıları ve model kimlikleri |
| GET | `/v1/models` | Model listesi ve açıklamaları |
| GET | `/v1/teams?league=T1&q=galata` | Takım arama |
| GET | `/v1/fixtures?league=T1&days=14` | Yaklaşan karşılaşmalar |
| GET | `/v1/lineup` | Maç/takım parametrelerine göre kadro bilgisi |
| POST | `/v1/predict` | Beş modelin tahmini; kota tüketimi ve geçmiş kaydı |
| POST | `/v1/chat/completions` | Maç isteğini sohbet biçiminde işleme |
| POST | `/v1/auth/register` | Kullanıcı oluşturma |
| POST | `/v1/auth/login` | Oturum açma |
| POST | `/v1/auth/logout` | Oturumu kapatma |
| GET | `/v1/auth/status` | Kullanıcı, kota ve geçmiş bilgisi |
| GET | `/v1/history` | Kullanıcının veya misafirin tahmin geçmişi |

### Tahmin örneği

```bash
curl http://127.0.0.1:8000/v1/predict \
  -H 'Content-Type: application/json' \
  -H 'X-Guest-Id: readme-demo' \
  -d '{
    "home": "T1:galatasaray",
    "away": "T1:fenerbahce",
    "league_code": "T1",
    "horizon": "T-45m",
    "allow_fetch": false,
    "include_lineup": false
  }'
```

`home` ve `away` zorunludur. `kickoff_utc` verilmezse başlangıç zamanı mevcut UTC zamandan 24 saat sonrası kabul edilir. Gerçek maçlar için ISO 8601 biçiminde, saat dilimli `kickoff_utc` gönderin. `allow_fetch: false` dışarıdan eksik veri tamamlamayı kapatır; yukarıdaki örnek kadro çağrısını da kapatır.

Yanıtın ana alanları `match_info`, `models`, `key_features`, `lineup`, `quota` ve `history_id` şeklindedir. Resmi maç/kadro eşleştirmesi için `event_id`, `espn_league_slug`, `home_espn_id`, `away_espn_id`; özel seçimler için `custom_lineup` kullanılabilir.

### OpenAI biçimli sohbet

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kitsune-rich-v1",
    "messages": [
      {"role": "user", "content": "Galatasaray vs Fenerbahce"}
    ]
  }'
```

Bu endpoint mesajdan maç bilgilerini ayrıştırıp tahminleri metne dönüştürür; bir dil modeli çalıştırmaz. `stream: true` için SSE yanıtı vardır. OpenAI API'sinin tamamını uygulamaz. Mevcut sohbet yolu, `/v1/predict` üzerindeki kota tüketimi ve geçmiş kaydını uygulamaz.

## Hesaplar, kota ve kalıcı depolama

| Rol | Günlük tahmin hakkı |
| --- | --- |
| Misafir | 3 |
| Üye | 20 |
| Admin | 9999 |

Kota günleri **UTC** üzerinden hesaplanır. Giriş/kayıt isteklerinde `username` ve `password` gönderilir; dönen oturum token'ı sonraki isteklerde `Authorization: Bearer <token>` veya `X-Session-Token` başlığıyla kullanılır. Arayüz oturum token'ını ve misafir kimliğini localStorage'da tutar.

Varsayılan SQLite dosyası `data/kitsune_app.sqlite` olup kullanıcıları, oturumları, günlük kullanımı ve tahmin geçmişini saklar.

| Ortam değişkeni | Amaç |
| --- | --- |
| `KITSUNE_DB_PATH` | SQLite için özel dosya yolu; kalıcı volume kullanırken ayarlayın |
| `KITSUNE_ADMIN_USER` | Başlangıçta hazırlanacak admin kullanıcı adı |
| `KITSUNE_ADMIN_PASS` | Admin parolası; kullanıcı adıyla birlikte verilmelidir |

Ortam değişkenlerini süreç veya hosting ayarlarından verin; uygulama `.env` dosyasını otomatik yüklemez. Parolaları, oturum verilerini ve yerel DB'yi Git'e eklemeyin. Misafir kotası istemcinin gönderebildiği kimliğe dayanır; bağımsız bir kötüye kullanım engelleme mekanizması değildir.

## Veri indirme

```bash
# Pilot kapsam: T1, E0 ve E1; UEFA verilerini hariç tutar.
python scripts/fetch_football_data.py \
  --pilot-only --no-include-uefa \
  --start-year 2020 --end-year 2026 \
  --out-dir /tmp/kitsune-pilot-data
```

Tüm hedef ligler için `--pilot-only` seçeneğini kaldırın. `--leagues T1 E0` ile kapsamı seçebilir, `--refresh` ile önbelleği yenileyebilirsiniz. Kaynaklar Football-Data.co.uk, footballcsv GitHub aynası, xgabora ve UEFA arşivlerini içerir; varsayılan akış aynayı kullanır. Ham veri/önbellek ve birleşik `maclar.csv`, çıktı dizininde tutulur. İndirilen veriyle sunucuyu başlatmak için aynı dizini `--data-dir` olarak verin.

## Komut satırından tek maç tahmini

```bash
python scripts/predict_match.py \
  --home 'T1:galatasaray' \
  --away 'T1:fenerbahce' \
  --kickoff '2026-11-24T20:00:00Z' \
  --league T1 \
  --horizon T-45m \
  --no-fetch
```

Tarihi hedef maça göre değiştirin. CLI, hedef kesiminden önce bitmiş maçlarla eğitim yapar; web servisindeki hazır bundle yükleme akışından farklı olarak çağrı sırasında modelleri eğitir.

## Testler ve deneyler

```bash
python -m pytest -q

# Sentetik veriyle deney; servis modelinden ayrı çıktı dizini.
python scripts/run_experiments.py \
  --mode synthetic --out-dir /tmp/kitsune-synthetic-experiment

# Birleşik gerçek veriyle deney.
python scripts/run_experiments.py \
  --mode maclar-csv --csv-path data/maclar.csv \
  --out-dir /tmp/kitsune-real-experiment
```

`csv-dir` modu, `--data-dir` altında `<lig>_<sezon>.csv` dosyalarını da kabul eder. Deneyler `experiment_summary.json`, Parquet tabloları ve örnek tahmin çıktıları üretir. Değerlendirme sezon bazlı walk-forward, log-loss, RPS, Brier, beraberlik kalibrasyonu ve blok bootstrap içerir. Model geçiş eşiği en az **0.003 log-loss iyileşmesi** ve ek regresyon kontrolleridir.

Testler; sınıf hizalama, veri sızıntısı, kesim sonrasında gelen kadro/istatistikler, ingestion/tekilleştirme, UEFA eşlemeleri, erteleme, API, auth/kota/geçmiş ve gol modellerini kapsar.

### Zaman kesimi ve değerlendirme sınırları

Özellik altyapısı `available_at <= cutoff_at` koşulunu uygular; canlı modda `first_seen_at` da kesimi aşmamalıdır. Hedef maç sonucu özelliklerden dışlanır ve saat bilgisi eksik geçmiş maçlarda güvenli günlük UTC kesimi kullanılır.

Bununla birlikte web servisi mevcut model bundle'ını tarihsel hedefe göre yeniden eğitmez; canlı kadro yolu da tarihsel kesime ait snapshot garantisi vermez. Bu nedenle geçmiş tarihli bir API tahmini tek başına sızıntısız backtest sayılmaz. Tarihsel değerlendirme için eğitim dönemini ve veri bulunabilirliğini kontrol eden deney akışını kullanın. Depodaki eski deney çıktıları güncel servis modellerinin performans garantisi değildir.

## Proje yapısı

```text
web/
  server.py                  # HTTP rotaları ve statik dosya sunumu
  service.py                 # Model yaşam döngüsü ve tahmin servisi
  auth_store.py              # SQLite hesap, oturum, kota ve geçmiş
  pages/
    landing.html             # / — tanıtım sayfası
    landing.css              # Kısa tanıtım sayfasının stilleri
    app.html                 # /app — tahmin uygulaması
    app.js / app.css         # Uygulamanın davranışları ve stilleri
    shared.js / styles.css   # Ortak yardımcılar ve görsel bileşenler
    logo.svg / favicon.svg   # Tilki logosu ve uygulama ikonu
    model-icons/             # Rich, Elo, Pulse, Spectrum ve Sync SVG simgeleri
    fonts/                   # Yerel Space Grotesk ve OFL lisansı
src/kitsune/
  config.py                  # Ligler, ufuklar, sınıf sırası ve eşikler
  data/                      # Veri alımı, şema, zaman sözleşmesi, ESPN
  features/                  # Elo, form, takım çözümü, kadro ve bağlam
  models/                    # 1X2/gol modelleri, kalibrasyon, fallback
  evaluation/                # Metrikler, walk-forward ve geçiş kapıları
  pipeline/live.py           # Kesim tahmini, erteleme ve sonuç puanlama
scripts/                     # Sunucu, veri indirme, tahmin ve deney CLI'ları
tests/                       # Sözleşme, sızıntı ve entegrasyon testleri
data/                        # Geçmiş veri, Parquet, önbellek ve yerel DB
artifacts/                   # Servis modeli ve deney çıktıları
```

## Dağıtım

`render.yaml`, Render için kurulum ve başlatma komutlarını içerir. `Procfile`, aynı sunucu komutunu `PORT` üzerinden başlatır; `railpack.json`, Railway/Railpack ortamında LightGBM için `libgomp1` kurulumunu tanımlar.

```bash
pip install -e .
python scripts/run_server.py --host 0.0.0.0 --port "$PORT"
```

Dağıtımı depo kökünden çalıştırın; `web/` dizini ve veri/model dosyaları erişilebilir olmalıdır. Hesapların ve geçmişin yeniden dağıtımlarda korunması için `KITSUNE_DB_PATH` değerini kalıcı volume'daki bir dosyaya yönlendirin. HTTP sunucusu Python standart kütüphanesini kullanır; HTTPS ve dış erişim ayarları hosting/reverse proxy katmanında sağlanır. Yapılandırma dosyalarının varlığı aktif bir üretim dağıtımının doğrulandığı anlamına gelmez.
