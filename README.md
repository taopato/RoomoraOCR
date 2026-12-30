# Roomora OCR

Roomora'da Türkçe market fişlerini okumak için kullanılan FastAPI servisi. RapidOCR ve PP-OCRv5 Latin modeli servisin çalıştığı makinede görselden metni, ürün satırlarını, fiyatları ve fiş toplamını çıkarır. Kullanıcı, Roomora'da okunan kalemleri kontrol edip ev üyelerine paylaştırabilir.

## Fiş nasıl okunuyor?

```mermaid
flowchart LR
    Backend["Roomora Backend"] -->|"POST /scan · görsel"| Api["FastAPI"]
    Api --> Model["RapidOCR · OpenCV"]
    Model --> Parse["Satır, adet, fiyat ve indirim eşleme"]
    Parse -->|"Kalemler, toplam ve konumlar"| Backend
```

Servis önce orijinal görseli okur. Gerektiğinde yönü düzeltilmiş veya kontrastı artırılmış bir sürümü de deneyip fiş alanlarına göre sonucu seçer. Ayrıştırıcı Türkçe tutarları, miktar ve indirim satırlarını işler. Kalemlerin görsel üzerindeki konumları da yanıta eklenir.

Backend bu servisi öncelikli OCR kaynağı olarak kullanır. Backend'de bir OCR.space anahtarı tanımlıysa, yerel servis kullanılabilir bir sonuç veremediğinde o sağlayıcıya geçebilir.

## Kullanılanlar

| Alan | Teknoloji |
| --- | --- |
| Servis | Python 3.12, FastAPI, Uvicorn |
| Metin okuma | RapidOCR, PP-OCRv5 Latin modeli, ONNX Runtime |
| Görüntü işleme | OpenCV, NumPy |
| Yayın | Docker, GitHub Actions |

## Çalıştırma

```bash
docker build -t roomora-ocr .
docker run --rm -p 127.0.0.1:8008:8008 roomora-ocr
```

Python 3.12 ile geliştirmek için ayrı bir sanal ortam açıp bağımlılıkları yükleyin. Kullanılan model ve Python sürümü [Dockerfile](Dockerfile) içinde tanımlıdır.

```bash
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8008
```

```bash
curl http://127.0.0.1:8008/health
curl -F "file=@receipt.jpg" http://127.0.0.1:8008/scan
```

## Test

```bash
python -m unittest discover -s tests -v
```

Ayrıştırma doğruluğunu kendi örneklerinizle karşılaştırmak için [benchmark kılavuzuna](benchmarks/README.md) bakın.

[Roomora Backend](https://github.com/taopato/RoomoraBackend) · [Roomora Mobile](https://github.com/taopato/RoomoraMobile)
