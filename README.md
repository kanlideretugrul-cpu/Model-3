# CE491 DamageAI — Model 2 (SDNET2018 + DeepCrack + MRDenseNet)

## GitHub / Streamlit
1. ZIP'i çıkarın; içindeki `app.py`, Python dosyaları, requirements.txt, `.streamlit` ve `model` klasörünü yeni **Private** GitHub deposunun köküne yükleyin (ZIP'i tek dosya olarak yüklemeyin).
2. Streamlit Community Cloud > Create app: repo, main, `app.py`, Python 3.12.
3. Secrets / Supabase gerekmez. Üç orijinal MRDenseNet ImageNet CNN ağırlığı önceki uygulamadaki gibi otomatik alınır ve tensor hash ile doğrulanır. Gerekirse daha önce verilen Model1B_Agirliklar.zip içindeki `model/backbones` klasörünü bu depoya ekleyin.
4. SDNET ve DeepCrack eğitilmiş ağırlıkları pakete gömülüdür. DeepCrack .part000, .part001, .part002 dosyalarını yeniden adlandırmayın; uygulama birleştirir ve SHA-256 ile kontrol eder. Tüm tekil dosyalar GitHub tarayıcı yükleme sınırının altındadır.
5. `model/reports/test_selected_confusion_matrix.csv` doğru rapor ismidir. Eksik rapor dosyası sayfayı durdurmaz.

## Sayfalar
- Hasar tespiti: Fotoğraf ve isteğe bağlı manuel ölçüm. SDNET yama taraması ve DeepCrack segmentasyonu bağımsız yapılır. Referans mm ve px değerleri aynı düzlemde, perspektifi düzeltilmiş gerçek ölçümden gelmelidir. 1600 px uzun kenar üzerindeki fotoğraflar çatlak modülünde küçültülür ve mm ölçümü devre dışı kalır; yakın çekim/kırpım kullanın. Otomatik mm adayını yalnızca maskeyi inceleyerek ve yapısal beton çatlağı olduğunu onaylayarak deneysel sınıf kontrolüne sokabilirsiniz. Manuel ölçüm varsa önceliklidir.
- Model doğruluk analizi: Üç bileşenin özgün raporları ayrı; birleşik model için yeni tekli/toplu test. Excel veya CSV: `foto_id`, `hasar_sinifi`, opsiyonel `catlak_genisligi_mm`, `referans_mm`, `referans_px`, `beton_catlagi_onayli` (evet/hayır). İlk iki sütun zorunlu. Toplu otomatik ölçüm yalnızca doğrulanmış ölçek ve beton çatlağı olan satırlar için deneysel sonuç üretir. Toplu test CPU üzerinde işlem yükü oluşturabilir; önce 5–10 fotoğraf deneyin. Ölçüm adayına uygun olmayan fotoğraflar Model 1B sonucuna döner. MAE/RMSE yalnızca eşleşen manuel/otomatik ölçümler için.
- Bilinen tam piksel kopyaları (eğitim/validasyon) dışlanır; farklı kırpımlar, açılar ve aynı bina otomatik olarak bulunmaz. Eski testler model geliştirmesinde incelendiğinden yeni bağımsız saha verisiyle nihai doğrulama gerekir.

## Bilimsel sınırlamalar
SDNET skoru kalibre edilmiş olasılık değildir ve segmentasyonu engellemez. Segmentasyon sıva/beton ayrımı yapmaz. Genişlik 2× uzaklık dönüşümü ile deneysel ölçülür; ince çatlaklar, maske hataları, perspektif, yetersiz çözünürlük ve dallanmalar hataya yol açabilir. Otomatik aday kullanılabilirlik filtreleri deneysel, doğrulanmış belirsizlik sınırı değildir. O–D hasar sınıfı resmi karar değildir. D ve değerlendirilemez sonuçlar korunur. Yeni birleşik modelin doğruluğu henüz ölçülmemiştir.
Özgün DeepCrack çalışması: https://github.com/yhlleo/DeepCrack (ticari olmayan araştırma/eğitim koşullarına uyun). SDNET2018: https://doi.org/10.15142/T3TD19.
