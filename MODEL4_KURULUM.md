# Model 4 — Kategori 1 araştırma prototipi

Bu dal Model 3A ağırlıklarını değiştirmez. Resmî hasar veya kullanım/giriş kararı üretmez.

1. CE491-DamageAI-Model4 adlı yeni Supabase projesinde SQL Editor içinde supabase_setup.sql dosyasını bir kez çalıştırın. Özel bucket ve üç yeni tablo oluşturur, eski tabloları değiştirmez.
2. Streamlit Cloud'da ayrı uygulama oluşturun: repository Model-3, branch model-4-kategori-1, main file app.py, Python 3.12.
3. Önce Streamlit uygulamasının paylaşım ayarını Private yapın ve ekip üyelerini e-postayla davet edin. Ayrı uygulama parolası yoktur. Özel erişimi doğruladıktan sonra Advanced settings / Secrets içine aşağıdaki alanları ekleyin. Gerçek anahtarları GitHub'a yüklemeyin.
    
    SUPABASE_URL = "https://PROJE.supabase.co"
    SUPABASE_SECRET_KEY = "sb_secret_..."
    CE491_PRIVATE_APP_CONFIRMED = true

CE491_PRIVATE_APP_CONFIRMED bir erişim kontrolü değildir; dağıtım yöneticisinin özel uygulama ayarını doğruladığını belirtir. Uygulamayı herkese açık yapmadan önce bu ayarı ve API anahtarını kaldırın. Herkese açık şifresiz demo yalnızca kayıt olmadan kullanılmalıdır. Eski projeler için SUPABASE_SERVICE_ROLE_KEY alternatif olarak desteklenir. Ekip üyeleri aynı ortak kayıtları görür; üretimde kullanıcı bazında yetki gerekir. Fotoğraflar özel bucket'ta saklanır. Hassas gerçek bina bilgilerini izinsiz yüklemeyin. Supabase bağlantı hatalarında kayıt başarısı varsayılmaz.

4. Yerel test: python -m unittest test_building_rules -v
5. Örnek sahte bina oluşturun; aynı eleman koduyla iki farklı fotoğraf kaydedin, bina sayımında tek eleman olmasını kontrol edin. Onaylı sınıfları girin. Bina ekranındaki dış inceleme alanlarına ölçülmüş değerler girin; ölçülmediyse boş bırakın. İç inceleme yalnızca yetkili, güvenli ve eksiksiz değerlendirmede kullanılmalıdır.

Kaynak: Kullanıcının yüklediği EK-1, 22.06.2025, Tablo 1.1, Bölüm 2.2.1 ve 2.2.2.1, Şekil 2.8. 600 m² ve 01.01.2011 eşitlik durumları uzman kontrolüne ayrılmıştır. Birden fazla dış bulgu biliniyorsa en ağır bulgu önceliklidir. Kat seçimi ve kapsamın doğrulanması kullanıcıya aittir.

Doğruluk ekranı otomatik Model 3A adayını ölçer; kullanıcı onaylı bina veya eleman kararlarının doğruluğu değildir. Oturumdaki sonuçları CSV olarak indirin. Eğitim geçmişi tümüyle doğrulanmadan bağımsız saha testi olarak sunmayın.
