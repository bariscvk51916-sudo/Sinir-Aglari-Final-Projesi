#  Food-11 Image Classification using CNN

## Projemin Özeti
Bu projemiz, **Sinir Ağları (Neural Networks)** dersi final projesi kapsamında geliştirildi. Projemizin temel amacı, derin öğrenme (Deep Learning) yöntemlerini kullanarak 11 farklı yemek kategorisini görseller üzerinden otomatik olarak sınıflandıran bir yapay zeka modeli geliştirmesidir.

Geliştirdiğimiz bu model; **PyTorch** kütüphanesi kullanılarak, veri artırma (data augmentation) teknikleri ve özelleştirilmiş bir CNN mimarisi ile eğitildi.

##  Veri Seti (Dataset)
Projede literatürde yaygın olarak kullanılan **Food-11** veri seti tercih edildi.
* **Veri Kaynağı:** Kaggle - Food-11 Image Dataset
* **Toplam Kategori:** 11
* **Sınıflar:**
  1. Bread (Ekmek)
  2. Dairy (Süt Ürünleri)
  3. Dessert (Tatlı)
  4. Egg (Yumurta)
  5. Fried Food (Kızartma)
  6. Meat (Et)
  7. Pasta (Makarna)
  8. Pizza
  9. Rice (Pirinç/Pilav)
  10. Seafood (Deniz Ürünleri)
  11. Soup (Çorba)

* **Ön İşleme:** Tüm görseller `128x128` piksel boyutuna getirilmiş ve `Normalize((0.5,), (0.5,))` işlemi ile tensör formatına dönüştürülmüştür.

## Model Mimarisi (CNN)
Projede görüntü sınıflandırma başarısı yüksek olan **Konvolüsyonel Sinir Ağı (CNN)** mimarisi kullanılmıştır. Modelin katman yapısı şu şekildedir:

1.  **Giriş Katmanı:** 128x128 piksel, 3 Kanal (RGB).
2.  **Konvolüsyon Blokları (3 Adet):**
    * `Conv2d`: Görüntüden kenar, doku ve şekil özelliklerini çıkarır.
    * `ReLU`: Modelin doğrusal olmayan (non-linear) ilişkileri öğrenmesini sağlar.
    * `MaxPool2d`: Görüntü boyutunu yarıya indirerek işlem yükünü azaltır ve önemli özellikleri belirginleştirir.
3.  **Tam Bağlantı (Fully Connected) Katmanları:**
    * `Flatten`: 2D matris verisini tek boyutlu vektöre çevirir.
    * `Linear`: Sınıflandırma işlemini yapar.
    * `Dropout (0.5)`: Eğitim sırasında nöronların %50'sini rastgele kapatarak modelin ezber yapmasını (overfitting) engeller.

## Projemin Sonuçları

Model **5 Epoch** boyunca eğitilmiş ve eğitim süreci sonucunda aşağıdaki Başarı (Accuracy) ve Kayıp (Loss) grafikleri elde edilmiştir:

![Model Sonuç Grafiği]()

* **Eğitim Kaybı (Loss):** Epoch sayısı arttıkça düşüş eğilimi göstermiştir, bu da modelin öğrendiğini kanıtlar.
* **Test Başarısı:** Model, hiç görmediği test verisi üzerinde başarılı bir sınıflandırma oranı yakalamıştır.

## 🛠 Kurulum ve Çalıştırma

Projeyi yerel makinenizde çalıştırmak için:

1.  Gerekli kütüphaneleri yükleyin:
    ```bash
    pip install torch torchvision matplotlib
    ```
2.  Veri setini proje dizinine `dataset` klasörü olarak ekleyin.
3.  Eğitimi başlatın:
    ```bash
    python main.py
    ```

---
*Bu proje Sinir Ağları dersi kapsamında [Barış Çevik] tarafından hazırlanmıştır.*no: 22430070008