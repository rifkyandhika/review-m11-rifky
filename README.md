# Review Paper dan GitHub: Deteksi Penyebar Berita Hoaks (*Fake News Spreaders*) di Media Sosial

**Nama:** Rifky Andhika Maulana  
**NPM:** 1052600045  
**Mata kuliah:** Implementasi AI – Pertemuan 11

---

## 1. Permasalahan

Penyebaran berita bohong (*hoax*) di media sosial sering kali berlangsung jauh lebih cepat daripada proses klarifikasi fakta secara manual. Memeriksa kebenaran setiap unggahan satu per satu membutuhkan waktu lama sehingga pendekatan alternatif yang lebih efisien adalah mendeteksi akun yang terindikasi kerap membagikan berita bohong (*fake news spreaders*) berdasarkan riwayat unggahannya. Dengan mengenali pola gaya bahasa dan kebiasaan menulis dari kumpulan unggahan terakhir seorang pengguna, sistem moderasi dapat memberi peringatan lebih awal sebelum misinformasi meluas.

**Jenis data:** teks

## 2. Referensi

| | |
|---|---|
| **Judul paper** | Fake News Spreaders Detection: Sometimes Attention Is Not All You Need |
| **Penulis & tahun** | Marco Siino, Elisa Di Nuovo, Ilenia Tinnirello, Marco La Cascia (2022) |
| **Jurnal / konferensi** | *Information* (MDPI), Vol. 13, Issue 9, Artikel 426 |
| **DOI / link paper** | https://doi.org/10.3390/info13090426 |
| **Repositori GitHub** | https://github.com/marco-siino/fake_news_spreaders_detection |

## 3. Metode

Penelitian ini membandingkan model **Deep Learning** dan **Machine Learning** klasik untuk mengklasifikasikan akun penyebar hoaks vs bukan penyebar hoaks. Pada kelompok Deep Learning, penulis menguji arsitektur **CNN** sederhana (*shallow CNN*), **Multi-CNN**, serta enam model berbasis *Transformer* yang mengandalkan mekanisme *self-attention* (**RoBERTa, ELECTRA, DistilBERT, XLNet, Longformer, dan BERT**). Sebagai pembanding dari Machine Learning klasik, digunakan **Support Vector Machine (SVM)** dengan kernel linear (`C = 1.0`) dan **Multinomial Naive Bayes**.

Arsitektur utama yang diusulkan adalah *shallow CNN* yang terdiri atas lapisan `TextVectorization`, `Embedding`, `Dropout`, satu lapisan `Conv1D` (32 filter konvolusi dengan lebar jendela 32 token, setara sekitar tiga tweet), `MaxPooling1D`, lapisan `Dense`, serta `GlobalAveragePooling1D`. Pilihan ini dilatarbelakangi oleh sifat data umpan media sosial yang pendek dan terpotong-potong antar-unggahan: jendela konvolusi lokal pada CNN mampu menangkap pola gaya penulisan dan pilihan kata khas penyebar hoaks tanpa memerlukan konteks wacana panjang sebagaimana arsitektur *Transformer*.

## 4. Alur Proses

1. **Data:** Penelitian menggunakan dataset **PFNSoT** (*Profiling Fake News Spreaders on Twitter*, PAN@CLEF2020) dalam dua bahasa, yakni **Inggris** dan **Spanyol**. Masing-masing bahasa memiliki kelas seimbang berisi **300 penulis latih** (150 penyebar hoaks dan 150 bukan penyebar hoaks) serta **200 penulis uji** (100 per kelas), dengan **100 tweet terakhir** untuk setiap penulis.
2. **Pra-pemrosesan:** Sebelum melatih model, penulis menganalisis korpus memakai *Sketch Engine* melalui uji *chi-square* ($\chi^2$), ekstraksi kata kunci (*keywords*), dan *Word Sketch*. Temuan menunjukkan bahwa akun penyebar hoaks pada data berbahasa Spanyol cenderung memakai huruf kapital berlebih dan salah eja sehingga huruf kapital dipertahankan saat pra-pemrosesan. Untuk masukan *shallow CNN*, kumpulan 100 tweet tiap penulis diubah menjadi vektor dengan batas panjang hingga **4.060 token** melalui lapisan `TextVectorization`.
3. **Pemodelan:** Seluruh model diuji pada Google Colab. Model *Transformer* pra-latih menjalani penyetelan halus (*fine-tuning*) selama **10 epoch** dengan `batch size = 1`, sedangkan *shallow CNN* dan *Multi-CNN* dilatih selama **100 epoch**. Setiap skenario Deep Learning dijalankan sebanyak **5 kali** dengan inisialisasi acak berbeda untuk mengambil nilai median akurasi.
4. **Evaluasi:** Evaluasi memakai metrik *Binary Accuracy* sesuai standar resmi PAN@CLEF2020. *Shallow CNN* mencatat hasil terbaik dengan median akurasi **0,715** (Inggris) dan **0,815** (Spanyol), atau rata-rata **0,77** (percobaan terbaik mencapai **0,760** di Inggris dan **0,820** di Spanyol). Capaian ini melampaui seluruh pembanding: **RoBERTa** (rata-rata **0,72**), **ELECTRA** dan **Naive Bayes** (**0,70**), **SVM**, **DistilBERT**, **XLNet**, dan **Longformer** (**0,69**), **BERT** (**0,68**), serta **Multi-CNN** (**0,61**).

## 5. Kelebihan

- Strategi pra-pemrosesan disusun berdasarkan bukti analisis linguistik korpus (misalnya keputusan mempertahankan huruf kapital), bukan sekadar aturan bawaan.
- Model *shallow CNN* yang relatif ringan mampu mengungguli enam model *Transformer* berukuran besar sekaligus mencatat variansi terendah pada data Spanyol ($\sigma = 0,005$).
- Penulis menyertakan analisis interpretabilitas pascapelatihan (*post-hoc*) untuk menelusuri jendela kata dan pola gramatikal yang memengaruhi keputusan model.
- Seluruh notebook eksperimen (`.ipynb`) dan arsip dataset PAN2020 tersedia lengkap dalam satu repositori GitHub sehingga mudah ditelusuri ulang.

## 6. Keterbatasan

- Kumpulan 100 tweet per pengguna bersifat terfragmentasi dan berpindah-pindah topik sehingga model berbasis *attention* seperti *Transformer* dan *Longformer* kesulitan membaca keterkaitan teks secara utuh.
- Penelusuran filter `Conv1D` memperlihatkan aktivasi tinggi pada topik tertentu (misalnya topik musik/video vs politik pada data Spanyol) sehingga berpotensi mengandung bias topik dari dataset.
- Sebagian dari 32 filter konvolusi aktif pada jendela token yang hampir sama (redundan), sedangkan pada data Inggris kosakata antarkelas banyak tumpang tindih sehingga akurasi seluruh model turun.
- Repositori GitHub acuan belum menyertakan berkas `LICENSE` secara eksplisit di direktori utama untuk mengatur ketentuan pemakaian ulang kode.

## 7. Insight

Ukuran model yang lebih besar dan mutakhir seperti *BERT* atau *RoBERTa* belum tentu menghasilkan akurasi tertinggi pada setiap masalah klasifikasi teks. Ketika data berupa rangkaian pesan singkat yang terpotong-potong dan penuh ciri gaya penulisan, model berparameter jauh lebih kecil seperti *shallow CNN*—atau bahkan metode klasik seperti *Naive Bayes* dan *SVM*—dapat bekerja lebih cepat sekaligus lebih akurat.

Untuk rencana **mini project** selanjutnya, arsitektur *shallow CNN* atau *Naive Bayes/SVM* pada paper ini menarik untuk saya adaptasi ke **data berita hoaks berbahasa Indonesia** (misalnya dari kompilasi *TurnBackHoax* / Mafindo). Karena pendekatan tersebut tidak bergantung pada model pra-latih bahasa Inggris maupun Spanyol, sistem dapat dilatih langsung pada korpus lokal sambil tetap memperhatikan mitigasi bias topik saat mengevaluasi hasil.

## 8. Uji Coba di Google Colab

**Notebook yang dicoba:** `FNS_NaiveBayes_ModelNB.ipynb` dari repositori `marco-siino/fake_news_spreaders_detection`.

![Hasil Uji Coba Google Colab](colab_uji_coba.png)

Saat notebook dijalankan di runtime Google Colab terbaru (**Python 3**, **TensorFlow `2.21.0`**, **T4 GPU**), muncul tiga kendala kompatibilitas dari kode tahun 2022 berikut langkah perbaikan yang saya coba:

1. **Galat impor pustaka lama (Sel 2):** Muncul `ModuleNotFoundError: No module named 'tensorflow.keras.layers.experimental'`. Saya menambahkan sel penyesuaian di atasnya untuk memetakan `tensorflow.keras.layers.experimental.preprocessing.TextVectorization` ke `tf.keras.layers.TextVectorization` sehingga impor berhasil.
2. **Tautan unduh dataset tidak ditemukan (Sel 5):** Muncul `Exception: URL fetch failure on https://drive.google.com/uc?export=download&id=19ZcqEv88euKB71HfAWjTGN3uCKp2qsfP: 404 -- Not Found`. Saya menambahkan sel `!git clone https://github.com/marco-siino/fake_news_spreaders_detection.git` lalu mengekstrak langsung arsip zip dari folder `dataset/`. Sel praproses berikutnya berjalan lancar dan membaca 300 data latih serta 200 data uji per bahasa.
3. **Aturan baru argumen `compile` di Keras 3 (Sel 22 dan 23):** Muncul `ValueError: Expected 'metrics' argument to be a list, tuple, or dict`. Sebagai alternatif uji cepat di bagian bawah notebook (Sel 24), saya melatih dan menguji `MultinomialNB` langsung memakai keluaran vektorisasi `vectorize_layer_es` dan `vectorize_layer_en`, dengan hasil akurasi latih **1,0** dan akurasi uji **0,475** (Spanyol) serta akurasi latih **0,9833** dan akurasi uji **0,45** (Inggris).

## 9. Sumber

1. Siino, M., Di Nuovo, E., Tinnirello, I., & La Cascia, M. (2022). Fake News Spreaders Detection: Sometimes Attention Is Not All You Need. *Information*, 13(9), 426. https://doi.org/10.3390/info13090426
2. Repositori Fake News Spreaders Detection: https://github.com/marco-siino/fake_news_spreaders_detection
