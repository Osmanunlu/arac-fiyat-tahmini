from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

try:
    model = joblib.load('linear_regression_model.pkl')
    model_features = joblib.load('model_features.pkl')
    arac_listesi = joblib.load('arac_listesi.pkl')
    renk_listesi = joblib.load('renk_listesi.pkl') # Renkleri yükle
    print("✅ SİSTEM HAZIR: Web sitesi başlatılıyor...")
except:
    print("⚠️ HATA: Dosyalar eksik! Lütfen önce model_egitimi.py çalıştırın.")

def uzman_yorumu(degisen, boyali, km, yil):
    yorumlar = []
    durum = "Temiz"
    
    if degisen == 0 and boyali == 0:
        yorumlar.append("💎 HATASIZ: Araçta değişen veya boya yok. Çok değerli.")
        durum = "Mükemmel"
    elif degisen > 2:
        yorumlar.append("⚠️ RİSKLİ: 3'ten fazla değişen parça var. Şase kontrolü şart.")
        durum = "Riskli"
    
    yas = 2025 - yil
    if yas > 0 and (km / yas) > 40000:
        yorumlar.append("🚕 YORGUN: Yıllık km ortalaması çok yüksek.")
        if durum != "Riskli": durum = "Dikkat"

    if not yorumlar:
        yorumlar.append("✅ STANDART: Araç yaşına göre normal kondisyonda.")
        
    return yorumlar, durum

@app.route('/')
def welcome():
    return render_template('welcome.html')

@app.route('/analiz')
def analysis():
    return render_template('index.html', arac_listesi=arac_listesi, renk_listesi=renk_listesi)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        veriler = request.form
        secilen_arac = veriler['tam_ad']
        
        data = pd.DataFrame(0, index=[0], columns=model_features)
        
        data['yil'] = int(veriler['yil'])
        data['kilometre'] = float(veriler['kilometre'])
        data['degisen_sayisi'] = float(veriler['degisen_sayisi'])
        data['boyali_sayisi'] = float(veriler['boyali_sayisi'])
        data['motor_gucu'] = float(veriler['motor_gucu'])
        data['motor_hacmi'] = float(veriler['motor_hacmi'])
        
        check_list = [
            'tam_ad_' + veriler['tam_ad'],
            'vites_tipi_' + veriler['vites_tipi'],
            'yakit_tipi_' + veriler['yakit_tipi'],
            'kasa_tipi_' + veriler['kasa_tipi'],
            'kimden_' + veriler['kimden'],
            'renk_' + veriler['renk']  # <-- YENİ: Renk Sütunu
        ]
        
        for col in check_list:
            if col in data.columns:
                data[col] = 1

        
        log_fiyat = model.predict(data)[0]
        fiyat = int(np.exp(log_fiyat))

       
        yorumlar, durum = uzman_yorumu(data['degisen_sayisi'][0], data['boyali_sayisi'][0], data['kilometre'][0], data['yil'][0])

        return render_template('index.html', 
                               fiyat_metni=f"{secilen_arac} ({veriler['renk']}) Değeri: {fiyat:,} TL",
                               uzman_yorumlari=yorumlar,
                               durum=durum,
                               arac_listesi=arac_listesi,
                               renk_listesi=renk_listesi)
    
    except Exception as e:
        return f"<h2 style='color:red; text-align:center;'>HATA: {e}</h2>"

if __name__ == "__main__":
    app.run(debug=True, port=5001)