import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

print("\n--- 1. VERİ HAZIRLANIYOR (RENK DAHİL) ---")

try:
    df = pd.read_csv("veri_seti_temizlenmis.csv")
except:
    print("HATA: 'veri_seti_temizlenmis.csv' dosyası yok!")
    exit()

if 'id' in df.columns: df.drop('id', axis=1, inplace=True)

cols_num = ['fiyat', 'yil', 'kilometre', 'degisen_sayisi', 'boyali_sayisi', 'motor_gucu', 'motor_hacmi']
for col in cols_num:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

df.dropna(subset=['fiyat', 'yil', 'kilometre'], inplace=True)
df = df[df['fiyat'] > 1000]
df = df[df['kilometre'] >= 0]

df['tam_ad'] = df['marka'].astype(str) + " " + df['seri'].astype(str) + " " + df['model'].astype(str)
df['tam_ad'] = df['tam_ad'].str.strip()

counts = df['tam_ad'].value_counts()
df = df[~df['tam_ad'].isin(counts[counts < 5].index)]
df.reset_index(drop=True, inplace=True)


renk_listesi = sorted(df['renk'].astype(str).unique().tolist())
joblib.dump(renk_listesi, 'renk_listesi.pkl')
print(f"   -> {len(renk_listesi)} farklı renk sisteme eklendi.")



kategorik = ['vites_tipi', 'yakit_tipi', 'kasa_tipi', 'kimden', 'tam_ad', 'renk']
df = pd.get_dummies(df, columns=kategorik, drop_first=True)


X = df.drop(['fiyat', 'marka', 'seri', 'model'], axis=1, errors='ignore')
y = np.log(df['fiyat'])


imputer = SimpleImputer(strategy='constant', fill_value=0)
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)


mask = np.isfinite(y)
X = X[mask]
y = y[mask]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("--- 2. MODEL EĞİTİLİYOR ---")
model = LinearRegression()
model.fit(X_train, y_train)


print("--- 3. PERFORMANS TESTİ YAPILIYOR ---")
y_pred_log = model.predict(X_test)
y_pred_real = np.exp(y_pred_log)
y_test_real = np.exp(y_test)

r2 = r2_score(y_test_real, y_pred_real)
mae = mean_absolute_error(y_test_real, y_pred_real)

print("\n" + "="*50)
print(f"🏆  MODELİN BAŞARI RAPORU (RENKLİ)  🏆")
print("="*50)
print(f"📊  R-KARE ($R^2$) DEĞERİ :  %{r2*100:.2f}")
print(f"📉  ORTALAMA HATA PAYI   :  {int(mae):,} TL")
print("="*50 + "\n")
# --------------------------------

print("--- 4. DOSYALAR KAYDEDİLİYOR ---")
joblib.dump(model, 'linear_regression_model.pkl')
joblib.dump(X.columns.tolist(), 'model_features.pkl')

arac_listesi = [col.replace('tam_ad_', '') for col in X.columns if 'tam_ad_' in col]
arac_listesi = sorted(arac_listesi)
joblib.dump(arac_listesi, 'arac_listesi.pkl')

print("✅ İŞLEM TAMAM! Renk modülü başarıyla entegre edildi.")