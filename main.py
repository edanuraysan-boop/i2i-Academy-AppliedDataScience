import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# 2. Veri Setini Yükleme

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)

y = data.target

print("Veri seti başarıyla yüklendi.\n")

print("Veri setinin ilk 5 satırı:")
print(X.head())

# Veri setini inceleme

print("\nVeri Seti Bilgileri")
print("-" * 30)

print("Satır ve sütun sayısı:", X.shape)

print("\nEksik veri sayısı:")
print(X.isnull().sum())

print("\nHedef değişkenler:")
print(data.target_names)

# Eğitim ve test verisini ayırma

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nEğitim ve test verisi başarıyla oluşturuldu.")
print("Eğitim verisi boyutu:", X_train.shape)
print("Test verisi boyutu:", X_test.shape)

# Feature scaling uygulama

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling başarıyla uygulandı.")
print("Ölçeklendirilmiş eğitim verisi boyutu:", X_train_scaled.shape)
print("Ölçeklendirilmiş test verisi boyutu:", X_test_scaled.shape)

# Logistic Regression modelini eğitme

logistic_model = LogisticRegression(max_iter=1000)

logistic_model.fit(X_train_scaled, y_train)

y_pred = logistic_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
matrix = confusion_matrix(y_test, y_pred)

print("\nLogistic Regression Sonuçları")
print("-" * 30)
print("Accuracy Score:", accuracy)

print("\nConfusion Matrix:")
print(matrix)

# Random Forest modelini eğitme

random_forest_model = RandomForestClassifier(random_state=42)

random_forest_model.fit(X_train_scaled, y_train)

y_pred_rf = random_forest_model.predict(X_test_scaled)

accuracy_rf = accuracy_score(y_test, y_pred_rf)
matrix_rf = confusion_matrix(y_test, y_pred_rf)

print("\nRandom Forest Sonuçları")
print("-" * 30)
print("Accuracy Score:", accuracy_rf)

print("\nConfusion Matrix:")
print(matrix_rf)

# Modelleri karşılaştırma

print("\nModel Karşılaştırması")
print("-" * 30)

print("Logistic Regression Accuracy:", accuracy)
print("Random Forest Accuracy:", accuracy_rf)

if accuracy > accuracy_rf:
    print("\nBu veri setinde Logistic Regression daha başarılı sonuç vermiştir.")
elif accuracy_rf > accuracy:
    print("\nBu veri setinde Random Forest daha başarılı sonuç vermiştir.")
else:
    print("\nİki model de aynı accuracy değerini vermiştir.")