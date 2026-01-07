import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
import time
import os

# 1. AYARLAR
# ---------------------------------------------------------
# İşlemciyi seçiyoruz
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Çalışma Ortamı: {device} (Eğitim başlıyor...)")

# Hiperparametreler (Ayarlar)
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 5  # Test için 5 yaptık. Vaktin varsa bunu 10 yapabilirsin.
IMG_SIZE = (128, 128) # Resim boyutu
DATA_PATH = './dataset'

# 2. VERİ HAZIRLIĞI
# ---------------------------------------------------------
print("⏳ Veriler hazırlanıyor...")

# Resimleri küçült, tensöre çevir ve normalize et
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# Veri setini yükle
full_dataset = ImageFolder(root=DATA_PATH, transform=transform)
classes = full_dataset.classes
print(f"✅ Tespit Edilen Sınıflar: {classes}")

# %80 Eğitim, %20 Test olarak ayır
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"📊 Toplam Resim: {len(full_dataset)}")
print(f"   -> Eğitim için: {len(train_dataset)}")
print(f"   -> Test için: {len(test_dataset)}")

# 3. YAPAY ZEKA MODELİ (CNN)
# ---------------------------------------------------------
class YemekTanimaModeli(nn.Module):
    def __init__(self, num_classes):
        super(YemekTanimaModeli, self).__init__()
        
        # Katman 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        
        # Katman 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        
        # Katman 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        
        self.flatten = nn.Flatten()
        
        # Çıkış Katmanları
        # 128x128 boyutu 3 kere pool (yarıya inme) işleminden geçer: 128->64->32->16
        self.fc1 = nn.Linear(128 * 16 * 16, 512)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(self.relu1(self.conv1(x)))
        x = self.pool(self.relu2(self.conv2(x)))
        x = self.pool(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = YemekTanimaModeli(len(classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 4. EĞİTİM DÖNGÜSÜ
# ---------------------------------------------------------
train_losses = []
train_accuracies = []

print("\n🔥 EĞİTİM BAŞLIYOR (Lütfen bekleyin, işlemci hızına göre sürebilir)...")
start_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Her 50 adımda bir bilgi ver ki dondu sanmasın
        if (i+1) % 50 == 0:
            print(f"   Epoch [{epoch+1}/{EPOCHS}] - Adım [{i+1}/{len(train_loader)}]")
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)
    
    print(f"✅ Epoch [{epoch+1}/{EPOCHS}] Tamamlandı -> Loss: {epoch_loss:.4f} | Accuracy: %{epoch_acc:.2f}")

print(f"\n🏁 Eğitim Bitti! Toplam Süre: {(time.time() - start_time)/60:.1f} dakika.")

# 5. GRAFİK ÇİZ VE KAYDET
# ---------------------------------------------------------
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Loss (Kayıp)', color='red')
plt.title('Eğitim Kaybı')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Accuracy (Başarı)', color='blue')
plt.title('Eğitim Başarısı')
plt.xlabel('Epoch')
plt.legend()

plt.savefig('sonuc_grafigi.png')
print("🖼️ Grafik 'sonuc_grafigi.png' olarak kaydedildi.")

# 6. TEST
# ---------------------------------------------------------
print("\n🧪 Model Test Ediliyor...")
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"🏆 FİNAL TEST SONUCU: %{100 * correct / total:.2f}")