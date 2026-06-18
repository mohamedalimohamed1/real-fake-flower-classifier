import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os
import json

# --- 1. AYARLAR VE YOL TANIMLAMALARI ---
print("VS Code Eğitim Oturumu Başlatılıyor...")

DATA_DIR = './dataset'          # Veri seti yolu 
SAVE_DIR = './FinalModel_Output' # Çıktıların kaydedileceği klasör

# Çıktı klasörünü oluştur (yoksa)
os.makedirs(SAVE_DIR, exist_ok=True)

# Klasör kontrolü
if not os.path.exists(DATA_DIR):
    print(f"HATA: '{DATA_DIR}' klasörü bulunamadı! Lütfen veri setini doğru yere koyduğunuzdan emin olun.")
    print("Beklenen yapı: ./dataset/real ve ./dataset/fake")
    exit()

# --- 2. HİPERPARAMETRELER (CONFIG) ---
CONFIG = {
    'data_dir': DATA_DIR,
    'batch_size': 32, 
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_classes': 1, 
    'phase1_epochs': 5, 
    'phase1_lr': 0.001,
    'phase2_epochs': 10,  
    'phase2_lr': 0.0001  
}

def save_artifacts(model, class_names):
    """ Modeli ve sınıf isimlerini kaydeder """
    model_path = os.path.join(SAVE_DIR, 'final_model_weights.pth')
    torch.save(model.state_dict(), model_path)

    class_map = {i: name for i, name in enumerate(class_names)}
    json_path = os.path.join(SAVE_DIR, 'class_names.json')
    with open(json_path, 'w') as f:
        json.dump(class_map, f)

    print(f"\nMODEL KAYDEDİLDİ!")
    print(f"   - Ağırlıklar: {model_path}")
    print(f"   - Sınıf Haritası: {json_path}")

def main():
    print(f"Çalışma Ortamı (Device): {CONFIG['device']}")
    if CONFIG['device'] == 'cuda':
        print(f"   GPU Modeli: {torch.cuda.get_device_name(0)}")

    # --- 3. GÖRÜNTÜ DÖNÜŞÜMLERİ ---
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # Veri Setini Yükle
    try:
        full_dataset = datasets.ImageFolder(CONFIG['data_dir'])
    except Exception as e:
        print(f"Veri yüklenirken hata oluştu: {e}")
        return

    # Veriyi Böl (Train %70, Val %15, Test %15)
    total_size = len(full_dataset)
    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size

    # Kalan küsuratı test setine ekleyerek hata almayı önle
    if (train_size + val_size + test_size) != total_size:
        test_size = total_size - (train_size + val_size)

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    # Transformları atama
    train_dataset.dataset.transform = data_transforms['train']
    val_dataset.dataset.transform = data_transforms['val']
    test_dataset.dataset.transform = data_transforms['val']

    # Windows kullanıcıları için num_workers=0 olması daha güvenlidir (Multiprocessing hatasını önler)
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0),
        'val': DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0),
        'test': DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0)
    }

    class_names = full_dataset.classes
    print(f"Sınıflar: {class_names}")
    print(f"Veri Dağılımı: Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # --- 4. MODEL MİMARİSİ (EFFICIENTNET) ---
    print("\nEfficientNet-B3 Yükleniyor...")
    # 'DEFAULT' ağırlıklar yoksa internetten indirir
    model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)

    # --- AŞAMA 1: KATMANLARI DONDURMA ---
    for param in model.features.parameters():
        param.requires_grad = False

    print("Model Gövdesi (Features) Donduruldu.")

    # Sınıflandırıcıyı Değiştirme
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, CONFIG['num_classes'])
    )

    model = model.to(CONFIG['device'])
    criterion = nn.BCEWithLogitsLoss()

    # --- EĞİTİM DÖNGÜSÜ ---
    def run_training_phase(model, optimizer, epochs, phase_name):
        print(f"\n--- BAŞLIYOR: {phase_name} ---")
        history = {'train_acc': [], 'val_acc': []}

        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs} ({phase_name})")

            for phase in ['train', 'val']:
                if phase == 'train':
                    model.train()
                else:
                    model.eval()

                running_loss = 0.0
                running_corrects = 0

                for inputs, labels in dataloaders[phase]:
                    inputs = inputs.to(CONFIG['device'])
                    labels = labels.to(CONFIG['device']).float().unsqueeze(1)

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        preds = (torch.sigmoid(outputs) > 0.5).float()

                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

                if phase == 'train':
                    history['train_acc'].append(epoch_acc.item())
                    print(f"   Train Acc: {epoch_acc:.4f}", end=" | ")
                else:
                    history['val_acc'].append(epoch_acc.item())
                    print(f"Val Acc: {epoch_acc:.4f}")

        return history

    # --- 5. EĞİTİMİ BAŞLAT ---

    # AŞAMA 1: Sadece Sınıflandırıcı
    optimizer_phase1 = optim.Adam(model.classifier.parameters(), lr=CONFIG['phase1_lr'])
    hist1 = run_training_phase(model, optimizer_phase1, CONFIG['phase1_epochs'], "AŞAMA 1: Sadece Sınıflandırıcı")

    # AŞAMA 2: Fine-Tuning
    print("\nKİLİTLER AÇILIYOR... (Fine-Tuning Başlıyor)")
    for param in model.features.parameters():
        param.requires_grad = True 

    optimizer_phase2 = optim.Adam(model.parameters(), lr=CONFIG['phase2_lr'])
    hist2 = run_training_phase(model, optimizer_phase2, CONFIG['phase2_epochs'], "AŞAMA 2: Tüm Model (Hassas Ayar)")

    # Geçmişleri Birleştir
    total_train_acc = hist1['train_acc'] + hist2['train_acc']
    total_val_acc = hist1['val_acc'] + hist2['val_acc']

    # Modeli Kaydet
    save_artifacts(model, class_names)

    # --- 6. TEST VE SONUÇLAR ---
    print("\nFinal Test Değerlendirmesi...")
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for inputs, labels in dataloaders['test']:
            inputs = inputs.to(CONFIG['device'])
            outputs = model(inputs)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    print(classification_report(y_true, y_pred, target_names=class_names))

    # Grafikleri Çiz ve Kaydet
    plt.figure(figsize=(10,5))
    plt.plot(total_train_acc, label='Train Accuracy')
    plt.plot(total_val_acc, label='Val Accuracy')
    plt.axvline(x=CONFIG['phase1_epochs']-1, color='r', linestyle='--', label='Fine-Tuning Başlangıcı')
    plt.title('Eğitim Başarısı')
    plt.xlabel('Epoch')
    plt.ylabel('Doğruluk')
    plt.legend()
    plt.savefig(os.path.join(SAVE_DIR, 'training_plot.png'))
    print("Grafik kaydedildi: training_plot.png")

    # Confusion Matrix
    try:
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.savefig(os.path.join(SAVE_DIR, 'confusion_matrix.png'))
        print("Confusion Matrix kaydedildi.")
    except Exception as e:
        print("Confusion Matrix çizilirken hata:", e)

    print("\nİşlem Tamamlandı. Çıktılar 'FinalModel_Output' klasöründe.")

if __name__ == '__main__':
    main()