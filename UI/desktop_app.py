import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
# Import standard weights for the Gatekeeper
from torchvision.models import MobileNet_V3_Small_Weights 
import json
import os
import threading
import time

# --- TEMA AYARLARI ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class FlowerGuardPro(ctk.CTk):
    def __init__(self):
        super().__init__()

        # 1. PENCERE AYARLARI
        self.title("FlowerGuard AI | Professional Edition")
        self.geometry("1100x750")
        self.minsize(950, 650)
        
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Değişkenler
        self.model = None          # Bizim Modelimiz (Real vs Fake)
        self.gatekeeper = None     # Bekçi Model (Flower vs Object)
        self.gatekeeper_classes = None
        self.classes = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.file_path = None

        self.setup_ui()
        
        # Modelleri Arka Planda Yükle
        threading.Thread(target=self.load_models, daemon=True).start()

    def setup_ui(self):
        # --- SOL PANEL ---
        self.sidebar = ctk.CTkFrame(self, width=260, corner_radius=0, fg_color="#181818")
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        self.logo_label = ctk.CTkLabel(self.sidebar, text="FlowerGuard AI", 
                                     font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"))
        self.logo_label.pack(pady=(35, 2))
        
        self.subtitle = ctk.CTkLabel(self.sidebar, text="Deepfake Detector v3.0", 
                                     font=ctk.CTkFont(size=12), text_color="#777777")
        self.subtitle.pack(pady=(0, 20))

        self.create_separator()

        self.sidebar_label = ctk.CTkLabel(self.sidebar, text="SİSTEM DURUMU", 
                                        font=ctk.CTkFont(size=11, weight="bold"), text_color="#555555", anchor="w")
        self.sidebar_label.pack(fill="x", padx=25, pady=(15, 5))

        self.create_info_row("Ana Model", "EfficientNet-B3")
        self.create_info_row("Bekçi Model", "MobileNetV3")
        self.create_info_row("Durum", "Yükleniyor...", text_color="orange", id="status")
        
        self.create_separator()

        self.credits = ctk.CTkLabel(self.sidebar, text="v3.0 - Object Filter", text_color="gray")
        self.credits.pack(side="bottom", pady=20)

        # --- SAĞ PANEL ---
        self.main_area = ctk.CTkFrame(self, fg_color="transparent")
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=30, pady=30)
        self.main_area.grid_columnconfigure(0, weight=1)
        self.main_area.grid_rowconfigure(1, weight=1) 

        # Başlık
        self.title_lbl = ctk.CTkLabel(self.main_area, text="Görsel Doğrulama", font=ctk.CTkFont(size=28, weight="bold"))
        self.title_lbl.grid(row=0, column=0, sticky="w", pady=(0, 5))
        
        self.desc_lbl = ctk.CTkLabel(self.main_area, text="Sadece çiçek görselleri analiz edilir. Diğer nesneler filtrelenir.", 
                                      font=ctk.CTkFont(size=14), text_color="gray")
        self.desc_lbl.grid(row=0, column=0, sticky="e", pady=(0, 5))

        # Resim Alanı
        self.image_container = ctk.CTkFrame(self.main_area, fg_color="#232323", corner_radius=15, border_width=2, border_color="#333333")
        self.image_container.grid(row=1, column=0, sticky="nsew", pady=20)
        
        self.image_label = ctk.CTkLabel(self.image_container, text="ANALİZ İÇİN RESİM SEÇİN\n(.jpg, .png)",
                                        font=ctk.CTkFont(size=14), text_color="#555555")
        self.image_label.place(relx=0.5, rely=0.5, anchor="center")

        # Butonlar
        self.controls_frame = ctk.CTkFrame(self.main_area, fg_color="transparent")
        self.controls_frame.grid(row=2, column=0, sticky="ew", pady=(0, 15))
        
        self.btn_upload = ctk.CTkButton(self.controls_frame, text="📂 Resim Yükle", command=self.upload_image,
                                        width=160, height=45, corner_radius=25, 
                                        font=ctk.CTkFont(size=14, weight="bold"), fg_color="#3a3a3a", hover_color="#4a4a4a")
        self.btn_upload.pack(side="left", padx=0)

        self.btn_analyze = ctk.CTkButton(self.controls_frame, text="🔍 ANALİZİ BAŞLAT", command=self.run_prediction,
                                         width=180, height=45, corner_radius=25, 
                                         font=ctk.CTkFont(size=14, weight="bold"),
                                         state="disabled", fg_color="#222222")
        self.btn_analyze.pack(side="right", padx=0)

        # Sonuç Alanı (Sabit)
        self.res_frame = ctk.CTkFrame(self.main_area, corner_radius=15, height=130, fg_color="#2b2b2b")
        self.res_frame.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        self.res_frame.pack_propagate(False)
        
        self.res_content_frame = ctk.CTkFrame(self.res_frame, fg_color="transparent")
        self.res_content_frame.place(relx=0.5, rely=0.5, anchor="center")

        self.res_title = ctk.CTkLabel(self.res_content_frame, text="SONUÇ BEKLENİYOR", 
                                      font=ctk.CTkFont(size=18, weight="bold"), text_color="gray")
        self.res_title.pack(pady=2)
        
        self.res_desc = ctk.CTkLabel(self.res_content_frame, text="Lütfen resim yükleyip analiz butonuna basınız.", 
                                     font=ctk.CTkFont(size=13), text_color="gray")
        self.res_desc.pack(pady=2)

    def create_separator(self):
        line = ctk.CTkFrame(self.sidebar, height=2, fg_color="#2b2b2b")
        line.pack(fill="x", padx=20, pady=15)

    def create_info_row(self, label, value, text_color="#dddddd", id=None):
        frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame.pack(fill="x", padx=25, pady=3)
        lbl_title = ctk.CTkLabel(frame, text=label, font=ctk.CTkFont(size=12), text_color="#777777")
        lbl_title.pack(side="left")
        lbl_val = ctk.CTkLabel(frame, text=value, font=ctk.CTkFont(size=12, weight="bold"), text_color=text_color)
        lbl_val.pack(side="right")
        if id == "status": self.status_lbl_ref = lbl_val

    def load_models(self):
        try:
            time.sleep(1)
            
            # --- 1. GATEKEEPER (BEKÇİ) MODELİ YÜKLE ---
            # İnternetten otomatik indirir (sadece ilk seferde)
            weights = MobileNet_V3_Small_Weights.DEFAULT
            self.gatekeeper = models.mobilenet_v3_small(weights=weights)
            self.gatekeeper.to(self.device)
            self.gatekeeper.eval()
            self.gatekeeper_classes = weights.meta["categories"]
            
            # --- 2. BİZİM MODELİMİZİ YÜKLE ---
            base_paths = ["./model/FinalModel/", "./", "FinalModel/"]
            model_path = ""
            for p in base_paths:
                if os.path.exists(os.path.join(p, "final_model_weights.pth")):
                    model_path = os.path.join(p, "final_model_weights.pth")
                    json_path = os.path.join(p, "class_names.json")
                    break
            
            if not model_path: raise FileNotFoundError("Model dosyaları bulunamadı!")

            with open(json_path, 'r') as f:
                class_map = json.load(f)
            self.classes = {int(k): v for k, v in class_map.items()}

            self.model = models.efficientnet_b3(weights=None)
            num_features = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(num_features, 1)
            )
            
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()

            self.status_lbl_ref.configure(text="SİSTEM HAZIR", text_color="#00E676")
            
        except Exception as e:
            self.status_lbl_ref.configure(text="HATA", text_color="#FF5252")
            print(f"Hata: {e}")

    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Resimler", "*.jpg;*.jpeg;*.png")])
        if file_path:
            self.file_path = file_path
            img = Image.open(file_path)
            img.thumbnail((700, 450)) 
            
            self.ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            self.image_label.configure(image=self.ctk_img, text="")
            self.btn_analyze.configure(state="normal", fg_color="#1A73E8")
            
            # Reset
            self.res_frame.configure(fg_color="#2b2b2b")
            self.res_title.configure(text="ANALİZE HAZIR", text_color="#aaaaaa")
            self.res_desc.configure(text="Butona basarak sonucu görebilirsiniz.", text_color="#666666")

    # --- YENİ EKLENEN FONKSİYON: NESNE KONTROLÜ ---
    def check_if_flower(self, img_tensor):
        """Resmin çiçek olup olmadığını kontrol eder"""
        # ImageNet sınıflarından çiçek/bitki ile ilgili olan kelimeler
        # Bu liste ImageNet'teki 1000 sınıf arasından filtrelenmiştir.
        ALLOWED_KEYWORDS = ['flower', 'daisy', 'rose', 'plant', 'tulip', 'orchid', 'lily', 'garden', 'vase', 'pot', 'leaf', 'grass', 'bloom']
        
        with torch.no_grad():
            output = self.gatekeeper(img_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            
            # En yüksek olasılıklı 3 tahmini al
            top3_prob, top3_id = torch.topk(probabilities, 3)
            
            # Tahmin edilen isimleri kontrol et
            detected_objects = []
            is_valid = False
            
            for idx in top3_id:
                label_name = self.gatekeeper_classes[idx].lower()
                detected_objects.append(label_name)
                # Eğer tahmin edilen isimde izin verilen kelimelerden biri geçiyorsa (örn: "pot" -> "flower pot")
                if any(keyword in label_name for keyword in ALLOWED_KEYWORDS):
                    is_valid = True
            
            return is_valid, detected_objects[0] # Doğru mu? ve En güçlü tahmin ne?

    def run_prediction(self):
        if not self.model or not self.file_path: return

        self.btn_analyze.configure(text="⏳ NESNE TARANIYOR...", state="disabled")
        self.update()

        # 1. Gatekeeper için Hazırlık (Standard ImageNet Transform)
        gk_transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        try:
            img = Image.open(self.file_path).convert('RGB')
            img_tensor = gk_transform(img).unsqueeze(0).to(self.device)

            # --- ADIM 1: NESNE KONTROLÜ (GATEKEEPER) ---
            is_flower, detected_object = self.check_if_flower(img_tensor)

            if not is_flower:
                # EĞER ÇİÇEK DEĞİLSE
                self.show_warning(detected_object)
                self.btn_analyze.configure(text="🔍 ANALİZİ BAŞLAT", state="normal")
                return

            # --- ADIM 2: EĞER ÇİÇEKSE, BİZİM MODEL ÇALIŞSIN ---
            self.btn_analyze.configure(text="⏳ AI DOKU ANALİZİ...", state="disabled")
            self.update()
            
            with torch.no_grad():
                output = self.model(img_tensor)
                probability = torch.sigmoid(output).item()

            self.update_result_panel(probability)
            
        except Exception as e:
            print(f"Hata: {e}")
            self.res_title.configure(text="HATA OLUŞTU", text_color="red")
        
        self.btn_analyze.configure(text="🔍 ANALİZİ BAŞLAT", state="normal")

    def show_warning(self, detected_object):
        """Çiçek olmayan nesneler için uyarı ekranı"""
        color = "#FFA000" # Turuncu/Sarı Uyarı Rengi
        title_text = "UYARI: ÇİÇEK TESPİT EDİLEMEDİ"
        # İngilizce gelen etiketi (örn: 'sports car') biraz daha okunur yapalım
        obj_name = detected_object.replace('_', ' ').title()
        desc_text = f"Sistem bu görselde bir çiçek yerine\n'{obj_name}' tespit etti. Analiz durduruldu."

        self.res_frame.configure(fg_color=color)
        self.res_title.configure(text=title_text, text_color="black") # Siyah yazı (sarı üstüne)
        self.res_desc.configure(text=desc_text, text_color="#222222")

    def update_result_panel(self, probability):
        if probability > 0.5:
            # GERÇEK
            score_percent = probability * 100
            color = "#1B5E20" 
            title_text = "DOĞRULANDI: GERÇEK ÇİÇEK"
            desc_text = f"Sistem bu görselin %{score_percent:.1f} oranında doğal/organik olduğunu tespit etti."
        else:
            # SAHTE
            score_percent = (1 - probability) * 100
            color = "#B71C1C" 
            title_text = "TESPİT EDİLDİ: YAPAY ZEKA (AI)"
            desc_text = f"Sistem bu görselin %{score_percent:.1f} oranında Yapay Zeka ile üretildiğini tespit etti."

        self.res_frame.configure(fg_color=color)
        self.res_title.configure(text=title_text, text_color="white")
        self.res_desc.configure(text=desc_text, text_color="#eeeeee")

if __name__ == "__main__":
    app = FlowerGuardPro()
    app.mainloop()