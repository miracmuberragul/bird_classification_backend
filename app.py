import os
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
from keras.models import load_model
from PIL import Image
import numpy as np
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
try:
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    print("✅ Gemini API başarıyla yapılandırıldı.")
except Exception as e:
    print(f"❌ Gemini API yapılandırılamadı: {e}")

app = Flask(__name__)
CORS(app)

# --- CONFIGURATION ---
MODEL_PATH = 'model/mobilenet_bird_classifier.h5'
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ['crane bird', 'eagle', 'parrot', 'seagull', 'stork']

try:
    local_model = load_model(MODEL_PATH)
    print(f"✅ Yerel model '{MODEL_PATH}' başarıyla yüklendi.")
except Exception as e:
    print(f"❌ Yerel model yüklenirken hata oluştu: {e}")
    local_model = None

gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest')

def predict_with_gemini(image_path):
    print("[INFO] Gemini'ye sorgu gönderiliyor...")
    try:
        img = Image.open(image_path)
        prompt = "What is the name of the bird in this image? Be specific and respond with only the bird's name, for example: 'Seagull' or 'Eagle'."

        response = gemini_model.generate_content([prompt, img])

        gemini_result = response.text.strip().replace("*", "")
        print(f"[INFO] Gemini Sonucu: {gemini_result}")
        return gemini_result

    except Exception as e:
        print(f"❌ Gemini API hatası: {e}")
        return None


@app.route('/predict', methods=['POST'])
def predict():
    if local_model is None:
        return jsonify({'error': 'Yerel model yüklenemedi.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'Dosya bulunamadı.'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi.'}), 400

    try:
        os.makedirs('uploads', exist_ok=True)
        file_path = os.path.join('uploads', 'last_received_image.jpg')
        file.save(file_path)

        img = Image.open(file_path).convert("RGB").resize(IMAGE_SIZE)
        img_array = np.array(img) / 255.0
        img_batch = np.expand_dims(img_array, axis=0)

        prediction = local_model.predict(img_batch)
        class_index = int(np.argmax(prediction[0]))
        confidence = float(prediction[0][class_index])
        class_name = CLASS_NAMES[class_index]

        print(f"[INFO] Yerel Model Tahmini: {class_name}, Güven: {confidence:.2f}")

        if confidence < 0.50:
            print(f"[INFO] Güven skoru ({confidence:.2f}) düşük. Gemini'ye danışılıyor...")

            gemini_prediction = predict_with_gemini(file_path)

            if gemini_prediction:
                final_prediction = gemini_prediction
                final_confidence_percent = "N/A"
                source = "Gemini API"
            else:
                final_prediction = class_name
                final_confidence_percent = f"{confidence * 100:.2f}% (Düşük Güven)"
                source = "Yerel Model"
        else:
            final_prediction = class_name
            final_confidence_percent = f"{confidence * 100:.2f}%"
            source = "Yerel Model"

        print(f"[SUCCESS] Sonuç: {final_prediction}, Kaynak: {source}")

        # --- SONUCU GÖNDER ---
        return jsonify({
            'prediction': final_prediction,
            'confidence_percent': final_confidence_percent,
            'source': source
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': 'Tahmin sırasında bir hata oluştu.', 'details': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)