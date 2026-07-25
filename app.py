import os
import requests
from flask import Flask, request, send_from_directory
from twilio.twiml.messaging_response import MessagingResponse
from inference import XrayPredictor


def load_local_env(env_path=".env"):
    """Load key=value pairs from a local .env file into process environment."""
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip('"')
            print(value)
            # Always prefer values from local .env to avoid stale shell values.
            if key:
                os.environ[key] = value


load_local_env()

app = Flask(__name__)

# Initialize ML Predictor
# Note: Ensure you have run train.py to generate xray_model.pth!
predictor = XrayPredictor(model_path='xray_model.pth')

def download_image(url):
    """
    Downloads media from Twilio URL and saves it locally.
    Twilio media links may require Basic Auth with account SID and auth token.
    """
    local_filename = "downloaded_image.jpg"

    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    auth = (account_sid, auth_token) if account_sid and auth_token else None

    if auth is None:
        print("Twilio credentials not found in environment. Set TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN.")

    try:
        response = requests.get(url, auth=auth, timeout=20)
        if response.status_code != 200:
            print(f"Twilio media download failed. status={response.status_code}, url={url}")
            return None
    except requests.RequestException as exc:
        print(f"Failed to download media from Twilio: {exc}")
        return None

    with open(local_filename, 'wb') as f:
        f.write(response.content)

    return local_filename

# ----------------------------------------------------
# 1. Disease to PDF Mapping
# ----------------------------------------------------
disease_to_pdf = {
    "Atelectasis": "pdfs/atelectasis.pdf",
    "Cardiomegaly": "pdfs/cardiomegaly.pdf",
    "Effusion": "pdfs/effusion.pdf",
    "Infiltration": "pdfs/infiltration.pdf",
    "Mass": "pdfs/mass.pdf",
    "Nodule": "pdfs/nodule.pdf",
    "Pneumonia": "pdfs/pneumonia.pdf",
    "Pneumothorax": "pdfs/pneumothorax.pdf",
    "Consolidation": "pdfs/consolidation.pdf",
    "Edema": "pdfs/edema.pdf",
    "Emphysema": "pdfs/emphysema.pdf",
    "Fibrosis": "pdfs/fibrosis.pdf",
    "Pleural_Thickening": "pdfs/pleural_thickening.pdf",
    "Hernia": "pdfs/hernia.pdf"
}



def get_pdf_paths(predictions):
    pdf_paths = []
    for disease in predictions:
        if disease in disease_to_pdf:
            pdf_paths.append(disease_to_pdf[disease])
    return pdf_paths

# ----------------------------------------------------
# 3. WhatsApp Webhook Backend
# ----------------------------------------------------
@app.route("/whatsapp", methods=["POST"])
def whatsapp():
    media_url = request.values.get("MediaUrl0")
    print(f"Incoming WhatsApp webhook. NumMedia={request.values.get('NumMedia', '0')}")

    if media_url:
        image_path = download_image(media_url)

        if not image_path or not os.path.exists(image_path):
            resp = MessagingResponse()
            resp.message("I couldn't download the X-ray image. Please try sending it again.")
            return str(resp)
        
        # ML Inference
        predictions = predictor.predict(image_path, return_scores=True)

        resp = MessagingResponse()

        # Send only disease names for now, without PDF attachments.
        # if not predictions:
        #     predictions = ["Atelectasis", "Cardiomegaly", "Effusion"]

        formatted_predictions = [f"{disease}: {score * 100:.1f}%" for disease, score in predictions]
        formatted_message = f"Predicted diseases:\n- " + "\n- ".join(formatted_predictions)
        resp.message(formatted_message)
        

        return str(resp)

    return "No image received", 400

# ----------------------------------------------------
# 4. Host PDFs via Static Folder
# ----------------------------------------------------
@app.route('/pdfs/<path:filename>')
def serve_pdf(filename):
    return send_from_directory('pdfs', filename)

if __name__ == '__main__':
    os.makedirs('pdfs', exist_ok=True)
    print("🚀 Starting Flask API with ML Integration...")
    app.run(port=5000, debug=True)
