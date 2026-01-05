import pickle
import torch
import io
import uvicorn
import spacy
from fastapi import FastAPI, UploadFile, File, HTTPException
from torchvision import transforms
from PIL import Image
from prometheus_fastapi_instrumentator import Instrumentator

# Import the model architecture we just saved
from model import ImageCaptionModel

# --- 1. SETUP & LOADING ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using Device: {device}")


# Helper Class for Vocabulary (Must match the pickled object structure)
class Vocabulary:
    def __init__(self, freq_threshold):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.freq_threshold = freq_threshold

    def __len__(self): return len(self.itos)


# Load Vocabulary
print("Loading Vocabulary...")
try:
    with open("models/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    print(f"Vocabulary Loaded. Size: {len(vocab)}")
except FileNotFoundError:
    raise RuntimeError("Could not find models/vocab.pkl. Did you download it from Colab?")

# Load Model
print("Loading Model...")
# Hyperparameters MUST match training exactly
embed_size = 256
num_heads = 4
num_layers = 2
vocab_size = len(vocab)

model = ImageCaptionModel(embed_size, vocab_size, num_heads, num_layers).to(device)

try:
    # Load weights
    checkpoint = torch.load("models/my_best_model.pth", map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    print("Model Loaded Successfully!")
except FileNotFoundError:
    raise RuntimeError("Could not find models/my_best_model.pth. Did you download it from Colab?")

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --- 2. FASTAPI APP ---
app = FastAPI(title="Image Captioning Service")

# Setup Monitoring (Metrics at /metrics)
Instrumentator().instrument(app).expose(app)


@app.get("/")
def home():
    return {"message": "Image Captioning API is Online. POST to /predict"}


@app.post("/predict")
async def predict_caption(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, detail="File must be an image")

    try:
        # Read Image
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")

        # Preprocess
        img_tensor = transform(image).unsqueeze(0).to(device)

        # Generate
        caption_words = model.caption_image(img_tensor.squeeze(0), vocab)

        # Post-process string
        caption = " ".join(caption_words)
        clean_caption = caption.replace("<SOS>", "").replace("<EOS>", "").strip()

        return {
            "filename": file.filename,
            "caption": clean_caption
        }

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(500, detail="Internal Processing Error")


if __name__ == "__main__":
    # Run the server
    uvicorn.run(app, host="0.0.0.0", port=8000)
