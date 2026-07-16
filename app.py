import io
import os
import torch
from fastapi import FastAPI, UploadFile, File, Response
from fastapi.responses import HTMLResponse
from PIL import Image
from transformers import AutoModelForImageSegmentation
from torchvision import transforms

app = FastAPI(title="Background Remover API")

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model_name = "ZhengPeng7/BiRefNet_lite"
model = AutoModelForImageSegmentation.from_pretrained(model_name, trust_remote_code=True)
model.to(device)
model.eval()

transform_image = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def remove_background(input_image: Image.Image) -> Image.Image:
    original_size = input_image.size
    input_images = transform_image(input_image.convert("RGB")).unsqueeze(0).to(device)
    
    with torch.no_grad():
        preds = model(input_images)[-1].sigmoid().cpu()
    
    pred = preds.squeeze()
    pred_pil = transforms.ToPILImage()(pred).resize(original_size, Image.Resampling.BILINEAR)
    
    output_image = input_image.convert("RGBA")
    output_image.putalpha(pred_pil)
    return output_image

@app.post("/api/remove-bg")
async def api_remove_bg(file: UploadFile = File(...)):
    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content))
        result_image = remove_background(image)
        
        img_byte_arr = io.BytesIO()
        result_image.save(img_byte_arr, format='PNG')
        return Response(content=img_byte_arr.getvalue(), media_type="image/png")
    except Exception as e:
        return Response(content=f"Error: {str(e)}", status_code=500)

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return "Файл index.html не найден рядом с app.py!"
