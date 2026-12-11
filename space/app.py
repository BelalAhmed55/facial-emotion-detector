import json

import cv2
import gradio as gr
import numpy as np
import torch

from models import ARCHS

try:  # Hugging Face ZeroGPU: a GPU is attached only while a @spaces.GPU function runs
    import spaces
    gpu = spaces.GPU(duration=15)
except ImportError:  # plain CPU hardware or local run
    def gpu(fn):
        return fn

torch.set_num_threads(2)
with open("demo_config.json") as f:
    CFG = json.load(f)
CLASSES = CFG["classes"]
MODEL = ARCHS[CFG["arch"]]()
MODEL.load_state_dict(torch.load(f"{CFG['arch']}.pt", map_location="cpu"))
MODEL.eval()
FACE_DET = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


@torch.inference_mode()
def classify(gray_face, device):
    x = cv2.resize(gray_face, (48, 48), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(x).float().div(255).view(1, 1, 48, 48).to(device)
    logits = MODEL(x) + MODEL(torch.flip(x, dims=[3]))  # flip test-time augmentation
    return logits.softmax(1)[0].cpu().numpy()


@gpu
def predict(image):
    if image is None:
        return None, None, "Upload a photo or take one with your webcam."
    device = "cuda" if torch.cuda.is_available() else "cpu"
    MODEL.to(device)
    rgb = np.asarray(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = FACE_DET.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    out = rgb.copy()
    if len(faces) == 0:
        probs = classify(gray, device)
        return out, {c: float(p) for c, p in zip(CLASSES, probs)}, \
            "No face detected, so the whole image was classified. Results are best on a clear, front-facing face."
    faces = sorted(faces, key=lambda f: -f[2] * f[3])[:5]
    main = None
    thick = max(2, rgb.shape[1] // 300)
    for i, (x, y, w, h) in enumerate(faces):
        probs = classify(gray[y:y + h, x:x + w], device)
        label = f"{CLASSES[probs.argmax()]} {probs.max():.0%}"
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), thick)
        cv2.putText(out, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, w / 250), (0, 200, 0), thick)
        if i == 0:
            main = probs
    note = f"{len(faces)} face(s) found. The scores on the right are for the largest face."
    return out, {c: float(p) for c, p in zip(CLASSES, main)}, note


with gr.Blocks(title="Facial Emotion Detector") as demo:
    gr.Markdown(
        "# Facial Emotion Detector\n"
        "Upload a photo or use your webcam. The app finds each face and predicts one of 7 emotions: "
        "angry, disgust, fear, happy, neutral, sad, surprise. "
        "The model was trained on FER-2013 (48x48 grayscale faces). Photos are processed in memory and not stored."
    )
    with gr.Row():
        inp = gr.Image(sources=["upload", "webcam"], type="numpy", label="Your photo")
        with gr.Column():
            out_img = gr.Image(label="Detected faces")
            out_lbl = gr.Label(num_top_classes=7, label="Emotion scores")
            out_txt = gr.Markdown()
    btn = gr.Button("Detect emotion", variant="primary")
    btn.click(predict, inp, [out_img, out_lbl, out_txt])
    inp.change(predict, inp, [out_img, out_lbl, out_txt])

if __name__ == "__main__":
    demo.launch()
