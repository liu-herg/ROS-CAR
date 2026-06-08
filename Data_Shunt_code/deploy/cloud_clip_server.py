#!/usr/bin/env python3
import base64
from io import BytesIO
import time

from flask import Flask, jsonify, request
from PIL import Image
import torch

from deploy.data_shunt_infer import CIFAR100_CLASSES


app = Flask(__name__)
MODEL_NAME = "ViT-B/32"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

clip = None
model = None
preprocess = None


def load_model():
    global clip, model, preprocess
    if model is not None:
        return
    import clip as clip_module

    clip = clip_module
    model, preprocess = clip.load(MODEL_NAME, device=DEVICE, jit=False)
    model.eval()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "model": MODEL_NAME, "device": DEVICE})


@app.route("/predict", methods=["POST"])
def predict():
    load_model()
    start = time.time()
    payload = request.get_json(force=True)
    classes = payload.get("classes") or CIFAR100_CLASSES
    prior_probs = payload.get("prior_probs")
    top_k = int(payload.get("top_k", 5))

    image_bytes = base64.b64decode(payload["image_base64"])
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image_input = preprocess(image).unsqueeze(0).to(DEVICE)

    if prior_probs is None:
        descriptions = ["This is a photo of a {}".format(label) for label in classes]
    else:
        descriptions = [
            "This is a photo of a {} with probability {:.6f}".format(label, float(prob))
            for label, prob in zip(classes, prior_probs)
        ]

    with torch.no_grad():
        text_tokens = clip.tokenize(descriptions).to(DEVICE)
        text_features = model.encode_text(text_tokens).float()
        text_features /= text_features.norm(dim=-1, keepdim=True)

        image_features = model.encode_image(image_input).float()
        image_features /= image_features.norm(dim=-1, keepdim=True)
        probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)[0]

    top_probs, top_indices = torch.topk(probs.detach().cpu(), k=top_k)
    predictions = [
        {
            "label": classes[int(index)],
            "class_id": int(index),
            "probability": float(prob),
        }
        for prob, index in zip(top_probs, top_indices)
    ]
    return jsonify(
        {
            "probabilities": [float(item) for item in probs.detach().cpu()],
            "predictions": predictions,
            "latency_ms": round((time.time() - start) * 1000.0, 3),
        }
    )


if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=8000)
