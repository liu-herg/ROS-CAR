from pathlib import Path
import base64
from io import BytesIO
import sys
import time

import torch
from PIL import Image
from torchvision import transforms


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee",
    "beetle", "bicycle", "bottle", "bowl", "boy", "bridge", "bus",
    "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab",
    "crocodile", "cup", "dinosaur", "dolphin", "elephant", "flatfish",
    "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man",
    "maple_tree", "motorcycle", "mountain", "mouse", "mushroom",
    "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear",
    "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine",
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose",
    "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail",
    "snake", "spider", "squirrel", "streetcar", "sunflower",
    "sweet_pepper", "table", "tank", "telephone", "television", "tiger",
    "tractor", "train", "trout", "tulip", "turtle", "wardrobe", "whale",
    "willow_tree", "wolf", "woman", "worm",
]


class DataShuntInfer:
    """Runtime Data-Shunt inference wrapper for camera frames."""

    def __init__(
        self,
        code_dir=CODE_DIR,
        original_small_model="save/Small_model.pth",
        refined_small_model="save/Small_model_.pth",
        confidence_threshold=0.99999,
        clip_model_name="ViT-B/32",
        device=None,
        suppress_first_n=10,
        cloud_large_url=None,
        cloud_timeout=10.0,
        classes=None,
        force_cloud=False,
    ):
        self.code_dir = Path(code_dir)
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.confidence_threshold = confidence_threshold
        self.suppress_first_n = suppress_first_n
        self.classes = classes or CIFAR100_CLASSES
        self.cloud_large_url = cloud_large_url
        self.cloud_timeout = cloud_timeout
        self.force_cloud = force_cloud

        self.model_small_original = None
        self.model_small_refined = None
        if not self.force_cloud:
            original_path = self.code_dir / original_small_model
            refined_path = self.code_dir / refined_small_model
            self.model_small_original = torch.load(str(original_path), map_location=self.device)
            self.model_small_refined = torch.load(str(refined_path), map_location=self.device)
            self.model_small_original.eval()
            self.model_small_refined.eval()

        self.clip = None
        self.model_large = None
        self.clip_preprocess = None
        if not self.cloud_large_url:
            import clip

            self.clip = clip
            self.model_large, self.clip_preprocess = clip.load(
                clip_model_name, device=str(self.device), jit=False
            )
            self.model_large.eval()

        self.small_preprocess = transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.4914, 0.4822, 0.4465],
                    std=[0.2023, 0.1994, 0.2010],
                ),
            ]
        )

    def predict_pil(self, image, top_k=5):
        if image.mode != "RGB":
            image = image.convert("RGB")

        start = time.time()
        small_input = self.small_preprocess(image).unsqueeze(0).to(self.device)
        used_large = False
        large_model_location = "none"

        if self.force_cloud:
            if not self.cloud_large_url:
                raise RuntimeError("force_cloud=True requires cloud_large_url")
            probs = self._predict_cloud(image, None, top_k)
            used_large = True
            large_model_location = "cloud"
            return self._format_result(probs, top_k, used_large, large_model_location, start)

        with torch.no_grad():
            probs = self.model_small_original(small_input).softmax(dim=-1)

            if torch.max(probs).item() < self.confidence_threshold:
                logits = self.model_small_refined(small_input)
                if self.suppress_first_n:
                    logits = logits.clone()
                    logits[0][: self.suppress_first_n] = 0
                probs = logits.softmax(dim=-1)

                if torch.max(probs).item() < self.confidence_threshold:
                    used_large = True
                    if self.cloud_large_url:
                        large_model_location = "cloud"
                        probs = self._predict_cloud(image, probs, top_k)
                    else:
                        large_model_location = "local"
                        probs = self._predict_local_large(image, probs)

        return self._format_result(probs, top_k, used_large, large_model_location, start)

    def _format_result(self, probs, top_k, used_large, large_model_location, start):
        top_k = min(top_k, len(self.classes), probs.shape[-1])
        top_probs, top_indices = torch.topk(probs[0].detach().cpu(), k=top_k)
        predictions = [
            {
                "label": self.classes[int(index)],
                "class_id": int(index),
                "probability": float(prob),
            }
            for prob, index in zip(top_probs, top_indices)
        ]

        return {
            "used_large_model": used_large,
            "large_model_location": large_model_location,
            "latency_ms": round((time.time() - start) * 1000.0, 3),
            "predictions": predictions,
        }

    def _predict_local_large(self, image, probs):
        clip_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
        descriptions = [
            "This is a photo of a {} with probability {:.6f}".format(label, float(prob))
            for label, prob in zip(self.classes, probs[0])
        ]
        text_tokens = self.clip.tokenize(descriptions).to(self.device)
        text_features = self.model_large.encode_text(text_tokens).float()
        text_features /= text_features.norm(dim=-1, keepdim=True)

        image_features = self.model_large.encode_image(clip_input).float()
        image_features /= image_features.norm(dim=-1, keepdim=True)
        return (100.0 * image_features @ text_features.T).softmax(dim=-1)

    def _predict_cloud(self, image, probs, top_k):
        import requests

        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        image_base64 = base64.b64encode(buffer.getvalue()).decode("ascii")
        payload = {
            "image_base64": image_base64,
            "classes": self.classes,
            "top_k": top_k,
        }
        if probs is not None:
            payload["prior_probs"] = [float(item) for item in probs[0].detach().cpu()]
        response = requests.post(
            self.cloud_large_url,
            json=payload,
            timeout=self.cloud_timeout,
        )
        response.raise_for_status()
        result = response.json()
        probabilities = result.get("probabilities")
        if probabilities is None:
            raise RuntimeError("cloud response must contain 'probabilities'")
        return torch.tensor([probabilities], dtype=torch.float32, device=self.device)
