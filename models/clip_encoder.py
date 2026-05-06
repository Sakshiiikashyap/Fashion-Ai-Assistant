import torch
import clip
from PIL import Image

class CLIPEncoder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading CLIP on {self.device}...")
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        print("CLIP loaded.")

    def encode_image(self, image_path: str):
        """Takes an image path, returns a 512-d numpy vector."""
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model.encode_image(image_tensor)
            features = features / features.norm(dim=-1, keepdim=True)  # normalize

        return features.cpu().numpy().flatten()

    def encode_text(self, text: str):
        """Takes a text string, returns a 512-d numpy vector."""
        tokens = clip.tokenize([text]).to(self.device)

        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy().flatten()


if __name__ == "__main__":
    encoder = CLIPEncoder()

    # Quick test
    import os
    test_images = os.listdir("data/catalog")
    if test_images:
        vec = encoder.encode_image(f"data/catalog/{test_images[0]}")
        print(f"Image encoded successfully — vector shape: {vec.shape}")

    text_vec = encoder.encode_text("ethnic wedding outfit")
    print(f"Text encoded successfully  — vector shape: {text_vec.shape}")
    print("\nCLIP encoder is working correctly.")