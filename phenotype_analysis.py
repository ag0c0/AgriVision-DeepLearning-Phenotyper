import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


"""
项目名称：AgriVision - 育种表型自动识别系统
功能描述：基于迁移学习的作物叶片病害识别与生长状态分析
"""

class BreedingAnalyst:
    def __init__(self, num_classes=5, weights_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = self._build_model(num_classes)

        if weights_path:
            self.model.load_state_dict(
                torch.load(weights_path, map_location=self.device)
            )

        self.model.to(self.device)
        self.model.eval()

        # 类别名称
        self.class_names = [
            "healthy",
            "leaf_blight",
            "rust_disease",
            "nutrient_deficiency",
            "unknown"
        ]

    def _build_model(self, num_classes):
        model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")

        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)

        return model

    def get_preprocess(self):
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def predict(self, img_path):
        print(f"\n🌱 Running AgriVision inference...")
        print(f"Input image: {img_path}")

        image = Image.open(img_path).convert("RGB")
        transform = self.get_preprocess()
        input_tensor = transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)

            confidence, pred_idx = torch.max(probs, dim=1)

        result = {
            "prediction": self.class_names[pred_idx.item()],
            "confidence": round(confidence.item(), 4)
        }

        print("\n Result")
        print(f"Prediction : {result['prediction']}")
        print(f"Confidence : {result['confidence']}")

        return result


if __name__ == "__main__":
    analyst = BreedingAnalyst(num_classes=5)

    # 测试图片
    analyst.predict("sample_leaf.jpg")
