import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import streamlit as st

# Load model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

checkpoint = torch.load(
    "models/food_model.pth",
     map_location="cpu"
)

model.load_state_dict(checkpoint["model_state_dict"])
classes = checkpoint["classes"]

model.eval()

# Image transformation
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# App
st.title("Food Image Classification")
st.write("Upload an image of Burger or Pizza.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image")

    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image_tensor)
        prediction = torch.argmax(output, dim=1).item()

    

    st.success(f"Prediction: {classes[prediction]}")
