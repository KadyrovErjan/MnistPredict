from fastapi import UploadFile, File, HTTPException, APIRouter, FastAPI
import io
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import streamlit as st

mnist_app = FastAPI()


class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('mnist_model.pth', map_location=device))
model.to(device)
model.eval()

st.title('MNIST Classifier')
st.text('Upload image with a number, and model will recognize it')

file = st.file_uploader('Choose of drop an image', type=['svg', 'png', 'jpg', 'jpeg'])

if not file:
    st.warning('No file is uploaded')
else:
    st.image(file, caption='Uploaded image')
    if st.button('Recognize the image'):
        try:
            image_data = file.read()
            if not image_data:
                raise HTTPException(status_code=400, detail='No image is given')
            img = Image.open(io.BytesIO(image_data))
            img_tensor = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                y_pred = model(img_tensor)
                pred = y_pred.argmax(dim=1).item()

            st.success(f'Prediction: {pred}')

        except Exception as e:
            st.exception(f'Error: {e}')
