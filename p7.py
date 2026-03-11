import cv2
import torch
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt

model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1)
model.eval()

img = cv2.imread(r"C:\Users\HP\Downloads\input.jpg")
img = cv2.resize(img, (128,128))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


img_tensor = torch.tensor(img).permute(2,0,1).unsqueeze(0).float()/255


with torch.no_grad():
    mask = model(img_tensor)[0,0].numpy()


plt.imshow(mask, cmap="gray")
plt.title("Segmentation Mask")
plt.show()
