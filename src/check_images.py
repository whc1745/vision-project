import matplotlib.pyplot as plt

from preprocess_lswmd import prepare_lswmd_data


data = prepare_lswmd_data()
train_loader = data["train_loader"]

images, labels = next(iter(train_loader))

plt.figure(figsize=(12, 6))

for i in range(8):
    # 3채널 중 첫 번째 채널만 사용
    img = images[i][0].numpy()

    label = labels[i].item()
    label_name = "Normal" if label == 0 else "Defect"

    plt.subplot(2, 4, i + 1)
    plt.imshow(img, cmap="gray")
    plt.title(label_name)
    plt.axis("off")

plt.tight_layout()
plt.savefig("/home/ubuntu/wafer-project/img/sample_wafer_maps.png")
print("Saved: sample_wafer_maps.png")