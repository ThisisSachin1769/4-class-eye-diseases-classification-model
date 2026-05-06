import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import label_binarize
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import time
from PIL import Image
import timm
import random

# ─── 1. DEVICE ───────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ─── 2. FOCAL LOSS ───────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Focal Loss — focuses training on hard misclassified examples.
    Penalizes glaucoma false negatives more heavily via class weights.
    Alpha weights: glaucoma gets highest weight since it's most
    dangerous to miss. DR gets second highest.
    gamma=2 is standard from the original paper.
    """
    def __init__(self, alpha=None, gamma=2):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha  # per-class weights

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

# ─── 3. PREPROCESSING (CLAHE, no ROI) ────────────────────────
class CLAHETransform:
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clahe = cv2.createCLAHE(
            clipLimit=clip_limit, tileGridSize=tile_grid_size
        )

    def __call__(self, img):
        img = np.array(img)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        lab = cv2.merge((l, a, b))
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(img)

train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    CLAHETransform(),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    CLAHETransform(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# TTA transforms — slight augmentations during inference
tta_transforms = [
    transforms.Compose([
        transforms.Resize((224, 224)),
        CLAHETransform(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    transforms.Compose([
        transforms.Resize((224, 224)),
        CLAHETransform(),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    transforms.Compose([
        transforms.Resize((224, 224)),
        CLAHETransform(),
        transforms.RandomVerticalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    transforms.Compose([
        transforms.Resize((236, 236)),
        CLAHETransform(),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
]

# ─── 4. LOAD DATASET ─────────────────────────────────────────
train_dataset = datasets.ImageFolder(
    r"D:\6th sem\Minor\glaucoma-ai\dataset\train",
    transform=train_transforms
)
val_dataset = datasets.ImageFolder(
    r"D:\6th sem\Minor\glaucoma-ai\dataset\validation",
    transform=test_transforms
)
test_dataset = datasets.ImageFolder(
    r"D:\6th sem\Minor\glaucoma-ai\dataset\test",
    transform=test_transforms
)

print(f"Classes: {train_dataset.classes}")
print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

NUM_CLASSES = len(train_dataset.classes)

# ─── 5. CLASS IMBALANCE ──────────────────────────────────────
class_counts = np.bincount(train_dataset.targets)
print(f"Class distribution: {dict(zip(train_dataset.classes, class_counts))}")
class_weights = 1.0 / class_counts
sample_weights = [class_weights[t] for t in train_dataset.targets]
sampler = torch.utils.data.WeightedRandomSampler(
    sample_weights, len(sample_weights)
)

train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler)
val_loader   = DataLoader(val_dataset,   batch_size=16, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=16, shuffle=False)

# ─── 6. FUSION MODEL ─────────────────────────────────────────
class FusionModel(nn.Module):
    """
    Feature-level fusion: EfficientNet-B0 + ResNet50
    Based on Exp01 from paper — best performing architecture.
    Unfreezes one extra layer in each branch vs previous version.
    """
    def __init__(self, num_classes):
        super(FusionModel, self).__init__()

        # ── Branch 1: EfficientNet-B0 ──
        self.efficientnet = timm.create_model(
            'efficientnet_b0', pretrained=True, num_classes=0
        )
        efficientnet_features = self.efficientnet.num_features  # 1280

        for name, param in self.efficientnet.named_parameters():
            if any(x in name for x in ['blocks.4', 'blocks.5', 'blocks.6', 'conv_head']):
                param.requires_grad = True
            else:
                param.requires_grad = False

        # ── Branch 2: ResNet50 ──
        self.resnet = models.resnet50(weights="IMAGENET1K_V1")
        resnet_features = self.resnet.fc.in_features  # 2048
        self.resnet.fc = nn.Identity()

        for name, param in self.resnet.named_parameters():
            if any(x in name for x in ['layer2', 'layer3', 'layer4']):
                param.requires_grad = True
            else:
                param.requires_grad = False

        # ── Fusion Classification Head ──
        fused_size = efficientnet_features + resnet_features  # 3328

        self.classifier = nn.Sequential(
            nn.Linear(fused_size, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        eff_features = self.efficientnet(x)
        res_features = self.resnet(x)
        fused = torch.cat([eff_features, res_features], dim=1)
        return self.classifier(fused)


model = FusionModel(num_classes=NUM_CLASSES).to(device)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {total_params:,}")

# ─── 7. FOCAL LOSS + OPTIMIZER ───────────────────────────────
# Class order from ImageFolder is alphabetical:
# 0=cataract, 1=dr, 2=glaucoma, 3=healthy
# Glaucoma gets highest weight — most dangerous to miss
focal_weights = torch.tensor([1.0, 1.2, 2.0, 1.0]).to(device)
criterion = FocalLoss(alpha=focal_weights, gamma=2)

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0001
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', patience=5, factor=0.5
)

# ─── 8. TRAINING LOOP ────────────────────────────────────────
EPOCHS = 40
best_val_auc = 0
best_model_path = r"D:\6th sem\Minor\glaucoma-ai\best_fusion_model.pth"

# --- Add these lists before the training loop ---
train_losses = []
val_losses = []
val_accs = []
val_aucs = []

for epoch in range(EPOCHS):
    start_time = time.time()
    model.train()
    running_loss = 0.0

    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        loop.set_postfix(loss=f"{loss.item():.4f}")

    # --- ADD THIS LINE HERE ---
    train_losses.append(running_loss / len(train_loader))
    # --------------------------

    # ── Validation ──
    model.eval()
    val_preds, val_labels, val_probs_full = [], [], []
    running_val_loss = 0.0 # <--- ADDED THIS

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            # --- ADD THIS LINE TO CALCULATE VAL LOSS ---
            loss = criterion(outputs, labels)
            running_val_loss += loss.item()
            # -------------------------------------------

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())
            val_probs_full.extend(probs.cpu().numpy())

    val_acc = np.mean(np.array(val_preds) == np.array(val_labels)) * 100
    val_labels_bin = label_binarize(
        val_labels, classes=list(range(NUM_CLASSES))
    )
    val_auc = roc_auc_score(
        val_labels_bin, np.array(val_probs_full), multi_class='ovr'
    )

    # --- ADD THESE THREE LINES HERE ---
    val_losses.append(running_val_loss / len(val_loader))
    val_accs.append(val_acc)
    val_aucs.append(val_auc)
    # ----------------------------------

    epoch_time = time.time() - start_time
    scheduler.step(val_auc)

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save(model.state_dict(), best_model_path)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}% | Val AUC: {val_auc:.4f} | Time: {epoch_time:.1f}s ✅ Best!")
    else:
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}% | Val AUC: {val_auc:.4f} | Time: {epoch_time:.1f}s")

print(f"\nBest Val AUC: {best_val_auc:.4f}")

# ─── 9. FINAL TEST WITH TTA ──────────────────────────────────
print("\nLoading best model for final evaluation with TTA...")
model.load_state_dict(torch.load(best_model_path))
model.eval()

# Run TTA — create test datasets with each TTA transform
all_labels = []
tta_probs_list = []  # one entry per TTA transform

for tta_tf in tta_transforms:
    tta_dataset = datasets.ImageFolder(
        r"D:\6th sem\Minor\glaucoma-ai\dataset\test",
        transform=tta_tf
    )
    tta_loader = DataLoader(tta_dataset, batch_size=16, shuffle=False)

    probs_this_tta = []
    labels_this_tta = []

    with torch.no_grad():
        for images, labels in tta_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            probs_this_tta.extend(probs.cpu().numpy())
            labels_this_tta.extend(labels.numpy())

    tta_probs_list.append(np.array(probs_this_tta))
    all_labels = labels_this_tta

# Average probabilities across all TTA runs
avg_probs = np.mean(tta_probs_list, axis=0)
all_preds = np.argmax(avg_probs, axis=1)
all_labels = np.array(all_labels)

acc = np.mean(all_preds == all_labels) * 100
all_labels_bin = label_binarize(
    all_labels, classes=list(range(NUM_CLASSES))
)
auc = roc_auc_score(
    all_labels_bin, avg_probs, multi_class='ovr'
)

print(f"\nFinal Test Accuracy (with TTA): {acc:.2f}% | AUC: {auc:.4f}")
print("\n── Final Classification Report ──")
print(classification_report(all_labels, all_preds,
      target_names=train_dataset.classes))

# ─── 10. CONFUSION MATRIX ────────────────────────────────────
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=train_dataset.classes,
            yticklabels=train_dataset.classes)
plt.title(f'Confusion Matrix — Acc: {acc:.2f}% | AUC: {auc:.4f}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(
    r"D:\6th sem\Minor\glaucoma-ai\confusion_matrix_fusion.png", dpi=150
)
plt.show()
print("Confusion matrix saved!")

# ─── 11. SAMPLE PREDICTIONS VISUALIZATION ────────────────────
model.eval()
class_names = train_dataset.classes
samples_per_class = {i: [] for i in range(NUM_CLASSES)}
collected = {i: 0 for i in range(NUM_CLASSES)}

viz_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    CLAHETransform(),
    transforms.ToTensor(),
])
inf_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    CLAHETransform(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

viz_dataset = datasets.ImageFolder(
    r"D:\6th sem\Minor\glaucoma-ai\dataset\test",
    transform=viz_transforms
)
inf_dataset = datasets.ImageFolder(
    r"D:\6th sem\Minor\glaucoma-ai\dataset\test",
    transform=inf_transforms
)

indices = list(range(len(viz_dataset)))
random.shuffle(indices)

for idx in indices:
    img_viz, label = viz_dataset[idx]
    if collected[label] < 5:
        img_inf, _ = inf_dataset[idx]
        samples_per_class[label].append((img_viz, img_inf, label))
        collected[label] += 1
    if all(v == 5 for v in collected.values()):
        break

fig, axes = plt.subplots(NUM_CLASSES, 5, figsize=(18, NUM_CLASSES * 4))
fig.suptitle(
    "Sample Predictions per Class\n(True Label | Predicted | Confidence)",
    fontsize=14, fontweight='bold', y=1.01
)

for row, class_idx in enumerate(range(NUM_CLASSES)):
    for col, (img_viz, img_inf, true_label) in enumerate(samples_per_class[class_idx]):
        input_tensor = img_inf.unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)[0]
            pred_label = torch.argmax(probs).item()
            confidence = probs[pred_label].item() * 100

        img_display = img_viz.permute(1, 2, 0).numpy()
        img_display = np.clip(img_display, 0, 1)

        ax = axes[row, col]
        ax.imshow(img_display)
        ax.axis('off')

        is_correct = pred_label == true_label
        color = 'green' if is_correct else 'red'
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3)
            spine.set_visible(True)

        ax.set_title(
            f"True: {class_names[true_label]}\n"
            f"Pred: {class_names[pred_label]}\n"
            f"Conf: {confidence:.1f}%",
            fontsize=9, color=color, fontweight='bold'
        )

for row, class_idx in enumerate(range(NUM_CLASSES)):
    axes[row, 0].set_ylabel(
        class_names[class_idx].upper(),
        rotation=90, fontsize=11, fontweight='bold', labelpad=10
    )

plt.tight_layout()
plt.savefig(
    r"D:\6th sem\Minor\glaucoma-ai\sample_predictions.png",
    dpi=150, bbox_inches='tight'
)
plt.show()
print("Sample predictions visualization saved!")

import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, auc as sklearn_auc

# ─── 12. LEARNING CURVES (Loss & Accuracy) ──────────────────
def plot_learning_curves(train_losses, val_losses, val_accs):
    plt.figure(figsize=(12, 5))
    
    # Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss', color='blue', lw=2)
    plt.plot(val_losses, label='Val Loss', color='red', lw=2)
    plt.title('Model Loss Convergence', fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Accuracy Plot
    plt.subplot(1, 2, 2)
    plt.plot(val_accs, label='Val Accuracy', color='green', lw=2)
    plt.title('Validation Accuracy over Epochs', fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(r"D:\6th sem\Minor\glaucoma-ai\learning_curves.png", dpi=150)
    plt.show()

# Call this if you implemented the lists in the training loop
# plot_learning_curves(train_losses, val_losses, val_accs)

# ─── 13. ROC & PRECISION-RECALL CURVES (Per Class) ──────────
def plot_medical_curves(labels, probs, class_names):
    # Binarize labels for multi-class ROC
    labels_bin = label_binarize(labels, classes=list(range(len(class_names))))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    colors = ['blue', 'green', 'red', 'orange']
    
    for i in range(len(class_names)):
        # ROC Curve
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        roc_auc = sklearn_auc(fpr, tpr)
        ax1.plot(fpr, tpr, color=colors[i], lw=2, 
                 label=f'{class_names[i]} (AUC = {roc_auc:.3f})')
        
        # PR Curve
        precision, recall, _ = precision_recall_curve(labels_bin[:, i], probs[:, i])
        pr_auc = sklearn_auc(recall, precision)
        ax2.plot(recall, precision, color=colors[i], lw=2, 
                 label=f'{class_names[i]} (Avg Prec = {pr_auc:.3f})')

    # ROC Formatting
    ax1.plot([0, 1], [0, 1], 'k--', lw=2)
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('One-vs-Rest ROC Curves', fontweight='bold')
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    # PR Formatting
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curves', fontweight='bold')
    ax2.legend(loc="lower left")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(r"D:\6th sem\Minor\glaucoma-ai\roc_pr_curves.png", dpi=150)
    plt.show()

# Call using the TTA results from your code
plot_medical_curves(all_labels, avg_probs, train_dataset.classes)

# ─── 14. CLASS-WISE PERFORMANCE BAR CHART ───────────────────
def plot_metrics_bar(labels, preds, class_names):
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)
    df = pd.DataFrame(report).transpose().iloc[:-3, :3] # Exclude avg rows, keep Prec, Rec, F1
    
    df.plot(kind='bar', figsize=(10, 6), width=0.8)
    plt.title('Performance Metrics per Disease Class', fontweight='bold')
    plt.ylabel('Score')
    plt.xticks(rotation=0)
    plt.ylim(0, 1.1)
    plt.legend(loc='lower right')
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(r"D:\6th sem\Minor\glaucoma-ai\class_metrics_bar.png", dpi=150)
    plt.show()

plot_metrics_bar(all_labels, all_preds, train_dataset.classes)

# ─── 15. SAVE FINAL MODEL ────────────────────────────────────
torch.save(
    model.state_dict(),
    r"D:\6th sem\Minor\glaucoma-ai\glaucoma_fusion_model.pth"
)
print("Final model saved!")