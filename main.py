from utils.arguments import set_args
from utils.cnn_transformer_hybrid import CNNTransformerHybrid, CNNTransformerHybridEnsemble
from utils.get_paths import get_paths, load_yaml_config
from utils.image_data import extract_image_data
from utils.simple_cnn import SimpleCNN
from utils.torch_device import torch_device
from utils.training import load_checkpoint
from utils.training import train
from utils.YOLODatasetLoader import YOLODatasetLoader

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, precision_score, recall_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt

def print_confusion_matrix(cm, class_names):
    """Prints a clean, formatted confusion matrix to the terminal."""
    n_classes = len(class_names)
    col_width = max(max(len(name) for name in class_names), 4)
    
    header = f"{'True \\ Pred':>{col_width+14}}" + "".join(f"{name:>{col_width}}" for name in class_names)
    print(header)
    
    for i, true_name in enumerate(class_names):
        row = f"{true_name:>{col_width+10}}"
        for j in range(n_classes):
            row += f"{cm[i][j]:>{col_width}}"
        print(row)

def plot_confusion_matrix_heatmap(cm, class_names, filename):
    """Displays the confusion matrix as a color-coded heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    display.plot(ax=ax, cmap='Blues', colorbar=True, values_format='d')
    plt.title('Confusion Matrix Heatmap')
    plt.tight_layout()
    #plt.show()
    plt.savefig(filename)
    plt.close()

# Main
def main():
    args = set_args()

    device = torch_device()

    # Transforms (Must match training & inference)
    # Both SimpleCNN and the new hybrid use 32x32 input with simple normalization
    if args.hybrid:
        # Hybrid model uses data augmentation for regularization
        train_transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        # Test/inference uses only normalization (no augmentation)
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        model_type = "hybrid"
    else:
        # Simple CNN uses stronger augmentation to compete
        train_transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.RandomAffine(degrees=0, translate=(0.15, 0.15)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        transform = train_transform  # Same for simple CNN
        model_type = "cnn"

    # Note: train_transform is used for dataset, transform for inference

    # Load dataset paths
    cfg = load_yaml_config(args.data)
    print(cfg['names'])
    train_img, train_lbl = get_paths(cfg, args.data, 'train')
    test_img,  test_lbl  = get_paths(cfg, args.data, 'test')

    # Datasets & loaders
    # Use train_transform for training (with augmentation), transform for test (no augmentation)
    train_set = YOLODatasetLoader(train_img, train_lbl, transforms=train_transform if args.hybrid else transform)
    test_set = YOLODatasetLoader(test_img,  test_lbl,  transforms=transform)

    train_loader = DataLoader(train_set,
                              batch_size=32,
                              shuffle=True,
                              num_workers=2,
                              pin_memory=True)
    test_loader  = DataLoader(test_set, 
                              batch_size=32,
                              shuffle=False,
                              num_workers=2,
                              pin_memory=True)
                              
    if args.ml:
        X_train, y_train = extract_image_data(train_loader)
        X_test, y_test = extract_image_data(test_loader)

        model = LogisticRegression(solver='lbfgs')
        model.fit(X_train, y_train)

        y_pred = model.predict(y_test)
        acc = (y_pred == y_test).mean() * 100
        print(f"\nTest Accuracy (Logistic Regression): {acc:.2f}%")

        print(classification_report(y_test, y_pred))
        
        cm = confusion_matrix(y_test, y_pred)
        print_confusion_matrix(cm, cfg['names'])
        plot_confusion_matrix_heatmap(cm, cfg['names'], f"confusion_matrices/cm_ml_{args.epochs}.png")
        
        sys.exit(0)
    else:
        # Model, loss, optimiser, scaler
        if args.hybrid:
            # Use ensemble hybrid that combines CNN and transformer outputs
            # This often outperforms pure CNN because:
            # 1. CNN head preserves features the CNN learned
            # 2. Transformer adds global context modeling
            # 3. Fusion learns optimal combination
            model = CNNTransformerHybridEnsemble(
                num_classes=len(cfg['names']),
                embed_dim=24,
                num_heads=4,
                num_layers=1,
                freeze_cnn=False  # Train both CNN and transformer
            ).to(device)
        else:
            model = SimpleCNN(num_classes=len(cfg['names'])).to(device)

        criterion = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler(device=device)

        if args.optim:
            match args.optim:
                case "adamw":
                    optimizer = optim.AdamW(model.parameters(), lr=0.001, betas=(0.8, 0.999), eps=1e-8, weight_decay=args.weight_decay)
                case "sgd":
                    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        else:
            optimizer = None

    ckpt_path = Path(args.ckpt)
    start_epoch = 0
    cm = None
    
    # Load checkpoint
    if ckpt_path.is_file():
        # Load raw checkpoint to check for saved CM
        ckpt_data = torch.load(ckpt_path, map_location=device, weights_only=False)
        start_epoch, _ = load_checkpoint(ckpt_path, model,
                                         optimizer=optimizer,
                                         scaler=scaler,
                                         map_location=device)
        
        if 'confusion_matrix' in ckpt_data:
            cm = ckpt_data['confusion_matrix']
            print("\n[INFO] Loaded confusion matrix from checkpoint.")

    # Training
    if args.train:
        train(
            start_epoch, 
            args.epochs, 
            model, 
            train_loader, 
            test_loader, 
            criterion, 
            device, 
            optimizer, 
            scaler, 
            ckpt_path,
            test_img_paths=test_img,
            class_names=cfg['names'],
            model_type=model_type
        )

    model.eval()
    correct, total = 0, 0
    all_preds, all_targets = [], []
    
    with torch.no_grad():
        for imgs, targets in test_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            logits = model(imgs)
            _, pred = torch.max(logits, 1)
            total   += targets.size(0)
            correct += (pred == targets).sum().item()
            
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    print(f'\nTest accuracy: {100.0 * correct / total:.2f}%')
    precision = precision_score(all_targets, all_preds, average='weighted')
    recall = recall_score(all_targets, all_preds, average='weighted')
    f1 = f1_score(all_targets, all_preds, average='weighted')
    print(f"Weighted Precision: {precision:.4f}")
    print(f"Weighted Recall: {recall:.4f}")
    print(f"Weighted F1-Score: {f1:.4f}")

    mae = mean_absolute_error(all_targets, all_preds)
    mse = mean_squared_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"R²: {r2:.4f}")


    # Compute confusion matrix if not loaded from checkpoint
    if cm is None:
        cm = confusion_matrix(all_targets, all_preds)
        
    # Display results
    print_confusion_matrix(cm, cfg['names'])
    plot_confusion_matrix_heatmap(cm, cfg['names'], f"confusion_matrices/cm_{model_type}_{args.epochs}.png")

    # BATCH INFERENCE FROM DIRECTORY
    if getattr(args, 'image', None) is not None:
        print(f'\nRunning batch inference on directory: {args.image}')
        img_dir = Path(args.image)
        
        if not img_dir.is_dir():
            print(f"Error: {args.image} is not a valid directory.")
        else:
            img_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
            image_files = sorted([f for f in img_dir.iterdir() if f.suffix.lower() in img_extensions])
            
            if not image_files:
                print(f"No supported images found in {args.image}")
            else:
                for img_path in image_files:
                    img_pil = Image.open(img_path).convert('RGB')
                    
                    with torch.no_grad():
                        inp = transform(img_pil).unsqueeze(0).to(device)
                        logits = model(inp)
                        probs = torch.softmax(logits, dim=1)
                        pred_id = logits.argmax(dim=1).item()
                        pred_name = cfg['names'][pred_id]
                        confidence = probs[0, pred_id].item()
                        
                    print(f'{img_path.name}: {pred_name} ({confidence:.2%})')

                    # Display with cv2
                    img_cv2 = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
                    cv2.namedWindow("Inference Image", cv2.WINDOW_NORMAL)
                    cv2.resizeWindow('Inference Image', 640, 480)
                    cv2.imshow('Inference Image', img_cv2)
                    if cv2.waitKey(0) & 0xFF == ord(' '):  # Check for space key
                        pass
                    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
