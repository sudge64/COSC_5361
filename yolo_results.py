from utils.arguments import set_args
from utils.get_torch_device import torch_device
from utils.get_paths import load_yaml_config
import pprint
from ultralytics import YOLO

def print_confusion_matrix(cm, class_names):
    """Prints a clean, formatted confusion matrix to the terminal."""
    n_classes = len(class_names)
    col_width = max(max(len(name) for name in class_names), 4)
    
    header = f"{'True \\ Pred':>{col_width+14}}" + "".join(f"{name:>{col_width}}" for name in class_names)
    print("\n" + header)
    
    for i, true_name in enumerate(class_names):
        row = f"{true_name:>{col_width+10}}"
        for j in range(n_classes):
            row += f"{cm[i][j]:>{col_width}}"
        print(row)

def main():
    args = set_args()
    device = torch_device()
    cfg = load_yaml_config(args.data)

    model = YOLO(args.ckpt)
    results = model.val(data=args.data, plots=True)

    print(f"mAP50: {results.box.map50}")
    print(f"Precision: {results.box.p}")
    print(f"Recall: {results.box.r}")
    print(f"F1-Score: {results.box.f1}")

    pprint.pprint(results.summary())

    # Print Text-Based Confusion Matrix (Inspired by main.py)
    if hasattr(results, 'confusion_matrix') and results.confusion_matrix is not None:
        cm = results.confusion_matrix.matrix
        print("\n" + "="*40)
        print("TEXT-BASED CONFUSION MATRIX")
        print("="*40)
        print_confusion_matrix(cm, cfg['names'])

if __name__ == "__main__":
    main()
