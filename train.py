import argparse
import os
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_cifar10
from models.vgg import vgg8
from models.resnet import resnet18, resnet34


def parse_args():
    parser = argparse.ArgumentParser(description="Train CIFAR-10 models in NeuroSim framework")
    parser.add_argument(
        "--model",
        type=str,
        default="vgg8",
        choices=["vgg8", "resnet18", "resnet34"],
        help="model architecture",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="./datasets",
        help="root directory for datasets (CIFAR-10 will be under data_path/cifar10/)",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./models",
        help="directory to save trained models",
    )
    parser.add_argument("--batch_size", type=int, default=128, help="training batch size")
    parser.add_argument("--epochs", type=int, default=200, help="number of training epochs")
    parser.add_argument("--lr", type=float, default=0.1, help="initial learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="weight decay")
    parser.add_argument("--num_workers", type=int, default=4, help="data loader workers")
    parser.add_argument("--gpu", type=int, default=0, help="GPU id to use (if available)")
    parser.add_argument("--seed", type=int, default=1234, help="random seed")
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="early stopping patience on validation accuracy",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="only run evaluation on CIFAR-10 test set using a given checkpoint",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="path to checkpoint to resume from",
    )
    return parser.parse_args()


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    if name == "vgg8":
        # existing helper already fixes num_classes=10 internally
        model = vgg8(pretrained=None)
    elif name == "resnet18":
        model = resnet18(num_classes=num_classes)
    elif name == "resnet34":
        model = resnet34(num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model


def train_one_epoch(model, criterion, optimizer, loader, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if (batch_idx + 1) % 50 == 0:
            print(
                f"Epoch [{epoch}][{batch_idx + 1}/{len(loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    print(f"Train Epoch {epoch}: Loss {epoch_loss:.4f}, Acc {epoch_acc:.2f}%")
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, criterion, loader, device, epoch, split="Test"):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        loss_sum += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    loss_avg = loss_sum / total
    acc = 100.0 * correct / total
    print(f"{split} Epoch {epoch}: Loss {loss_avg:.4f}, Acc {acc:.2f}%")
    return loss_avg, acc


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # data loader: follow dataset.py/get_cifar10 convention
    cifar_root = os.path.join(args.data_path, "cifar10")
    train_loader, test_loader = get_cifar10(
        args.batch_size,
        data_root=cifar_root,
        train=True,
        val=True,
        num_workers=args.num_workers,
    )

    model = build_model(args.model, num_classes=10)
    model = model.to(device)

    start_epoch = 1
    best_acc = 0.0

    if args.resume:
        if os.path.isfile(args.resume):
            print(f"Loading checkpoint from {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint["state_dict"])
            start_epoch = checkpoint.get("epoch", 1)
            best_acc = checkpoint.get("best_acc", 0.0)
            print(
                f"Resumed from epoch {start_epoch}, best acc {best_acc:.2f}%"
            )
        else:
            print(f"Checkpoint not found: {args.resume}")

    # Evaluation-only mode: directly report test accuracy of the provided checkpoint
    if args.eval_only:
        if not args.resume:
            raise ValueError("--eval_only requires --resume to specify checkpoint path")
        print("Running evaluation only (no training).")
        evaluate(model, criterion=nn.CrossEntropyLoss(), loader=test_loader, device=device, epoch=0, split="Test")
        return

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[100, 150], gamma=0.1
    )

    os.makedirs(args.save_dir, exist_ok=True)
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_name = f"{args.model}_cifar10_{time_str}.pth"
    save_path = os.path.join(args.save_dir, save_name)

    no_improve_epochs = 0

    for epoch in range(start_epoch, args.epochs + 1):
        train_one_epoch(model, criterion, optimizer, train_loader, device, epoch)
        _, test_acc = evaluate(
            model, criterion, test_loader, device, epoch, split="Test"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            no_improve_epochs = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "state_dict": model.state_dict(),
                    "best_acc": best_acc,
                    "model": args.model,
                },
                save_path,
            )
            print(f"Saved new best model to {save_path} (Acc: {best_acc:.2f}%)")
        else:
            no_improve_epochs += 1

        if no_improve_epochs >= args.patience:
            print(
                f"Early stopping triggered after {args.patience} epochs "
                f"without improvement. Best Acc: {best_acc:.2f}%."
            )
            break

        scheduler.step()

    print(f"Training finished. Best Test Acc: {best_acc:.2f}%.")
    print(f"Final model saved at: {save_path}")


if __name__ == "__main__":
    main()

