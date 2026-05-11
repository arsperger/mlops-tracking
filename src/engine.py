"""Циклы обучения и валидации с метриками + TensorBoard."""
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm


def train_epoch(model, dataloader, criterion, optimizer, device,
                writer=None, epoch=0):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    for batch_idx, (images, labels) in enumerate(tqdm(dataloader, desc='Training')):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        if writer is not None:
            writer.add_scalar('train/batch_loss', loss.item(),
                              epoch * len(dataloader) + batch_idx)
    return {
        'loss': running_loss / len(dataloader.dataset),
        'accuracy': accuracy_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds, average='binary'),
    }


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            running_loss += criterion(outputs, labels).item() * images.size(0)
            preds = torch.argmax(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return {
        'loss': running_loss / len(dataloader.dataset),
        'accuracy': accuracy_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds, average='binary'),
        'precision': precision_score(all_labels, all_preds, average='binary',
                                     zero_division=0),
        'recall': recall_score(all_labels, all_preds, average='binary',
                               zero_division=0),
    }
