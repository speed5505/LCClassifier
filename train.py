import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from lstmFC import LSTMFC
from accuracy import check_accuracy_lstmFC, check_f1_lstmFC
"""
Training script for the LSTM + Fully Connected model.

Function takes the model, training and validation data loaders which 
are PyTorch DataLoader objects, number of epochs, and learning rate as input. 
It trains the model using Binary Cross-Entropy with Logits loss for multi-label 
classification and prints the training and validation loss for each epoch.
"""
def trainLstmFC(model, train_loader, val_loader, num_epochs, learning_rate):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()  # Binary Cross-Entropy with Logits for multi-label classification
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            inputs, lengths, labels = batch
            inputs, lengths, labels = inputs.to(device), lengths.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs, lengths)
            loss = criterion(outputs, labels.float())
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}')
        print(f'Training Accuracy: {check_accuracy_lstmFC(model, train_loader, device):.4f}')
        f1_micro, f1_macro = check_f1_lstmFC(model, train_loader, device)
        print(f'Training F1 (micro): {f1_micro:.4f}, F1 (macro): {f1_macro:.4f}')

        # Validation step (optional)
        model.eval()
        with torch.no_grad():
            val_loss = 0
            for batch in val_loader:
                inputs, lengths, labels = batch
                inputs, lengths, labels = inputs.to(device), lengths.to(device), labels.to(device)
                outputs = model(inputs, lengths)

                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                avg_pred_labels = preds.sum(dim=1).float().mean()

                print("Avg predicted labels:", avg_pred_labels.item())

                loss = criterion(outputs, labels.float())
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f'Validation Loss: {avg_val_loss:.4f}')

# Top-1 target selection for multi-hot labels
def select_top1_target(labels):
    """
    labels: [batch, num_classes] many-hot tensor
    Returns: [batch] single label per sample
    """
    batch_targets = []
    for y in labels:
        true_indices = torch.nonzero(y).squeeze(1)
        if len(true_indices) == 0:
            # fallback: pick 0 if no label
            batch_targets.append(torch.tensor(0, device=y.device))
        else:
            # pick one randomly
            chosen = true_indices[torch.randint(len(true_indices), (1,), device=y.device)].item()
            batch_targets.append(torch.tensor(chosen, device=y.device))
    return torch.stack(batch_targets)

# Training loop
def train_lstm_top1(model, train_loader, val_loader, num_epochs=10, lr=1e-4, device=None,
                    factor=0.1, patience=15, min_lr=1e-8):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()  # single-label loss

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                    factor=factor, patience=patience,
                                                    min_lr=min_lr)

    # Lists to store loss per epoch
    train_losses = []
    val_losses = []
    val_top1_accs = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for X_batch, lengths, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch, lengths)
            # pick one correct label per sample
            targets = select_top1_target(y_batch)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # --- Validation ---
        model.eval()
        val_loss = 0
        correct_top1 = 0
        total_samples = 0
        with torch.no_grad():
            for X_batch, lengths, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                logits = model(X_batch, lengths)
                targets = select_top1_target(y_batch)
                loss = criterion(logits, targets)
                val_loss += loss.item()
                
                # top-1 prediction check
                preds = logits.argmax(dim=1)
                correct_top1 += (y_batch.gather(1, preds.unsqueeze(1)).squeeze(1) == 1).sum().item()
                total_samples += y_batch.size(0)
        
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        val_top1_acc = correct_top1 / total_samples
        val_top1_accs.append(val_top1_acc)

        scheduler.step(avg_val_loss)

        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {avg_train_loss:.4f} "
              f"Val Loss: {avg_val_loss:.4f} "
              f"Val Top-1 Accuracy: {val_top1_acc:.4f}")

    # Return lists of losses and top-1 accuracy per epoch
    return train_losses, val_losses, val_top1_accs