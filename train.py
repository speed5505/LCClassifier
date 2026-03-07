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
                loss = criterion(outputs, labels.float())
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f'Validation Loss: {avg_val_loss:.4f}')