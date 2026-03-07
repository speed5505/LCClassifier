import torch
import torch.nn as nn
from lstmFC import LSTMFC
"""
Evaluation script for the LSTM + Fully Connected model.
"""
def evaluateLstmFC(model, test_loader):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    all_outputs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs, lengths, labels = batch
            inputs, lengths, labels = inputs.to(device), lengths.to(device), labels.to(device)
            outputs = model(inputs, lengths)
            all_outputs.append(outputs.cpu())
            all_labels.append(labels.cpu())
    
    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)
    
    return all_outputs, all_labels