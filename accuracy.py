import torch
from sklearn.metrics import f1_score

def check_accuracy_lstmFC(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, lengths, labels in dataloader:
            inputs, lengths, labels = inputs.to(device), lengths.to(device), labels.to(device)
            outputs = model(inputs, lengths)
            predicted = (outputs > 0.5).float()  # Threshold for sigmoid output
            correct += (predicted == labels).sum().item()
            total += labels.size(0) * labels.size(1)  # Total number of labels
    accuracy = correct / total if total > 0 else 0
    return accuracy

def check_f1_lstmFC(model, dataloader, device, threshold=0.5):
    model.eval()
    all_predicted = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, lengths, labels in dataloader:
            inputs, lengths, labels = inputs.to(device), lengths.to(device), labels.to(device)
            outputs = model(inputs, lengths)
            predicted = (torch.sigmoid(outputs) > threshold).float()
            all_predicted.append(predicted.cpu())
            all_labels.append(labels.cpu())
    
    all_predicted = torch.cat(all_predicted).numpy()
    all_labels = torch.cat(all_labels).numpy()
    
    f1_micro = f1_score(all_labels, all_predicted, average='micro', zero_division=0)
    f1_macro = f1_score(all_labels, all_predicted, average='macro', zero_division=0)
    
    return f1_micro, f1_macro