
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, f1_score
import numpy as np
import os
from tqdm import tqdm

from dataset import get_dataloaders
from model import ChestXrayModel

def train_model(epochs=10, batch_size=32, lr=1e-4, patience=3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")

    # Load Data
    print("Loading datasets...")
    train_loader, val_loader, pos_weights, classes = get_dataloaders(batch_size=batch_size)
    num_classes = len(classes)
    
    pos_weights = pos_weights.to(device)

    # Initialize Model
    model = ChestXrayModel(num_classes=num_classes).to(device)

    # Loss and Optimizer
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Early Stopping params
    best_val_auc = 0.0
    epochs_no_improve = 0

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 10)
        
        # Training Phase
        model.train()
        running_loss = 0.0
        
        for inputs, labels in tqdm(train_loader, desc="Training"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Train Loss: {epoch_loss:.4f}")
        
        # Validation Phase
        model.eval()
        val_running_loss = 0.0
        
        all_labels = []
        all_preds = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item() * inputs.size(0)
                
                probs = torch.sigmoid(outputs)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(probs.cpu().numpy())
                
        val_loss = val_running_loss / len(val_loader.dataset)
        
        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        
        try:
            # Macro AUC is mean of AUC for each class
            val_auc = roc_auc_score(all_labels, all_preds, average='macro')
        except ValueError:
            val_auc = 0.0
            print("Warning: Only one class present in y_true, AUC undefined.")
            
        print(f"Val Loss: {val_loss:.4f} | Val Macro AUC: {val_auc:.4f}")
        
        # Early Stopping check
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            epochs_no_improve = 0
            # Save the best model
            torch.save(model.state_dict(), 'xray_model.pth')
            print("Model improved and saved!")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epochs.")
            if epochs_no_improve >= patience:
                print("Early stopping triggered!")
                break

    print("\nTraining Complete.")
    print(f"Best Validation AUC: {best_val_auc:.4f}")

if __name__ == '__main__':
    # You can tweak batch_size based on your GPU RAM. If out of memory, reduce it (e.g., 16 or 8)
    train_model(epochs=10, batch_size=32, lr=1e-4)
