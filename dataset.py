import os
import zipfile
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# Common mappings
CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", 
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", 
    "Pleural_Thickening", "Hernia"
]

def extract_dataset(zip_path="3. Chest X ray -images.zip", extract_to="images"):
    """
    Extracts the image zip file if the images folder doesn't exist or is empty.
    """
    if not os.path.exists(extract_to):
        os.makedirs(extract_to)
        
    # Check if folder is empty (or has few files)
    if len(os.listdir(extract_to)) < 10:
        print(f"Extracting {zip_path}... this may take a while.")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Extract taking into account the zip might contain an 'images' subfolder already
            zip_ref.extractall(".")
            # Some zips might extract into a nested folder, handle if needed
        print("Extraction complete.")

class ChestXrayDataset(Dataset):
    def __init__(self, dataframe, image_dir="images", transform=None):
        """
        Args:
            dataframe (pd.DataFrame): Dataframe containing Image Index and encoded labels.
            image_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform
        
        # Determine the columns that are our labels mapping
        self.label_cols = [c for c in self.dataframe.columns if c in CLASSES]

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = os.path.join(self.image_dir, self.dataframe.loc[idx, 'Image Index'])
        
        # Load image and convert to RGB (since pretrained models expect 3 channels)
        try:
            image = Image.open(img_name).convert('RGB')
        except FileNotFoundError:
            # Create a dummy blank image if a file is missing just to not crash the dataloader
            # Realistically, this shouldn't happen unless the zip is incomplete
            image = Image.new('RGB', (224, 224))

        labels = self.dataframe.loc[idx, self.label_cols].values.astype(float)
        labels = torch.tensor(labels, dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, labels

def prepare_dataframes(csv_path="3. Chest X-Ray labels.csv", test_size=0.2, random_state=42):
    """
    Reads the CSV, processes pipe-separated multi-labels, and splits by Patient ID.
    """
    # Import sklearn only when preparing train/val data so inference startup
    # does not depend on scipy/sklearn native binaries.
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MultiLabelBinarizer

    df = pd.read_csv(csv_path)

    # Convert "Finding Labels" to list
    df['labels_list'] = df['Finding Labels'].apply(lambda x: [label for label in x.split('|') if label != 'No Finding'])

    # Binarize labels
    mlb = MultiLabelBinarizer(classes=CLASSES)
    encoded_labels = mlb.fit_transform(df['labels_list'])
    
    # Add encoded labels as new columns
    encoded_df = pd.DataFrame(encoded_labels, columns=mlb.classes_)
    df = pd.concat([df, encoded_df], axis=1)

    # Perform patient-level split to prevent data leakage
    patients = df['Patient ID'].unique()
    train_patients, val_patients = train_test_split(patients, test_size=test_size, random_state=random_state)

    train_df = df[df['Patient ID'].isin(train_patients)]
    val_df = df[df['Patient ID'].isin(val_patients)]

    return train_df, val_df, mlb.classes_

def get_dataloaders(batch_size=32):
    """
    Returns train and validation PyTorch DataLoaders and class weights.
    """
    extract_dataset()
    
    train_df, val_df, classes = prepare_dataframes()
    
    # Calculate positive weights for BCEWithLogitsLoss to handle severe class imbalance
    # pos_weight = (number of negative samples) / (number of positive samples) for each class
    pos_weights = []
    for c in classes:
        pos_count = train_df[c].sum()
        neg_count = len(train_df) - pos_count
        weight = neg_count / pos_count if pos_count > 0 else 1.0
        pos_weights.append(weight)
        
    pos_weights_tensor = torch.tensor(pos_weights, dtype=torch.float32)

    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = ChestXrayDataset(train_df, transform=train_transform)
    val_dataset = ChestXrayDataset(val_df, transform=val_transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader, pos_weights_tensor, classes

if __name__ == '__main__':
    train_loader, val_loader, weights, classes = get_dataloaders()
    print(f"Num classes: {len(classes)}")
    print(f"Weights: {weights}")
    for images, labels in train_loader:
        print(f"Image batch shape: {images.shape}")
        print(f"Label batch shape: {labels.shape}")
        break
