# %%
# ==================== Simple U-Net Model for DL-based Baseline ====================
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from tqdm import tqdm
import os
import pickle

class SimpleUNet(nn.Module):
 """Simplified U-Net for Gu→Dong distribution"""
 
 def __init__(self, processor, in_channels=92):
 super().__init__()
 self.processor = processor
 self.num_gu = len(processor.gu_to_index)
 self.num_dong = len(processor.dong_to_index)
 
 # Encoder (Downsampling)
 self.enc1 = self.conv_block(in_channels, 64)
 self.pool1 = nn.MaxPool2d(2) # 64->32
 
 self.enc2 = self.conv_block(64, 128)
 self.pool2 = nn.MaxPool2d(2) # 32->16
 
 self.enc3 = self.conv_block(128, 256)
 self.pool3 = nn.MaxPool2d(2) # 16->8
 
 self.enc4 = self.conv_block(256, 512)
 self.pool4 = nn.MaxPool2d(2) # 8->4
 
 # Bottleneck
 self.bottleneck = self.conv_block(512, 1024)
 
 # Decoder (Upsampling)
 self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2) # 4->8
 self.dec4 = self.conv_block(1024, 512) # 512 + 512 from skip
 
 self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2) # 8->16
 self.dec3 = self.conv_block(512, 256) # 256 + 256 from skip
 
 self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2) # 16->32
 self.dec2 = self.conv_block(256, 128) # 128 + 128 from skip
 
 self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2) # 32->64
 self.dec1 = self.conv_block(128, 64) # 64 + 64 from skip
 
 # Output
 self.out_conv = nn.Conv2d(64, 1, 1)
 
 # Dong-level prediction top FC layers
 self.fc1 = nn.Linear(64*64 + self.num_gu, 512)
 self.fc2 = nn.Linear(512, 256)
 self.fc3 = nn.Linear(256, self.num_dong)
 
 # mask register
 self.register_buffer('seoul_mask', 
 torch.tensor(processor.mask_generator.seoul_mask))
 
 def conv_block(self, in_channels, out_channels):
 """Basic convolution block"""
 return nn.Sequential(
 nn.Conv2d(in_channels, out_channels, 3, padding=1),
 nn.BatchNorm2d(out_channels),
 nn.ReLU(inplace=True),
 nn.Conv2d(out_channels, out_channels, 3, padding=1),
 nn.BatchNorm2d(out_channels),
 nn.ReLU(inplace=True)
)
 
 def forward(self, gu_heatmap, microscopic_images, gu_data):
 batch_size = gu_heatmap.shape[0]
 
 # input: Gu heatmap + 91 microscopic image
 x = torch.cat([gu_heatmap, microscopic_images], dim=1) # [B, 92, 64, 64]
 
 # Encoder
 e1 = self.enc1(x)
 p1 = self.pool1(e1)
 
 e2 = self.enc2(p1)
 p2 = self.pool2(e2)
 
 e3 = self.enc3(p2)
 p3 = self.pool3(e3)
 
 e4 = self.enc4(p3)
 p4 = self.pool4(e4)
 
 # Bottleneck
 b = self.bottleneck(p4)
 
 # Decoder
 u4 = self.up4(b)
 u4 = torch.cat([u4, e4], dim=1)
 d4 = self.dec4(u4)
 
 u3 = self.up3(d4)
 u3 = torch.cat([u3, e3], dim=1)
 d3 = self.dec3(u3)
 
 u2 = self.up2(d3)
 u2 = torch.cat([u2, e2], dim=1)
 d2 = self.dec2(u2)
 
 u1 = self.up1(d2)
 u1 = torch.cat([u1, e1], dim=1)
 d1 = self.dec1(u1)
 
 # Output
 out = self.out_conv(d1) # [B, 1, 64, 64]
 out = out * self.seoul_mask.unsqueeze(0).unsqueeze(0)
 
 # Flatten spatial features
 spatial_features = out.view(batch_size, -1) # [B, 64*64]
 
 # Combine with gu data
 combined = torch.cat([spatial_features, gu_data], dim=1) # [B, 64*64 + 25]
 
 # Predict dong values
 x = F.relu(self.fc1(combined))
 x = F.dropout(x, p=0.2, training=self.training)
 x = F.relu(self.fc2(x))
 x = F.dropout(x, p=0.2, training=self.training)
 dong_raw = self.fc3(x)
 
 # Apply constraints
 dong_predictions = self.apply_gu_constraints(dong_raw, gu_data)
 
 return dong_predictions
 
 def apply_gu_constraints(self, dong_raw, gu_data):
 """Gu-level sum constraints application"""
 batch_size = dong_raw.shape[0]
 dong_predictions = torch.zeros_like(dong_raw)
 
 for b in range(batch_size):
 for gu_idx, gu_code in enumerate(self.processor.gu_to_index.keys()):
 dong_codes = self.processor.gu_dong_mapping.get(gu_code, [])
 if dong_codes:
 dong_indices = [self.processor.dong_to_index[dc] for dc in dong_codes]
 
 # Softmax ratio calculation
 dong_logits = dong_raw[b, dong_indices]
 dong_probs = F.softmax(dong_logits, dim=0)
 
 # Gu value distribution
 gu_value = gu_data[b, gu_idx]
 dong_predictions[b, dong_indices] = gu_value * dong_probs
 
 return dong_predictions

class UNetDataset(Dataset):
 """U-Netfor dataset"""
 
 def __init__(self, processor, task_indices):
 self.processor = processor
 self.task_indices = task_indices
 
 # microscopic image tenfrom conversion
 self.microscopic_images = torch.tensor(
 processor.microscopic_images, 
 dtype=torch.float32
)
 
 def __len__(self):
 return len(self.task_indices)
 
 def __getitem__(self, idx):
 task_idx = self.task_indices[idx]
 task_data = self.processor.get_task_data(task_idx)
 
 return {
 'task_idx': task_idx,
 'gu_data': task_data['gu_data'],
 'dong_data': task_data['dong_data'],
 'gu_heatmap': task_data['gu_heatmap'],
 'microscopic_images': self.microscopic_images,
 'dataset_key': task_data['dataset_key']
 }

def train_unet_model(processor, n_splits=5, num_epochs=100):
 """U-Net model training and evaluation"""
 
 # results save directory
 save_dir = "baseline_results/unet"
 os.makedirs(save_dir, exist_ok=True)
 
 # GPU settings
 device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
 print(f"Using device: {device}")
 
 # K-fold settings
 all_task_indices = list(range(len(processor.dataset_keys)))
 kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
 
 # results save
 results = {'train': [], 'val': [], 'test': [], 'curves': []}
 
 for fold, (train_val_idx, test_idx) in enumerate(kfold.split(all_task_indices)):
 print(f"\n{'='*60}")
 print(f"Fold {fold+1}/{n_splits}")
 print(f"{'='*60}")
 
 # Train/Val split
 split_point = int(len(train_val_idx) * 0.85)
 train_idx = train_val_idx[:split_point]
 val_idx = train_val_idx[split_point:]
 
 train_indices = [all_task_indices[i] for i in train_idx]
 val_indices = [all_task_indices[i] for i in val_idx]
 test_indices = [all_task_indices[i] for i in test_idx]
 
 print(f"Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")
 
 # dataset generation
 train_dataset = UNetDataset(processor, train_indices)
 val_dataset = UNetDataset(processor, val_indices)
 test_dataset = UNetDataset(processor, test_indices)
 
 # DataLoader
 batch_size = 16
 train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
 val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
 test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
 
 # model initialization
 model = SimpleUNet(processor).to(device)
 print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
 
 optimizer = optim.Adam(model.parameters(), lr=0.001)
 scheduler = optim.lr_scheduler.ReduceLROnPlateau(
 optimizer, mode='min', factor=0.5, patience=5, verbose=True
)
 
 # training history
 val_r2_curve = []
 val_mse_curve = []
 val_mae_curve = []
 
 best_val_r2 = -float('inf')
 best_model_state = None
 
 # training
 for epoch in range(num_epochs):
 # Training
 model.train()
 train_losses = []
 
 pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
 for batch in pbar:
 try:
 # data preparation
 gu_heatmap = batch['gu_heatmap'].to(device)
 microscopic_images = batch['microscopic_images'].to(device)
 gu_data = batch['gu_data'].to(device)
 dong_data = batch['dong_data'].to(device)
 
 # Forward
 dong_pred = model(gu_heatmap, microscopic_images, gu_data)
 
 # Loss calculation
 mse_loss = F.mse_loss(dong_pred, dong_data)
 
 # constraints loss
 constraint_loss = 0
 for gu_idx, gu_code in enumerate(model.processor.gu_to_index.keys()):
 dong_codes = model.processor.gu_dong_mapping.get(gu_code, [])
 if dong_codes:
 dong_indices = [model.processor.dong_to_index[dc] for dc in dong_codes]
 pred_sum = dong_pred[:, dong_indices].sum(dim=1)
 true_sum = gu_data[:, gu_idx]
 constraint_loss += F.mse_loss(pred_sum, true_sum)
 
 total_loss = mse_loss + 0.1 * constraint_loss
 
 # Backward
 optimizer.zero_grad()
 total_loss.backward()
 torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
 optimizer.step()
 
 train_losses.append(total_loss.item())
 pbar.set_postfix({'loss': f'{total_loss.item():.4f}'})
 
 except RuntimeError as e:
 print(f"Error in training: {e}")
 torch.cuda.empty_cache()
 continue
 
 # Validation
 model.eval()
 val_predictions = []
 val_targets = []
 
 with torch.no_grad():
 for batch in val_loader:
 gu_heatmap = batch['gu_heatmap'].to(device)
 microscopic_images = batch['microscopic_images'].to(device)
 gu_data = batch['gu_data'].to(device)
 dong_data = batch['dong_data'].to(device)
 
 dong_pred = model(gu_heatmap, microscopic_images, gu_data)
 
 val_predictions.extend(dong_pred.cpu().numpy())
 val_targets.extend(dong_data.cpu().numpy()) # cpu() Dong after numpy()
 
 # Val metrics calculation
 val_predictions = np.array(val_predictions)
 val_targets = np.array(val_targets)
 val_r2 = r2_score(val_targets.flatten(), val_predictions.flatten())
 val_mse = mean_squared_error(val_targets.flatten(), val_predictions.flatten())
 val_mae = mean_absolute_error(val_targets.flatten(), val_predictions.flatten())
 
 val_r2_curve.append(val_r2)
 val_mse_curve.append(val_mse)
 val_mae_curve.append(val_mae)
 
 # best model save
 if val_r2 > best_val_r2:
 best_val_r2 = val_r2
 best_model_state = model.state_dict().copy()
 
 # scheduler update
 scheduler.step(val_mse)
 
 # output
 if epoch % 10 == 0:
 print(f"\nEpoch {epoch+1}: Val R²={val_r2:.4f}, MSE={val_mse:.4f}, MAE={val_mae:.4f}")
 
 # best model test
 if best_model_state is not None:
 model.load_state_dict(best_model_state)
 
 model.eval()
 test_predictions = []
 test_targets = []
 
 with torch.no_grad():
 for batch in test_loader:
 gu_heatmap = batch['gu_heatmap'].to(device)
 microscopic_images = batch['microscopic_images'].to(device)
 gu_data = batch['gu_data'].to(device)
 dong_data = batch['dong_data'].to(device)
 
 dong_pred = model(gu_heatmap, microscopic_images, gu_data)
 
 test_predictions.extend(dong_pred.cpu().numpy())
 test_targets.extend(dong_data.cpu().numpy()) # cpu() Dong after numpy()
 
 test_predictions = np.array(test_predictions)
 test_targets = np.array(test_targets)
 
 test_r2 = r2_score(test_targets.flatten(), test_predictions.flatten())
 test_mse = mean_squared_error(test_targets.flatten(), test_predictions.flatten())
 test_mae = mean_absolute_error(test_targets.flatten(), test_predictions.flatten())
 
 print(f"\nTest Results: R²={test_r2:.4f}, MSE={test_mse:.4f}, MAE={test_mae:.4f}")
 
 # results save
 results['test'].append({
 'fold': fold,
 'r2': test_r2,
 'mse': test_mse,
 'mae': test_mae
 })
 results['curves'].append({
 'fold': fold,
 'val_r2': np.array(val_r2_curve),
 'val_mse': np.array(val_mse_curve),
 'val_mae': np.array(val_mae_curve)
 })
 
 # memory cleanup
 del model
 torch.cuda.empty_cache()
 
 # results save
 with open(os.path.join(save_dir, 'results.pkl'), 'wb') as f:
 pickle.dump(results, f)
 
 # average performance output
 print("\n" + "="*60)
 print("Overall Performance (5-fold CV)")
 print("="*60)
 
 test_r2s = [r['r2'] for r in results['test']]
 test_mses = [r['mse'] for r in results['test']]
 test_maes = [r['mae'] for r in results['test']]
 
 print(f"U-Net:")
 print(f" Test R²: {np.mean(test_r2s):.4f} (±{np.std(test_r2s):.4f})")
 print(f" Test MSE: {np.mean(test_mses):.4f} (±{np.std(test_mses):.4f})")
 print(f" Test MAE: {np.mean(test_maes):.4f} (±{np.std(test_maes):.4f})")
 
 return results

# %%
# main execution
if __name__ == "__main__":
 # path settings (V3 Dongsame)
 BASE_DIR = "/mnt/network/eastlab_nas_psg/UUDM_project"
 GU_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/district_stat.geojson")
 DONG_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/subdistrict_stat.geojson")
 MICROSCOPIC_IMAGE_DIR = os.path.join(BASE_DIR, "land_use_image")
 
 print("🚀 U-Net Model training start")
 print("="*60)
 
 # V3from usage Dongsame processor load
 from final_V3 import SpatialDataProcessor
 
 processor = SpatialDataProcessor(
 GU_GEOJSON_PATH,
 DONG_GEOJSON_PATH,
 MICROSCOPIC_IMAGE_DIR,
 rank=0
)
 
 # U-Net model training and evaluation
 results = train_unet_model(processor, n_splits=5, num_epochs=100)
 
 print("\n✅ U-Net model evaluation complete!")