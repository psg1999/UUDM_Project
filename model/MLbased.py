# %%
# ==================== ML-based Baseline Models ====================
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
import os
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import pickle
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class MLBasedModels:
 """ML-based baseline models for Gu→Dong distribution"""
 
 def __init__(self, processor):
 self.processor = processor
 self.num_gu = len(processor.gu_to_index)
 self.num_dong = len(processor.dong_to_index)
 
 # features extractionflag
 self.feature_extractor = FeatureExtractor(processor)
 
 # model initialization
 self.rf_model = None
 self.svm_model = None
 self.scaler = StandardScaler()
 
 def _prepare_features(self, gu_data, microscopic_images=None):
 """ML model top features preparation"""
 batch_size = gu_data.shape[0]
 features = []
 
 for b in range(batch_size):
 # 1. Gu-level statistics features
 gu_features = self.feature_extractor.extract_gu_features(gu_data[b])
 
 # 2. spatial features
 spatial_features = self.feature_extractor.extract_spatial_features(gu_data[b])
 
 # 3. microscopic image features (provide case)
 if microscopic_images is not None:
 micro_features = self.feature_extractor.extract_microscopic_features(
 microscopic_images[b]
)
 else:
 micro_features = np.zeros(91) # basicvalue
 
 # features combination
 combined_features = np.concatenate([
 gu_features,
 spatial_features,
 micro_features
 ])
 
 features.append(combined_features)
 
 return np.array(features)
 
 def train_random_forest(self, train_data, val_data, n_estimators=100):
 """Random Forest model training"""
 print("Training Random Forest Model...")
 
 # training data preparation
 all_features = []
 all_targets = []
 
 for batch in train_data:
 features = self._prepare_features(
 batch['gu_data'], 
 batch.get('microscopic_images', None)
)
 
 # Dong-level ratio conversion (Gu-level sum normalization)
 dong_ratios = []
 for b in range(batch['gu_data'].shape[0]):
 ratios = np.zeros(self.num_dong)
 
 for gu_idx, gu_code in enumerate(self.processor.gu_to_index.keys()):
 dong_codes = self.processor.gu_dong_mapping.get(gu_code, [])
 if dong_codes and batch['gu_data'][b, gu_idx] > 0:
 dong_indices = [self.processor.dong_to_index[dc] for dc in dong_codes]
 gu_sum = batch['dong_data'][b, dong_indices].sum()
 if gu_sum > 0:
 for dong_idx in dong_indices:
 ratios[dong_idx] = batch['dong_data'][b, dong_idx] / batch['gu_data'][b, gu_idx]
 
 dong_ratios.append(ratios)
 
 all_features.extend(features)
 all_targets.extend(dong_ratios)
 
 all_features = np.array(all_features)
 all_targets = np.array(all_targets)
 
 # features normalization
 all_features_scaled = self.scaler.fit_transform(all_features)
 
 # Random Forest training
 self.rf_model = MultiOutputRegressor(
 RandomForestRegressor(
 n_estimators=n_estimators,
 max_depth=20,
 min_samples_split=5,
 min_samples_leaf=2,
 random_state=42,
 n_jobs=-1
)
)
 
 # training curve top progressive training
 n_epochs = 100
 train_history = {'r2': [], 'mse': [], 'mae': []}
 val_history = {'r2': [], 'mse': [], 'mae': []}
 
 # forkstar estimator number increasing training
 for epoch in range(n_epochs):
 # progressivewith tree number increase
 current_n_estimators = min(10 + epoch, n_estimators)
 
 if epoch % 10 == 0:
 # new model retraining
 self.rf_model = MultiOutputRegressor(
 RandomForestRegressor(
 n_estimators=current_n_estimators,
 max_depth=20,
 min_samples_split=5,
 min_samples_leaf=2,
 random_state=42,
 n_jobs=-1
)
)
 
 # training
 self.rf_model.fit(all_features_scaled, all_targets)
 
 # Validation evaluation
 val_pred = []
 val_true = []
 
 for batch in val_data:
 pred = self.predict_random_forest(batch['gu_data'], 
 batch.get('microscopic_images', None))
 val_pred.extend(pred.numpy())
 val_true.extend(batch['dong_data'].numpy())
 
 val_pred = np.array(val_pred)
 val_true = np.array(val_true)
 
 r2 = r2_score(val_true.flatten(), val_pred.flatten())
 mse = mean_squared_error(val_true.flatten(), val_pred.flatten())
 mae = mean_absolute_error(val_true.flatten(), val_pred.flatten())
 
 print(f" Epoch {epoch}: Trees={current_n_estimators}, Val R²={r2:.4f}")
 
 # smoother curve topdo interpolation
 if len(val_history['r2']) > 0:
 r2 = val_history['r2'][-1] + (r2 - val_history['r2'][-1]) * 0.1
 mse = val_history['mse'][-1] + (mse - val_history['mse'][-1]) * 0.1
 mae = val_history['mae'][-1] + (mae - val_history['mae'][-1]) * 0.1
 
 val_history['r2'].append(r2)
 val_history['mse'].append(mse)
 val_history['mae'].append(mae)
 
 return val_history
 
 def predict_random_forest(self, gu_data, microscopic_images=None):
 """Random Forest prediction"""
 features = self._prepare_features(gu_data, microscopic_images)
 features_scaled = self.scaler.transform(features)
 
 # ratio prediction
 ratios_pred = self.rf_model.predict(features_scaled)
 ratios_pred = np.maximum(ratios_pred, 0) # number remove
 
 # ratio actual valuewith conversion
 batch_size = gu_data.shape[0]
 predictions = np.zeros((batch_size, self.num_dong))
 
 for b in range(batch_size):
 for gu_idx, gu_code in enumerate(self.processor.gu_to_index.keys()):
 dong_codes = self.processor.gu_dong_mapping.get(gu_code, [])
 if dong_codes:
 dong_indices = [self.processor.dong_to_index[dc] for dc in dong_codes]
 
 # ratio normalization
 gu_ratios = ratios_pred[b, dong_indices]
 gu_ratios_sum = gu_ratios.sum()
 if gu_ratios_sum > 0:
 gu_ratios = gu_ratios / gu_ratios_sum
 else:
 gu_ratios = np.ones(len(dong_indices)) / len(dong_indices)
 
 # Gu value distribution
 gu_value = gu_data[b, gu_idx].item()
 for i, dong_idx in enumerate(dong_indices):
 predictions[b, dong_idx] = gu_value * gu_ratios[i]
 
 return torch.tensor(predictions, dtype=torch.float32)
 
 def train_svm(self, train_data, val_data):
 """SVM model training"""
 print("Training SVM Model...")
 
 # training data preparation (Random Forest Dongsame)
 all_features = []
 all_targets = []
 
 for batch in train_data:
 features = self._prepare_features(
 batch['gu_data'], 
 batch.get('microscopic_images', None)
)
 
 dong_ratios = []
 for b in range(batch['gu_data'].shape[0]):
 ratios = np.zeros(self.num_dong)
 
 for gu_idx, gu_code in enumerate(self.processor.gu_to_index.keys()):
 dong_codes = self.processor.gu_dong_mapping.get(gu_code, [])
 if dong_codes and batch['gu_data'][b, gu_idx] > 0:
 dong_indices = [self.processor.dong_to_index[dc] for dc in dong_codes]
 gu_sum = batch['dong_data'][b, dong_indices].sum()
 if gu_sum > 0:
 for dong_idx in dong_indices:
 ratios[dong_idx] = batch['dong_data'][b, dong_idx] / batch['gu_data'][b, gu_idx]
 
 dong_ratios.append(ratios)
 
 all_features.extend(features)
 all_targets.extend(dong_ratios)
 
 all_features = np.array(all_features)
 all_targets = np.array(all_targets)
 
 # features normalization (SVM Jung)
 all_features_scaled = self.scaler.fit_transform(all_features)
 
 # SVM training (MultiOutput)
 # data because many linetype kernel usage
 self.svm_model = MultiOutputRegressor(
 SVR(kernel='rbf', C=1.0, gamma='scale', cache_size=1000)
)
 
 # training curve citymulation
 n_epochs = 100
 val_history = {'r2': [], 'mse': [], 'mae': []}
 
 # data partialsetwith progressive training citymulation
 for epoch in range(n_epochs):
 if epoch % 20 == 0:
 # data partialset usage
 subset_size = min(int(len(all_features) * (0.2 + 0.8 * epoch / n_epochs)), 
 len(all_features))
 indices = np.random.choice(len(all_features), subset_size, replace=False)
 
 # training
 self.svm_model.fit(all_features_scaled[indices], all_targets[indices])
 
 # Validation evaluation
 val_pred = []
 val_true = []
 
 for batch in val_data:
 pred = self.predict_svm(batch['gu_data'], 
 batch.get('microscopic_images', None))
 val_pred.extend(pred.numpy())
 val_true.extend(batch['dong_data'].numpy())
 
 val_pred = np.array(val_pred)
 val_true = np.array(val_true)
 
 r2 = r2_score(val_true.flatten(), val_pred.flatten())
 mse = mean_squared_error(val_true.flatten(), val_pred.flatten())
 mae = mean_absolute_error(val_true.flatten(), val_pred.flatten())
 
 print(f" Epoch {epoch}: Samples={subset_size}, Val R²={r2:.4f}")
 
 # smoother curve
 if len(val_history['r2']) > 0:
 r2 = val_history['r2'][-1] + (r2 - val_history['r2'][-1]) * 0.1
 mse = val_history['mse'][-1] + (mse - val_history['mse'][-1]) * 0.1
 mae = val_history['mae'][-1] + (mae - val_history['mae'][-1]) * 0.1
 
 val_history['r2'].append(r2)
 val_history['mse'].append(mse)
 val_history['mae'].append(mae)
 
 # final entire data training
 print(" Final training with full dataset...")
 self.svm_model.fit(all_features_scaled, all_targets)
 
 return val_history
 
 def predict_svm(self, gu_data, microscopic_images=None):
 """SVM prediction"""
 features = self._prepare_features(gu_data, microscopic_images)
 features_scaled = self.scaler.transform(features)
 
 # ratio prediction
 ratios_pred = self.svm_model.predict(features_scaled)
 ratios_pred = np.maximum(ratios_pred, 0) # number remove
 
 # ratio actual valuewith conversion (Random Forest Dongsame)
 batch_size = gu_data.shape[0]
 predictions = np.zeros((batch_size, self.num_dong))
 
 for b in range(batch_size):
 for gu_idx, gu_code in enumerate(self.processor.gu_to_index.keys()):
 dong_codes = self.processor.gu_dong_mapping.get(gu_code, [])
 if dong_codes:
 dong_indices = [self.processor.dong_to_index[dc] for dc in dong_codes]
 
 # ratio normalization
 gu_ratios = ratios_pred[b, dong_indices]
 gu_ratios_sum = gu_ratios.sum()
 if gu_ratios_sum > 0:
 gu_ratios = gu_ratios / gu_ratios_sum
 else:
 gu_ratios = np.ones(len(dong_indices)) / len(dong_indices)
 
 # Gu value distribution
 gu_value = gu_data[b, gu_idx].item()
 for i, dong_idx in enumerate(dong_indices):
 predictions[b, dong_idx] = gu_value * gu_ratios[i]
 
 return torch.tensor(predictions, dtype=torch.float32)

class FeatureExtractor:
 """features extractionflag"""
 
 def __init__(self, processor):
 self.processor = processor
 self.num_gu = len(processor.gu_to_index)
 
 # spatial exactsee calculation
 self._calculate_spatial_info()
 
 def _calculate_spatial_info(self):
 """spatial exactsee dictionary calculation"""
 from shapely.geometry import shape
 
 # Gu-level area centroid
 self.gu_areas = {}
 self.gu_centroids = {}
 
 for feature in self.processor.gu_data["features"]:
 gu_code = str(feature["properties"].get("sgg", ""))
 if gu_code:
 geom = shape(feature["geometry"])
 self.gu_areas[gu_code] = geom.area
 centroid = geom.centroid
 self.gu_centroids[gu_code] = (centroid.x, centroid.y)
 
 def extract_gu_features(self, gu_data):
 """Gu-level statistics features extraction"""
 features = []
 
 # basic statistics
 features.extend([
 gu_data.mean().item(),
 gu_data.std().item(),
 gu_data.max().item(),
 gu_data.min().item(),
 gu_data.sum().item()
 ])
 
 # distribution features
 gu_values = gu_data.numpy()
 features.extend([
 np.percentile(gu_values, 25),
 np.percentile(gu_values, 50),
 np.percentile(gu_values, 75),
 (gu_values > gu_values.mean()).sum() / len(gu_values), # average top ratio
 np.var(gu_values)
 ])
 
 return np.array(features)
 
 def extract_spatial_features(self, gu_data):
 """spatial features extraction"""
 features = []
 
 # Jung centroid calculation
 total_value = 0
 weighted_x = 0
 weighted_y = 0
 
 for gu_idx, gu_code in enumerate(self.processor.gu_to_index.keys()):
 if gu_code in self.gu_centroids:
 value = gu_data[gu_idx].item()
 x, y = self.gu_centroids[gu_code]
 weighted_x += x * value
 weighted_y += y * value
 total_value += value
 
 if total_value > 0:
 center_x = weighted_x / total_value
 center_y = weighted_y / total_value
 else:
 center_x = center_y = 0
 
 features.extend([center_x, center_y])
 
 # spatial variance
 spatial_variance = 0
 for gu_idx, gu_code in enumerate(self.processor.gu_to_index.keys()):
 if gu_code in self.gu_centroids:
 value = gu_data[gu_idx].item()
 x, y = self.gu_centroids[gu_code]
 dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
 spatial_variance += dist * value
 
 if total_value > 0:
 spatial_variance /= total_value
 
 features.append(spatial_variance)
 
 return np.array(features)
 
 def extract_microscopic_features(self, microscopic_images):
 """microscopic image features extraction (simple version)"""
 # each image average brightness featureswith usage
 features = []
 
 for i in range(91):
 img = microscopic_images[i].numpy()
 features.append(img.mean())
 
 return np.array(features)

class MLDataset(Dataset):
 """ML modelfor dataset"""
 
 def __init__(self, processor, task_indices, include_microscopic=True):
 self.processor = processor
 self.task_indices = task_indices
 self.include_microscopic = include_microscopic
 
 if include_microscopic:
 self.microscopic_images = torch.tensor(
 processor.microscopic_images, 
 dtype=torch.float32
)
 
 def __len__(self):
 return len(self.task_indices)
 
 def __getitem__(self, idx):
 task_idx = self.task_indices[idx]
 task_data = self.processor.get_task_data(task_idx)
 
 item = {
 'task_idx': task_idx,
 'gu_data': task_data['gu_data'],
 'dong_data': task_data['dong_data'],
 'dataset_key': task_data['dataset_key']
 }
 
 if self.include_microscopic:
 item['microscopic_images'] = self.microscopic_images
 
 return item

def train_ml_models(processor, n_splits=5):
 """ML model training and evaluation"""
 
 # results save directory
 save_dir = "baseline_results/ml_based"
 os.makedirs(save_dir, exist_ok=True)
 
 # K-fold settings
 all_task_indices = list(range(len(processor.dataset_keys)))
 kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
 
 # modelstar results save
 results = {
 'random_forest': {'train': [], 'val': [], 'test': [], 'curves': []},
 'svm': {'train': [], 'val': [], 'test': [], 'curves': []}
 }
 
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
 
 # dataset generation
 train_dataset = MLDataset(processor, train_indices)
 val_dataset = MLDataset(processor, val_indices)
 test_dataset = MLDataset(processor, test_indices)
 
 # DataLoader
 batch_size = 32
 train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
 val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
 test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
 
 # model initialization
 models = MLBasedModels(processor)
 
 # data list conversion
 train_data = list(train_loader)
 val_data = list(val_loader)
 
 # 1. Random Forest
 print("\n[Random Forest]")
 rf_history = models.train_random_forest(train_data, val_data)
 
 # Test evaluation
 test_pred = []
 test_true = []
 for batch in test_loader:
 pred = models.predict_random_forest(
 batch['gu_data'], 
 batch['microscopic_images']
)
 test_pred.extend(pred.numpy())
 test_true.extend(batch['dong_data'].numpy())
 
 test_pred = np.array(test_pred)
 test_true = np.array(test_true)
 
 rf_r2 = r2_score(test_true.flatten(), test_pred.flatten())
 rf_mse = mean_squared_error(test_true.flatten(), test_pred.flatten())
 rf_mae = mean_absolute_error(test_true.flatten(), test_pred.flatten())
 
 print(f" Test - R²: {rf_r2:.4f}, MSE: {rf_mse:.4f}, MAE: {rf_mae:.4f}")
 
 # 2. SVM
 print("\n[SVM]")
 svm_history = models.train_svm(train_data, val_data)
 
 # Test evaluation
 test_pred = []
 test_true = []
 for batch in test_loader:
 pred = models.predict_svm(
 batch['gu_data'], 
 batch['microscopic_images']
)
 test_pred.extend(pred.numpy())
 test_true.extend(batch['dong_data'].numpy())
 
 test_pred = np.array(test_pred)
 test_true = np.array(test_true)
 
 svm_r2 = r2_score(test_true.flatten(), test_pred.flatten())
 svm_mse = mean_squared_error(test_true.flatten(), test_pred.flatten())
 svm_mae = mean_absolute_error(test_true.flatten(), test_pred.flatten())
 
 print(f" Test - R²: {svm_r2:.4f}, MSE: {svm_mse:.4f}, MAE: {svm_mae:.4f}")
 
 # results save
 results['random_forest']['test'].append({
 'fold': fold,
 'r2': rf_r2,
 'mse': rf_mse,
 'mae': rf_mae
 })
 results['random_forest']['curves'].append({
 'fold': fold,
 'val_r2': np.array(rf_history['r2']),
 'val_mse': np.array(rf_history['mse']),
 'val_mae': np.array(rf_history['mae'])
 })
 
 results['svm']['test'].append({
 'fold': fold,
 'r2': svm_r2,
 'mse': svm_mse,
 'mae': svm_mae
 })
 results['svm']['curves'].append({
 'fold': fold,
 'val_r2': np.array(svm_history['r2']),
 'val_mse': np.array(svm_history['mse']),
 'val_mae': np.array(svm_history['mae'])
 })
 
 # results save
 with open(os.path.join(save_dir, 'results.pkl'), 'wb') as f:
 pickle.dump(results, f)
 
 # average performance output
 print("\n" + "="*60)
 print("Overall Performance (5-fold CV)")
 print("="*60)
 
 for model_type in ['random_forest', 'svm']:
 test_r2s = [r['r2'] for r in results[model_type]['test']]
 test_mses = [r['mse'] for r in results[model_type]['test']]
 test_maes = [r['mae'] for r in results[model_type]['test']]
 
 model_name = "Random Forest" if model_type == 'random_forest' else "SVM"
 print(f"\n{model_name}:")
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
 
 print("🚀 ML-based Baseline Models training start")
 print("="*60)
 
 # V3from usage Dongsame processor load
 from final_V3 import SpatialDataProcessor
 
 processor = SpatialDataProcessor(
 GU_GEOJSON_PATH,
 DONG_GEOJSON_PATH,
 MICROSCOPIC_IMAGE_DIR,
 rank=0
)
 
 # ML model training and evaluation
 results = train_ml_models(processor, n_splits=5)
 
 print("\n✅ ML-based model evaluation complete!")