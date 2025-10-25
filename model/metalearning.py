# %%
# ==================== 1. library import and settings ====================
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import torch.multiprocessing as mp

import numpy as np
import pandas as pd
import os
import json
from PIL import Image
import gc
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import warnings
from datetime import datetime
from collections import defaultdict, OrderedDict
import cv2
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import copy

from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error

warnings.filterwarnings('ignore')

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

# %%
# ==================== 2. DDP initialization function ====================
def setup_ddp(rank, world_size):
 """DDP environment settings"""
 os.environ['MASTER_ADDR'] = 'localhost'
 os.environ['MASTER_PORT'] = '12355'
 
 dist.init_process_group(
 backend='nccl',
 init_method='env://',
 world_size=world_size,
 rank=rank
)
 
 torch.cuda.set_device(rank)
 print(f"[GPU {rank}] DDP initialization complete")

def cleanup_ddp():
 """DDP cleanup"""
 dist.destroy_process_group()

# %%
# ==================== 3. Gu-level distribution image generation module ====================
class GuDistributionVisualizer:
 """Gu-level distribution heatmap image conversion"""
 
 def __init__(self, mask_generator, img_size=64):
 self.mask_generator = mask_generator
 self.img_size = img_size
 
 def create_heatmap(self, gu_data, gu_to_index):
 """Gu-level data 64x64 heatmap image conversion"""
 heatmap = np.zeros((self.img_size, self.img_size), dtype=np.float32)
 
 # normalization (0-1 rangetop)
 gu_values = gu_data.numpy() if isinstance(gu_data, torch.Tensor) else gu_data
 min_val = gu_values.min()
 max_val = gu_values.max()
 if max_val > min_val:
 normalized_values = (gu_values - min_val) / (max_val - min_val)
 else:
 normalized_values = np.zeros_like(gu_values)
 
 # each Gu area value fill
 for gu_code, gu_idx in gu_to_index.items():
 if gu_code in self.mask_generator.gu_masks:
 mask = self.mask_generator.gu_masks[gu_code]
 value = normalized_values[gu_idx]
 heatmap += mask * value
 
 # Seoul boundary external 0with
 heatmap = heatmap * self.mask_generator.seoul_mask
 
 return torch.tensor(heatmap).unsqueeze(0) # [1, 64, 64]

# %%
# ==================== 4. spatial masking module ====================
class SpatialMaskGenerator:
 """Seoul, Gu, Dong boundary masking generation"""
 
 def __init__(self, gu_geojson_path, dong_geojson_path, img_size=64):
 self.gu_data = self._load_geojson(gu_geojson_path)
 self.dong_data = self._load_geojson(dong_geojson_path)
 self.img_size = img_size
 
 # Seoul entire boundary calculation
 self.seoul_boundary = self._get_seoul_boundary()
 
 # mask generation
 self.seoul_mask = self._create_seoul_mask()
 self.gu_masks = self._create_gu_masks()
 self.dong_masks = self._create_dong_masks()
 
 print(f"✅ masking complete: Seoul mask, {len(self.gu_masks)} Gu mask, {len(self.dong_masks)} Dong mask")
 
 def _load_geojson(self, filepath):
 with open(filepath, 'r', encoding='utf-8') as f:
 return json.load(f)
 
 def _get_seoul_boundary(self):
 """Seoul entire boundary calculation"""
 from shapely.geometry import shape
 all_coords = []
 for feature in self.gu_data["features"]:
 geom = shape(feature["geometry"])
 if geom.geom_type == 'Polygon':
 all_coords.extend(list(geom.exterior.coords))
 elif geom.geom_type == 'MultiPolygon':
 for poly in geom.geoms:
 all_coords.extend(list(poly.exterior.coords))
 
 min_x = min(coord[0] for coord in all_coords)
 max_x = max(coord[0] for coord in all_coords)
 min_y = min(coord[1] for coord in all_coords)
 max_y = max(coord[1] for coord in all_coords)
 
 return min_x, min_y, max_x, max_y
 
 def _normalize_coords(self, coords):
 """coordinates image size normalization"""
 min_x, min_y, max_x, max_y = self.seoul_boundary
 norm_coords = []
 
 for x, y in coords:
 norm_x = int((x - min_x) / (max_x - min_x) * (self.img_size - 1))
 norm_y = int((1 - (y - min_y) / (max_y - min_y)) * (self.img_size - 1))
 norm_coords.append((norm_x, norm_y))
 
 return norm_coords
 
 def _create_seoul_mask(self):
 """Seoul entire mask generation"""
 from shapely.geometry import shape
 mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
 
 for feature in self.gu_data["features"]:
 geom = shape(feature["geometry"])
 if geom.geom_type == 'Polygon':
 coords = self._normalize_coords(list(geom.exterior.coords))
 cv2.fillPoly(mask, [np.array(coords, dtype=np.int32)], 1)
 elif geom.geom_type == 'MultiPolygon':
 for poly in geom.geoms:
 coords = self._normalize_coords(list(poly.exterior.coords))
 cv2.fillPoly(mask, [np.array(coords, dtype=np.int32)], 1)
 
 return mask.astype(np.float32)
 
 def _create_gu_masks(self):
 """Gu-level mask generation"""
 from shapely.geometry import shape
 masks = {}
 
 for feature in self.gu_data["features"]:
 gu_code = str(feature["properties"].get("sgg", ""))
 if not gu_code:
 continue
 
 mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
 geom = shape(feature["geometry"])
 
 if geom.geom_type == 'Polygon':
 coords = self._normalize_coords(list(geom.exterior.coords))
 cv2.fillPoly(mask, [np.array(coords, dtype=np.int32)], 1)
 elif geom.geom_type == 'MultiPolygon':
 for poly in geom.geoms:
 coords = self._normalize_coords(list(poly.exterior.coords))
 cv2.fillPoly(mask, [np.array(coords, dtype=np.int32)], 1)
 
 masks[gu_code] = mask.astype(np.float32)
 
 return masks
 
 def _create_dong_masks(self):
 """Dong-level mask generation"""
 from shapely.geometry import shape
 masks = {}
 
 for feature in self.dong_data["features"]:
 dong_code = str(feature["properties"].get("adm_cd2", ""))
 if not dong_code:
 continue
 
 mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
 geom = shape(feature["geometry"])
 
 if geom.geom_type == 'Polygon':
 coords = self._normalize_coords(list(geom.exterior.coords))
 cv2.fillPoly(mask, [np.array(coords, dtype=np.int32)], 1)
 elif geom.geom_type == 'MultiPolygon':
 for poly in geom.geoms:
 coords = self._normalize_coords(list(poly.exterior.coords))
 cv2.fillPoly(mask, [np.array(coords, dtype=np.int32)], 1)
 
 masks[dong_code] = mask.astype(np.float32)
 
 return masks

# %%
# ==================== 5. data preprocessing class ====================
class SpatialDataProcessor:
 """spatial data preprocessing and masking integration"""
 
 def __init__(self, gu_geojson_path, dong_geojson_path, microscopic_image_dir, rank=0):
 self.gu_geojson_path = gu_geojson_path
 self.dong_geojson_path = dong_geojson_path
 self.microscopic_image_dir = microscopic_image_dir
 self.rank = rank
 
 # GeoJSON load
 self.gu_data = self._load_geojson(gu_geojson_path)
 self.dong_data = self._load_geojson(dong_geojson_path)
 
 # haveeffect dataset key extraction
 self.dataset_keys = self._extract_valid_dataset_keys()
 
 # Gu-Dong everyping
 self.gu_dong_mapping, self.dong_to_index, self.index_to_dong = self._create_gu_dong_mapping()
 self.gu_to_index = {gu: i for i, gu in enumerate(self.gu_dong_mapping.keys())}
 self.index_to_gu = {v: k for k, v in self.gu_to_index.items()}
 
 # masking generation
 self.mask_generator = SpatialMaskGenerator(gu_geojson_path, dong_geojson_path)
 
 # Gu-level distribution visualizationflag add
 self.gu_visualizer = GuDistributionVisualizer(self.mask_generator)
 
 # 91 microscopic image load and masking
 self.microscopic_images = self._load_and_mask_microscopic_images()
 
 # Dong-level microscopic pattern extraction
 self.dong_microscopic_patterns = self._extract_dong_microscopic_patterns()
 
 if rank == 0:
 print(f"✅ preprocessing complete: {len(self.dataset_keys)} task, {len(self.gu_to_index)} Gu, {len(self.dong_to_index)} Dong")
 print(f"✅ Dong-level microscopic pattern extraction complete: {self.dong_microscopic_patterns.shape}")
 
 def _load_geojson(self, filepath):
 with open(filepath, 'r', encoding='utf-8') as f:
 return json.load(f)
 
 def _extract_valid_dataset_keys(self):
 """Dongvalue 0person task exclude"""
 gu_props = self.gu_data["features"][0]["properties"]
 dong_props = self.dong_data["features"][0]["properties"]
 
 exclude_keys = {
 'geometry', 'OBJECTID', 'adm_cd', 'sgg', 'ADM_DR_CD',
 'adm_cd2', 'SIG_CD', 'Gucode', 'rowexactDongcode', 'adm_nm',
 'sido', 'sidonm', 'temp', 'sggnm', 'adm_cd8', 'index'
 }
 
 common_keys = set(gu_props.keys()) & set(dong_props.keys())
 candidate_keys = common_keys - exclude_keys
 
 valid_keys = []
 for key in candidate_keys:
 has_nonzero = any(
 float(feature["properties"].get(key, 0) or 0) != 0
 for feature in self.dong_data["features"]
)
 if has_nonzero:
 valid_keys.append(key)
 
 return valid_keys
 
 def _create_gu_dong_mapping(self):
 """Gu-Dong everyping generation"""
 mapping = defaultdict(list)
 dong_to_index = {}
 index_to_dong = {}
 dong_index = 0
 
 for dong_feature in self.dong_data["features"]:
 props = dong_feature["properties"]
 
 gu_code = str(props.get('sgg', props.get('Gucode', '')))
 dong_code = str(props.get('adm_cd2', props.get('rowexactDongcode', '')))
 
 if gu_code and dong_code:
 mapping[gu_code].append(dong_code)
 
 if dong_code not in dong_to_index:
 dong_to_index[dong_code] = dong_index
 index_to_dong[dong_index] = dong_code
 dong_index += 1
 
 return dict(mapping), dong_to_index, index_to_dong
 
 def _load_and_mask_microscopic_images(self):
 """91 microscopic image load and masking application"""
 images = []
 png_files = sorted([f for f in os.listdir(self.microscopic_image_dir) if f.lower().endswith('.png')])
 
 seoul_mask = self.mask_generator.seoul_mask
 
 for i in range(91):
 if i < len(png_files):
 filepath = os.path.join(self.microscopic_image_dir, png_files[i])
 img = Image.open(filepath).convert('L').resize((64, 64))
 img_array = np.array(img, dtype=np.float32) / 255.0
 else:
 img_array = np.random.rand(64, 64).astype(np.float32)
 
 masked_img = img_array * seoul_mask
 images.append(masked_img)
 
 return np.stack(images, axis=0) # [91, 64, 64]
 
 def _extract_dong_microscopic_patterns(self):
 """each Dong-level 91 microscopic image pattern extraction"""
 dong_patterns = []
 
 for dong_idx in range(len(self.dong_to_index)):
 dong_code = self.index_to_dong[dong_idx]
 
 if dong_code in self.mask_generator.dong_masks:
 dong_mask = self.mask_generator.dong_masks[dong_code]
 dong_area = dong_mask.sum() + 1e-8
 
 # each microscopic image for Dong area averagevalue calculation
 pattern = []
 for micro_img in self.microscopic_images:
 # Dong areafrom microscopic image averagevalue
 masked_area = micro_img * dong_mask
 avg_value = masked_area.sum() / dong_area
 pattern.append(avg_value)
 
 dong_patterns.append(pattern)
 else:
 # mask no case 0with initialization
 dong_patterns.append([0.0] * 91)
 
 return torch.tensor(dong_patterns, dtype=torch.float32) # [num_dong, 91]
 
 def get_task_data(self, task_idx):
 """specialexact task Gu-level, Dong-level data extraction"""
 dataset_key = self.dataset_keys[task_idx]

 # Gu-level data
 gu_values = []
 for gu_code in self.gu_dong_mapping.keys():
 value = 0.0
 for feature in self.gu_data["features"]:
 if str(feature["properties"].get("sgg", "")) == gu_code:
 value = float(feature["properties"].get(dataset_key, 0) or 0)
 break
 gu_values.append(value)

 # Dong-level data
 dong_values = []
 dong_to_gu = {}

 for dong_code in self.dong_to_index.keys():
 value = 0.0
 for feature in self.dong_data["features"]:
 if str(feature["properties"].get("adm_cd2", "")) == dong_code:
 value = float(feature["properties"].get(dataset_key, 0) or 0)
 gu_code = str(feature["properties"].get("sgg", ""))
 dong_to_gu[dong_code] = gu_code
 break
 dong_values.append(value)

 # Gu-level Dong values sum calculation
 gu_dong_sums = {}
 for gu_code in self.gu_dong_mapping.keys():
 dong_codes = self.gu_dong_mapping[gu_code]
 dong_sum = 0.0
 for dong_code in dong_codes:
 if dong_code in self.dong_to_index:
 dong_idx = self.dong_to_index[dong_code]
 dong_sum += dong_values[dong_idx]
 gu_dong_sums[gu_code] = dong_sum

 # Gu-level value Dong sum samevaluedoalsohistory adjustment
 adjusted_dong_values = dong_values.copy()

 for gu_idx, gu_code in enumerate(self.gu_dong_mapping.keys()):
 gu_value = gu_values[gu_idx]
 dong_codes = self.gu_dong_mapping[gu_code]

 if dong_codes and gu_dong_sums[gu_code] > 0:
 adjustment_ratio = gu_value / gu_dong_sums[gu_code]

 for dong_code in dong_codes:
 if dong_code in self.dong_to_index:
 dong_idx = self.dong_to_index[dong_code]
 adjusted_dong_values[dong_idx] = dong_values[dong_idx] * adjustment_ratio

 # normalization (ratio conversion)
 seoul_sum = sum(gu_values) + 1e-8
 gu_normalized = torch.tensor([(x / seoul_sum) * 10000 for x in gu_values], dtype=torch.float32)
 dong_normalized = torch.tensor([(x / seoul_sum) * 10000 for x in adjusted_dong_values], dtype=torch.float32)

 seoul_total = torch.tensor(10000.0, dtype=torch.float32)

 # Gu-level distribution image generation
 gu_heatmap = self.gu_visualizer.create_heatmap(gu_normalized, self.gu_to_index)

 return {
 'gu_data': gu_normalized,
 'dong_data': dong_normalized,
 'gu_heatmap': gu_heatmap,
 'seoul_total': seoul_total,
 'dataset_key': dataset_key,
 'original_sum': seoul_sum,
 'dong_microscopic_patterns': self.dong_microscopic_patterns
 }

# %%
# ==================== 6. dataset class ====================
class MetaLearningDataset(Dataset):
 """meta-learningfor dataset"""
 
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
 'seoul_total': task_data['seoul_total'],
 'microscopic_images': self.microscopic_images,
 'dong_microscopic_patterns': task_data['dong_microscopic_patterns'],
 'dataset_key': task_data['dataset_key']
 }

# %%
# ==================== 7. Query Phase Network ====================
class QueryPhaseNetwork(nn.Module):
 """Query Phase: Gu→Dong distribution network"""
 
 def __init__(self, processor, hidden_dim=128):
 super().__init__()
 self.processor = processor
 self.num_gu = len(processor.gu_to_index)
 self.num_dong = len(processor.dong_to_index)
 
 # Gu-level image personcodemore (GroupNorm usage)
 self.gu_encoder = nn.Sequential(
 nn.Conv2d(1, 16, 3, padding=1),
 nn.GroupNorm(4, 16),
 nn.ReLU(),
 nn.MaxPool2d(2),
 nn.Conv2d(16, 32, 3, padding=1),
 nn.GroupNorm(8, 32),
 nn.ReLU(),
 nn.AdaptiveAvgPool2d((8, 8)),
 nn.Flatten(),
 nn.Linear(32 * 8 * 8, hidden_dim)
)
 
 # Jungalso combination
 self.feature_combiner = nn.Sequential(
 nn.Linear(hidden_dim + 91, 256),
 nn.ReLU(),
 nn.Dropout(0.2),
 nn.Linear(256, hidden_dim)
)
 
 # Gu/Dong embedding
 self.gu_embeddings = nn.Parameter(torch.randn(self.num_gu, hidden_dim) * 0.01)
 self.dong_embeddings = nn.Parameter(torch.randn(self.num_dong, hidden_dim) * 0.01)
 
 # pattern matching (simple version)
 self.pattern_scorer = nn.Sequential(
 nn.Linear(91 * 2, 64),
 nn.ReLU(),
 nn.Linear(64, 1),
 nn.Sigmoid()
)
 
 def forward(self, gu_heatmap, gu_data, learned_importance, dong_microscopic_patterns):
 batch_size = gu_heatmap.shape[0]
 device = gu_heatmap.device
 
 # Gu image features
 gu_features = self.gu_encoder(gu_heatmap)
 
 # Jungalso combination
 combined_features = torch.cat([gu_features, learned_importance], dim=-1)
 spatial_features = self.feature_combiner(combined_features)
 
 # Dong-level prediction
 dong_predictions = torch.zeros(batch_size, self.num_dong).to(device)
 
 for gu_idx, gu_code in enumerate(self.processor.gu_dong_mapping.keys()):
 dong_codes = self.processor.gu_dong_mapping[gu_code]
 if not dong_codes:
 continue
 
 dong_indices = [self.processor.dong_to_index[dc] for dc in dong_codes]
 
 # Gu features
 gu_feature = spatial_features + self.gu_embeddings[gu_idx]
 
 # Dong similaralso
 dong_embs = self.dong_embeddings[dong_indices]
 similarities = torch.matmul(gu_feature, dong_embs.t())
 
 # pattern matching (simplification)
 pattern_scores = []
 for dong_idx in dong_indices:
 dong_pattern = dong_microscopic_patterns[dong_idx] # [91]
 combined_pattern = torch.cat([
 learned_importance,
 dong_pattern.unsqueeze(0).expand(batch_size, -1)
 ], dim=-1) # [batch, 91*2]
 
 score = self.pattern_scorer(combined_pattern)
 pattern_scores.append(score)
 
 if pattern_scores:
 pattern_scores = torch.cat(pattern_scores, dim=-1)
 # pattern pointnumber similaralso adjustment
 adjusted_similarities = similarities * (1 + 0.3 * pattern_scores)
 else:
 adjusted_similarities = similarities
 
 # Softmax distribution
 distribution = F.softmax(adjusted_similarities, dim=-1)
 
 # Gu value distribution
 gu_value = gu_data[:, gu_idx].unsqueeze(-1)
 dong_predictions[:, dong_indices] = gu_value * distribution
 
 return dong_predictions

# %%
# ==================== 8. stableperson MAML model ====================
class StableMAMLModel(nn.Module):
 """stableperson Inner Loop include MAML model"""
 
 def __init__(self, processor, inner_lr=0.01, inner_steps=5):
 super().__init__()
 self.processor = processor
 self.inner_lr = inner_lr
 self.inner_steps = inner_steps
 
 # Support Network (BatchNorm fornew GroupNorm usage)
 self.support_network = nn.ModuleDict({
 # microscopic image personcodemore
 'encoder': nn.Sequential(
 nn.Conv2d(1, 16, 3, padding=1),
 nn.GroupNorm(4, 16), # BatchNorm fornew GroupNorm
 nn.ReLU(),
 nn.MaxPool2d(2),
 nn.Conv2d(16, 32, 3, padding=1),
 nn.GroupNorm(8, 32),
 nn.ReLU(),
 nn.AdaptiveAvgPool2d((8, 8))
),
 'encoder_fc': nn.Linear(32 * 8 * 8, 128),
 
 # Jungalso prediction
 'importance_fc1': nn.Linear(128, 256),
 'importance_fc2': nn.Linear(256, 91),
 
 # Gu reGuSeong
 'gu_fc1': nn.Linear(128 * 91, 512),
 'gu_fc2': nn.Linear(512, 25)
 })
 
 # Query Network (inner loop impact not receive not)
 self.query_network = QueryPhaseNetwork(processor)
 
 # training ability inner learning rate
 self.inner_lr_tensor = nn.Parameter(torch.tensor(inner_lr))
 
 # Seoul mask
 self.register_buffer('seoul_mask', 
 torch.tensor(processor.mask_generator.seoul_mask))
 
 def support_forward(self, microscopic_images, params=None):
 """Support Network Forward (Inner Loopfor)"""
 batch_size = microscopic_images.shape[0]
 
 # parameters nowith current parameters usage
 if params is None:
 params = dict(self.support_network.named_parameters())
 
 # 1. microscopic image person encoding
 micro_features = []
 for i in range(91):
 img = microscopic_images[:, i:i+1] * self.seoul_mask.unsqueeze(0).unsqueeze(0)
 
 # Encoder forward (functional API usage)
 x = img
 # Conv1
 x = F.conv2d(x, params['encoder.0.weight'], params['encoder.0.bias'], padding=1)
 x = F.group_norm(x, 4, params['encoder.1.weight'], params['encoder.1.bias'])
 x = F.relu(x)
 x = F.max_pool2d(x, 2)
 
 # Conv2
 x = F.conv2d(x, params['encoder.4.weight'], params['encoder.4.bias'], padding=1)
 x = F.group_norm(x, 8, params['encoder.5.weight'], params['encoder.5.bias'])
 x = F.relu(x)
 x = F.adaptive_avg_pool2d(x, (8, 8))
 
 # Flatten and FC
 x = x.flatten(1)
 x = F.linear(x, params['encoder_fc.weight'], params['encoder_fc.bias'])
 x = F.relu(x)
 
 micro_features.append(x)
 
 micro_features = torch.stack(micro_features, dim=1) # [batch, 91, 128]
 
 # 2. Jungalso prediction
 aggregated = micro_features.mean(dim=1) # [batch, 128]
 importance = F.linear(aggregated, params['importance_fc1.weight'], params['importance_fc1.bias'])
 importance = F.relu(importance)
 importance = F.linear(importance, params['importance_fc2.weight'], params['importance_fc2.bias'])
 importance = F.softmax(importance, dim=-1)
 
 # 3. Gu reGuSeong
 weighted_features = micro_features * importance.unsqueeze(-1)
 combined = weighted_features.view(batch_size, -1)
 
 gu_recon = F.linear(combined, params['gu_fc1.weight'], params['gu_fc1.bias'])
 gu_recon = F.relu(gu_recon)
 gu_recon = F.linear(gu_recon, params['gu_fc2.weight'], params['gu_fc2.bias'])
 gu_recon = F.softmax(gu_recon, dim=-1)
 
 return importance, gu_recon
 
 def inner_loop(self, support_images, support_gu, train_mode=True):
 """Inner Loop execution (FOMAML method)"""
 # current parameters copy
 fast_weights = OrderedDict(self.support_network.named_parameters())
 
 # Inner Loop
 for step in range(self.inner_steps):
 # Forward
 importance, gu_pred = self.support_forward(support_images, fast_weights)
 support_loss = F.mse_loss(gu_pred, support_gu)
 
 # Backward (FOMAML: first-order only)
 if train_mode:
 # Gradient calculation
 grads = torch.autograd.grad(
 support_loss, 
 fast_weights.values(),
 create_graph=False, # FOMAML: 2difference differentiation not do
 retain_graph=(step < self.inner_steps - 1)
)
 
 # parameters update
 fast_weights = OrderedDict(
 (name, param - self.inner_lr_tensor * grad)
 for (name, param), grad in zip(fast_weights.items(), grads)
)
 
 # final importance calculation
 final_importance, final_gu_pred = self.support_forward(support_images, fast_weights)
 final_support_loss = F.mse_loss(final_gu_pred, support_gu)
 
 return final_importance, final_support_loss
 
 def forward(self, batch, is_train=True):
 """entire Forward (Support + Query)"""
 # 1. Support Phase with Inner Loop
 support_images = batch['microscopic_images']
 support_gu = batch['gu_data']
 
 # Inner Loop execution
 learned_importance, support_loss = self.inner_loop(
 support_images, 
 support_gu, 
 train_mode=is_train
)
 
 # 2. Query Phase
 # dong_microscopic_patterns differencemember process
 dong_patterns = batch['dong_microscopic_patterns']
 if dong_patterns.dim() == 3:
 dong_patterns = dong_patterns[0]
 
 # Query network inner loop impact none
 dong_predictions = self.query_network(
 batch['gu_heatmap'],
 batch['gu_data'],
 learned_importance.detach() if is_train else learned_importance,
 dong_patterns
)
 
 # 3. Gu-level sum constraint application
 dong_predictions = self.apply_gu_constraints(
 dong_predictions,
 batch['gu_data']
)
 
 return {
 'dong_predictions': dong_predictions,
 'learned_importance': learned_importance,
 'support_loss': support_loss
 }
 
 def apply_gu_constraints(self, dong_pred, gu_data):
 """Gu-level sum constraints application"""
 batch_size = dong_pred.shape[0]
 constrained_pred = dong_pred.clone()
 
 for b in range(batch_size):
 for gu_idx, gu_code in enumerate(self.processor.gu_dong_mapping.keys()):
 dong_codes = self.processor.gu_dong_mapping[gu_code]
 if dong_codes:
 dong_indices = [self.processor.dong_to_index[dc] for dc in dong_codes]
 
 # current sum target sum
 current_sum = constrained_pred[b, dong_indices].sum()
 target_sum = gu_data[b, gu_idx]
 
 # ratio adjustment
 if current_sum > 1e-8:
 ratio = target_sum / current_sum
 constrained_pred[b, dong_indices] *= ratio
 
 return constrained_pred

# %%
# ==================== 9. DDP meta-learning trainingflag ====================
class DDPMetaLearner:
 """DDP support meta-learning trainingflag"""
 
 def __init__(self, model, rank, world_size, meta_lr=0.001, support_weight=0.3):
 self.rank = rank
 self.world_size = world_size
 self.device = torch.device(f'cuda:{rank}')
 self.support_weight = support_weight
 
 # model device Dong after DDP wrapping
 self.model = model.to(self.device)
 self.model = DDP(self.model, device_ids=[rank], find_unused_parameters=True)
 
 self.meta_optimizer = optim.Adam(
 self.model.parameters(), 
 lr=meta_lr
)
 
 self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
 self.meta_optimizer, 
 mode='min', 
 factor=0.5, 
 patience=5,
 verbose=True if rank == 0 else False
)
 
 def compute_query_loss(self, outputs, targets):
 """Query Phase loss calculation"""
 dong_pred = outputs['dong_predictions']
 dong_true = targets['dong_data']
 
 # topfor MSE Loss
 relative_error = (dong_pred - dong_true) ** 2 / (dong_true ** 2 + 100)
 mse_loss = relative_error.mean()
 
 # constraints Loss
 constraint_loss = 0
 gu_data = targets['gu_data']
 num_constraints = 0
 
 # DDP modelperson surepersondo processor approach
 if hasattr(self.model, 'module'):
 processor = self.model.module.processor
 else:
 processor = self.model.processor
 
 for gu_idx, gu_code in enumerate(processor.gu_dong_mapping.keys()):
 dong_codes = processor.gu_dong_mapping[gu_code]
 if dong_codes:
 dong_indices = [processor.dong_to_index[dc] for dc in dong_codes]
 
 pred_sum = dong_pred[:, dong_indices].sum(dim=1)
 true_sum = gu_data[:, gu_idx]
 
 relative_constraint = (pred_sum - true_sum) ** 2 / (true_sum ** 2 + 100)
 constraint_loss += relative_constraint.mean()
 num_constraints += 1
 
 if num_constraints > 0:
 constraint_loss = constraint_loss / num_constraints
 
 query_loss = mse_loss + 0.5 * constraint_loss
 
 return query_loss, mse_loss, constraint_loss
 
 def train_step(self, batch):
 """DDP training step"""
 self.model.train()
 
 # data device Dong
 batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
 for k, v in batch.items()}
 
 # Forward pass (inner loop include)
 outputs = self.model(batch, is_train=True)
 
 # Query Loss calculation
 targets = {
 'gu_data': batch['gu_data'],
 'dong_data': batch['dong_data']
 }
 
 query_loss, mse_loss, constraint_loss = self.compute_query_loss(outputs, targets)
 support_loss = outputs['support_loss']
 
 # Total Meta Loss
 meta_loss = query_loss + self.support_weight * support_loss
 
 # Backward pass
 self.meta_optimizer.zero_grad()
 meta_loss.backward()
 torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
 self.meta_optimizer.step()
 
 return {
 'meta_loss': meta_loss.item(),
 'query_loss': query_loss.item(),
 'support_loss': support_loss.item(),
 'mse_loss': mse_loss.item(),
 'constraint_loss': constraint_loss.item()
 }
 
 def evaluate(self, eval_loader, save_predictions=False):
 """evaluation"""
 self.model.eval()
 
 total_losses = defaultdict(float)
 all_predictions = []
 all_targets = []
 num_batches = 0
 
 with torch.no_grad():
 for batch_idx, batch in enumerate(eval_loader):
 # data device Dong
 batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
 for k, v in batch.items()}
 
 # Forward pass
 outputs = self.model(batch, is_train=False)
 
 # Loss calculation
 targets = {
 'gu_data': batch['gu_data'],
 'dong_data': batch['dong_data']
 }
 
 query_loss, mse_loss, constraint_loss = self.compute_query_loss(outputs, targets)
 support_loss = outputs['support_loss']
 
 # cumulative
 total_losses['query_loss'] += query_loss.item()
 total_losses['support_loss'] += support_loss.item()
 total_losses['mse_loss'] += mse_loss.item()
 total_losses['constraint_loss'] += constraint_loss.item()
 num_batches += 1
 
 # prediction save
 all_predictions.extend(outputs['dong_predictions'].cpu().numpy())
 all_targets.extend(batch['dong_data'].cpu().numpy())
 
 if batch_idx < 3:
 print(f" Batch {batch_idx}: Query Loss={query_loss:.4f}, Support Loss={support_loss:.4f}")
 
 # average calculation
 avg_losses = {k: v / num_batches for k, v in total_losses.items()}
 
 # metrics calculation
 all_predictions = np.array(all_predictions)
 all_targets = np.array(all_targets)
 
 mse = mean_squared_error(all_targets.flatten(), all_predictions.flatten())
 r2 = r2_score(all_targets.flatten(), all_predictions.flatten())
 
 # MAPE
 non_zero_mask = np.abs(all_targets.flatten()) > 1e-8
 if non_zero_mask.sum() > 0:
 mape = mean_absolute_percentage_error(
 all_targets.flatten()[non_zero_mask],
 all_predictions.flatten()[non_zero_mask]
)
 else:
 mape = 0.0
 
 return {
 'losses': avg_losses,
 'mse': mse,
 'r2': r2,
 'mape': mape,
 'predictions': all_predictions if save_predictions else None,
 'targets': all_targets if save_predictions else None
 }

# %%
# ==================== 10. training execution function ====================
def train_ddp_metalearning(rank, world_size, processor, num_epochs, batch_size, fold_data, base_dir, fold_idx):
 """DDP meta-learning training function"""
 try:
 # DDP initialization
 setup_ddp(rank, world_size)
 
 if rank == 0:
 print(f"\n[Fold {fold_idx+1}] Stable MAML training start...")
 print(f" Inner steps: 5, Inner LR: learnable")
 print(f" Support Phase: Seoul→Gu pattern training (Inner Loop)")
 print(f" Query Phase: Gu→Dong distribution (training pattern activefor)")
 
 # visualization foldmore generation
 vis_dir = os.path.join(base_dir, "visualization_stable_maml")
 if rank == 0:
 os.makedirs(vis_dir, exist_ok=True)
 
 # data preparation
 train_indices, val_indices, test_indices = fold_data
 
 train_dataset = MetaLearningDataset(processor, train_indices)
 val_dataset = MetaLearningDataset(processor, val_indices)
 test_dataset = MetaLearningDataset(processor, test_indices)
 
 # DataLoader
 train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
 train_loader = DataLoader(
 train_dataset,
 batch_size=batch_size // world_size,
 sampler=train_sampler,
 num_workers=2,
 pin_memory=True,
 drop_last=False
)
 
 if rank == 0:
 val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
 test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
 else:
 val_loader = None
 test_loader = None
 
 # model and trainingflag initialization
 model = StableMAMLModel(processor, inner_lr=0.01, inner_steps=5)
 learner = DDPMetaLearner(model, rank, world_size, meta_lr=0.001, support_weight=0.3)
 
 if rank == 0:
 print(f" model initialization complete")
 print(f" Train batches per epoch: {len(train_loader)}")
 
 # training history
 train_history = defaultdict(list)
 val_history = defaultdict(list)
 best_val_r2 = -float('inf')
 best_model_state = None
 
 # training
 for epoch in range(num_epochs):
 train_sampler.set_epoch(epoch)
 
 # Training
 epoch_losses = defaultdict(float)
 train_steps = 0
 
 if rank == 0:
 pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
 else:
 pbar = train_loader
 
 for batch in pbar:
 try:
 losses = learner.train_step(batch)
 
 for k, v in losses.items():
 epoch_losses[k] += v
 train_steps += 1
 
 if rank == 0:
 pbar.set_postfix({
 'meta': f"{losses['meta_loss']:.4f}",
 'query': f"{losses['query_loss']:.4f}",
 'support': f"{losses['support_loss']:.4f}"
 })
 except RuntimeError as e:
 if "out of memory" in str(e):
 print(f"[Rank {rank}] OOM in batch, clearing cache...")
 torch.cuda.empty_cache()
 continue
 else:
 raise e
 
 # average calculation
 for k in epoch_losses:
 train_history[k].append(epoch_losses[k] / max(train_steps, 1))
 
 # Validation (rank 0fromonly)
 if rank == 0:
 val_results = learner.evaluate(val_loader, save_predictions=(epoch == num_epochs - 1))
 
 for k, v in val_results['losses'].items():
 val_history[k].append(v)
 val_history['r2'].append(val_results['r2'])
 val_history['mape'].append(val_results['mape'])
 
 # best performance model save
 if val_results['r2'] > best_val_r2:
 best_val_r2 = val_results['r2']
 best_model_state = copy.deepcopy(learner.model.module.state_dict())
 
 print(f"\nEpoch {epoch+1}/{num_epochs}")
 print(f" Train - Meta Loss: {train_history['meta_loss'][-1]:.4f}")
 print(f" Query Loss: {train_history['query_loss'][-1]:.4f}")
 print(f" Support Loss: {train_history['support_loss'][-1]:.4f}")
 print(f" Valid - R²: {val_results['r2']:.4f}, MAPE: {val_results['mape']:.2%}")
 print(f" Best R²: {best_val_r2:.4f}")
 
 # trainingrate scheduler
 learner.scheduler.step(val_results['losses']['query_loss'])
 
 # Test evaluation (rank 0fromonly)
 if rank == 0 and best_model_state is not None:
 learner.model.module.load_state_dict(best_model_state)
 test_results = learner.evaluate(test_loader, save_predictions=True)
 
 print(f"\nTest Results (Best Model)")
 print(f" R²: {test_results['r2']:.4f}")
 print(f" MAPE: {test_results['mape']:.2%}")
 print(f" MSE: {test_results['mse']:.4f}")
 
 # results save
 save_dict = {
 'model_state_dict': best_model_state,
 'train_history': dict(train_history),
 'val_history': dict(val_history),
 'test_results': test_results,
 'fold_idx': fold_idx
 }
 
 save_path = os.path.join(vis_dir, f'stable_maml_fold_{fold_idx+1}.pth')
 torch.save(save_dict, save_path)
 print(f"✅ Model saved to: {save_path}")
 
 return test_results
 else:
 return None
 
 except Exception as e:
 print(f"[Rank {rank}] Error: {e}")
 import traceback
 traceback.print_exc()
 return None
 finally:
 cleanup_ddp()

# %%
# ==================== 11. main execution function ====================
def main():
 # settings
 import argparse
 parser = argparse.ArgumentParser()
 parser.add_argument('--num_gpus', type=int, default=4, help='Number of GPUs')
 parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs')
 parser.add_argument('--batch_size', type=int, default=32, help='Total batch size')
 parser.add_argument('--n_splits', type=int, default=5, help='Number of CV folds')
 parser.add_argument('--meta_lr', type=float, default=0.001, help='Meta learning rate')
 parser.add_argument('--inner_steps', type=int, default=10, help='Inner loop steps')
 args = parser.parse_args()
 
 # path settings
 BASE_DIR = "/mnt/network/eastlab_nas_psg/UUDM_project"
 GU_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/gu_statistics_final_V4.geojson")
 DONG_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/dong_statistics_final_V4.geojson")
 MICROSCOPIC_IMAGE_DIR = os.path.join(BASE_DIR, "land_use_image")
 
 print("🚀 Seoul Stable MAML model start")
 print(f"🧠 Architecture: MAML with Inner Loop (GroupNorm + FOMAML)")
 print(f"⚡ Inner Steps: {args.inner_steps}, Meta LR: {args.meta_lr}")
 print("="*60)
 
 # data preprocessing
 processor = SpatialDataProcessor(
 GU_GEOJSON_PATH,
 DONG_GEOJSON_PATH,
 MICROSCOPIC_IMAGE_DIR,
 rank=0
)
 
 # K-fold Cross Validation
 all_task_indices = list(range(len(processor.dataset_keys)))
 kfold = KFold(n_splits=args.n_splits, shuffle=True, random_state=42)
 
 fold_results = []
 
 for fold, (train_val_idx, test_idx) in enumerate(kfold.split(all_task_indices)):
 print(f"\n{'='*60}")
 print(f"Fold {fold+1}/{args.n_splits}")
 print(f"{'='*60}")
 
 # Train/Val split
 split_point = int(len(train_val_idx) * 0.85)
 train_idx = train_val_idx[:split_point]
 val_idx = train_val_idx[split_point:]
 
 train_indices = [all_task_indices[i] for i in train_idx]
 val_indices = [all_task_indices[i] for i in val_idx]
 test_indices = [all_task_indices[i] for i in test_idx]
 
 print(f"Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")
 
 # DDP training execution
 fold_data = (train_indices, val_indices, test_indices)
 
 mp.spawn(
 train_ddp_metalearning,
 args=(args.num_gpus, processor, args.num_epochs, args.batch_size, fold_data, BASE_DIR, fold),
 nprocs=args.num_gpus,
 join=True
)
 
 # results numberhouse
 vis_dir = os.path.join(BASE_DIR, "visualization_stable_maml")
 checkpoint_path = os.path.join(vis_dir, f'stable_maml_fold_{fold+1}.pth')
 
 if os.path.exists(checkpoint_path):
 checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
 fold_results.append(checkpoint['test_results'])
 
 gc.collect()
 torch.cuda.empty_cache()
 
 # final results
 if len(fold_results) > 0:
 print("\n📊 final performance summary")
 print("="*60)
 
 r2_scores = [r['r2'] for r in fold_results if r is not None]
 mape_scores = [r['mape'] for r in fold_results if r is not None]
 
 if len(r2_scores) > 0:
 print(f"Average R²: {np.mean(r2_scores):.4f} (±{np.std(r2_scores):.4f})")
 print(f"Average MAPE: {np.mean(mape_scores)*100:.2f}% (±{np.std(mape_scores)*100:.2f}%)")
 
 best_fold = np.argmax(r2_scores)
 print(f"\n🏆 Best Fold: {best_fold + 1}")
 print(f" R²: {r2_scores[best_fold]:.4f}")
 print(f" MAPE: {mape_scores[best_fold]*100:.2f}%")
 
 print("\n✅ Stable MAML training complete!")

# %%
# ==================== 12. ensemble and results visualization ====================
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
from scipy.stats import pearsonr

class MAMLEnsembleAnalyzer:
 """MAML model ensemble and results analysis"""
 
 def __init__(self, base_dir, processor, n_folds=5):
 self.base_dir = base_dir
 self.processor = processor
 self.n_folds = n_folds
 self.vis_dir = os.path.join(base_dir, "visualization_stable_maml")
 self.analysis_dir = os.path.join(base_dir, "analysis_results")
 
 # analysis results foldmore generation
 os.makedirs(self.analysis_dir, exist_ok=True)
 
 # Foldstar model load
 self.fold_models = self._load_fold_models()
 
 def _load_fold_models(self):
 """all fold checkincludepersonvector load"""
 models = []
 for fold_idx in range(self.n_folds):
 checkpoint_path = os.path.join(self.vis_dir, f'stable_maml_fold_{fold_idx+1}.pth')
 if os.path.exists(checkpoint_path):
 checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
 models.append(checkpoint)
 print(f"✅ Loaded Fold {fold_idx+1} - Test R²: {checkpoint['test_results']['r2']:.4f}")
 return models
 
 def ensemble_predict(self, test_indices):
 """ensemble prediction numberrow"""
 print("\n🔄 ensemble prediction start...")
 
 # test dataset preparation
 test_dataset = MetaLearningDataset(self.processor, test_indices)
 test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
 
 # each fold model prediction
 all_fold_predictions = []
 all_targets = []
 task_names = []
 
 for fold_idx, checkpoint in enumerate(self.fold_models):
 print(f" Fold {fold_idx+1} prediction Jung...")
 
 # model generation and Jungvalue load
 model = StableMAMLModel(self.processor, inner_lr=0.01, inner_steps=5)
 model.load_state_dict(checkpoint['model_state_dict'])
 model.eval()
 model = model.cuda()
 
 fold_predictions = []
 
 with torch.no_grad():
 for batch in test_loader:
 # GPU Dong
 batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v 
 for k, v in batch.items()}
 
 # prediction
 outputs = model(batch, is_train=False)
 fold_predictions.extend(outputs['dong_predictions'].cpu().numpy())
 
 # first foldfromonly target task people numberhouse
 if fold_idx == 0:
 all_targets.extend(batch['dong_data'].cpu().numpy())
 for i in range(len(batch['task_idx'])):
 task_idx = batch['task_idx'][i].item()
 task_names.append(self.processor.dataset_keys[task_idx])
 
 all_fold_predictions.append(np.array(fold_predictions))
 
 # memory cleanup
 del model
 torch.cuda.empty_cache()
 
 # ensemble (average)
 ensemble_predictions = np.mean(all_fold_predictions, axis=0)
 all_targets = np.array(all_targets)
 
 print("✅ ensemble prediction complete!")
 
 return {
 'ensemble_predictions': ensemble_predictions,
 'fold_predictions': all_fold_predictions,
 'targets': all_targets,
 'task_names': task_names
 }
 
 def analyze_task_difficulty(self, predictions, targets, task_names):
 """taskstar prediction difficulty analysis"""
 print("\n📊 taskstar difficulty analysis...")
 
 task_errors = defaultdict(list)
 task_r2_scores = {}
 
 # taskstar error calculation
 for i, task_name in enumerate(task_names):
 pred = predictions[i]
 true = targets[i]
 
 # MSE MAPE calculation
 mse = np.mean((pred - true) ** 2)
 non_zero_mask = true > 1e-8
 if non_zero_mask.sum() > 0:
 mape = np.mean(np.abs((pred[non_zero_mask] - true[non_zero_mask]) / true[non_zero_mask]))
 else:
 mape = 0
 
 # R² calculation
 if len(pred) > 1:
 r2 = r2_score(true, pred)
 else:
 r2 = 0
 
 task_errors[task_name] = {
 'mse': mse,
 'mape': mape * 100, # percentage
 'r2': r2
 }
 task_r2_scores[task_name] = r2
 
 # difficultystar exactrial (R² standard)
 sorted_tasks = sorted(task_errors.items(), key=lambda x: x[1]['r2'], reverse=True)
 
 # toptop/dotop 5 output
 print("\n🏆 prediction easy task TOP 5:")
 for i, (task, metrics) in enumerate(sorted_tasks[:5]):
 print(f" {i+1}. {task}: R²={metrics['r2']:.3f}, MAPE={metrics['mape']:.1f}%")
 
 print("\n😰 prediction difficult task TOP 5:")
 for i, (task, metrics) in enumerate(sorted_tasks[-5:]):
 print(f" {i+1}. {task}: R²={metrics['r2']:.3f}, MAPE={metrics['mape']:.1f}%")
 
 return task_errors, sorted_tasks
 
 def analyze_dong_difficulty(self, predictions, targets):
 """Dong-level prediction difficulty analysis"""
 print("\n🏘️ Dong-level prediction difficulty analysis...")
 
 dong_errors = {}
 
 # each Dong-level error calculation
 for dong_idx in range(predictions.shape[1]):
 pred_dong = predictions[:, dong_idx]
 true_dong = targets[:, dong_idx]
 
 # value exist caseonly calculation
 non_zero_mask = true_dong > 1e-8
 if non_zero_mask.sum() > 0:
 mse = np.mean((pred_dong[non_zero_mask] - true_dong[non_zero_mask]) ** 2)
 mape = np.mean(np.abs((pred_dong[non_zero_mask] - true_dong[non_zero_mask]) / true_dong[non_zero_mask]))
 
 dong_code = self.processor.index_to_dong[dong_idx]
 dong_errors[dong_code] = {
 'mse': mse,
 'mape': mape * 100,
 'mean_value': np.mean(true_dong[non_zero_mask])
 }
 
 # MAPE standardwith exactrial
 sorted_dongs = sorted(dong_errors.items(), key=lambda x: x[1]['mape'])
 
 print("\n✅ prediction exactsure Dong TOP 10:")
 for i, (dong, metrics) in enumerate(sorted_dongs[:10]):
 print(f" {i+1}. {dong}: MAPE={metrics['mape']:.1f}%, averagevalue={metrics['mean_value']:.1f}")
 
 print("\n❌ prediction inaccurate Dong TOP 10:")
 for i, (dong, metrics) in enumerate(sorted_dongs[-10:]):
 print(f" {i+1}. {dong}: MAPE={metrics['mape']:.1f}%, averagevalue={metrics['mean_value']:.1f}")
 
 return dong_errors, sorted_dongs
 
 def plot_prediction_scatter(self, predictions, targets, save_path=None):
 """actualvalue vs predictionvalue scatter plot"""
 fig, axes = plt.subplots(2, 2, figsize=(15, 15))
 axes = axes.flatten()
 
 # entire data
 all_pred = predictions.flatten()
 all_true = targets.flatten()
 
 # 0 not valueonly filtering
 non_zero_mask = all_true > 1e-8
 all_pred_nz = all_pred[non_zero_mask]
 all_true_nz = all_true[non_zero_mask]
 
 # 1. entire scatter plot
 ax = axes[0]
 ax.scatter(all_true_nz, all_pred_nz, alpha=0.5, s=10)
 
 # perfect predictionline
 max_val = max(all_true_nz.max(), all_pred_nz.max())
 ax.plot([0, max_val], [0, max_val], 'r--', lw=2, label='Perfect Prediction')
 
 # R² calculation and tablecity
 r2 = r2_score(all_true_nz, all_pred_nz)
 ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes, 
 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
 verticalalignment='top')
 
 ax.set_xlabel('Actual Values', fontsize=12)
 ax.set_ylabel('Predicted Values', fontsize=12)
 ax.set_title('Overall Prediction Performance', fontsize=14)
 ax.legend()
 ax.grid(True, alpha=0.3)
 
 # 2. Log scale scatter plot
 ax = axes[1]
 ax.scatter(all_true_nz + 1, all_pred_nz + 1, alpha=0.5, s=10)
 ax.set_xscale('log')
 ax.set_yscale('log')
 ax.plot([1, max_val + 1], [1, max_val + 1], 'r--', lw=2)
 ax.set_xlabel('Actual Values (log scale)', fontsize=12)
 ax.set_ylabel('Predicted Values (log scale)', fontsize=12)
 ax.set_title('Log Scale View', fontsize=14)
 ax.grid(True, alpha=0.3)
 
 # 3. error distribution
 ax = axes[2]
 errors = all_pred_nz - all_true_nz
 relative_errors = errors / all_true_nz * 100
 
 ax.hist(relative_errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
 ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
 ax.set_xlabel('Relative Error (%)', fontsize=12)
 ax.set_ylabel('Frequency', fontsize=12)
 ax.set_title('Distribution of Relative Errors', fontsize=14)
 ax.grid(True, alpha=0.3)
 
 # statistics exactsee add
 mean_error = np.mean(relative_errors)
 std_error = np.std(relative_errors)
 ax.text(0.02, 0.98, f'Mean: {mean_error:.1f}%\nStd: {std_error:.1f}%', 
 transform=ax.transAxes, verticalalignment='top',
 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
 
 # 4. Gustar performance
 ax = axes[3]
 
 # value sizestar Gu division
 percentiles = [0, 25, 50, 75, 90, 95, 99, 100]
 bins = np.percentile(all_true_nz, percentiles)
 bin_labels = [f'{percentiles[i]}-{percentiles[i+1]}%' for i in range(len(percentiles)-1)]
 
 bin_r2s = []
 bin_mapes = []
 
 for i in range(len(bins)-1):
 mask = (all_true_nz >= bins[i]) & (all_true_nz < bins[i+1])
 if mask.sum() > 10: # sufficient sample exist caseonly
 bin_true = all_true_nz[mask]
 bin_pred = all_pred_nz[mask]
 
 bin_r2 = r2_score(bin_true, bin_pred)
 bin_mape = np.mean(np.abs((bin_pred - bin_true) / bin_true)) * 100
 
 bin_r2s.append(bin_r2)
 bin_mapes.append(bin_mape)
 else:
 bin_r2s.append(np.nan)
 bin_mapes.append(np.nan)
 
 x = np.arange(len(bin_labels))
 width = 0.35
 
 ax2 = ax.twinx()
 
 bars1 = ax.bar(x - width/2, bin_r2s, width, label='R²', color='skyblue')
 bars2 = ax2.bar(x + width/2, bin_mapes, width, label='MAPE (%)', color='lightcoral')
 
 ax.set_xlabel('Value Percentile Range', fontsize=12)
 ax.set_ylabel('R²', fontsize=12, color='skyblue')
 ax2.set_ylabel('MAPE (%)', fontsize=12, color='lightcoral')
 ax.set_title('Performance by Value Range', fontsize=14)
 ax.set_xticks(x)
 ax.set_xticklabels(bin_labels, rotation=45, ha='right')
 ax.tick_params(axis='y', labelcolor='skyblue')
 ax2.tick_params(axis='y', labelcolor='lightcoral')
 
 # rangeample
 lines1, labels1 = ax.get_legend_handles_labels()
 lines2, labels2 = ax2.get_legend_handles_labels()
 ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
 
 plt.tight_layout()
 
 if save_path:
 plt.savefig(save_path, dpi=300, bbox_inches='tight')
 print(f"✅ prediction performance graph save: {save_path}")
 
 plt.show()
 
 def plot_spatial_error_map(self, predictions, targets, task_idx=0):
 """spatialappropriate error distribution visualization"""
 fig, axes = plt.subplots(1, 3, figsize=(18, 6))
 
 # specialexact task prediction actualvalue
 pred = predictions[task_idx]
 true = targets[task_idx]
 
 # topfor error calculation
 relative_error = np.zeros_like(pred)
 non_zero_mask = true > 1e-8
 relative_error[non_zero_mask] = (pred[non_zero_mask] - true[non_zero_mask]) / true[non_zero_mask] * 100
 
 # Dong-level error spatial mapwith conversion
 error_map = np.zeros((64, 64))
 true_map = np.zeros((64, 64))
 pred_map = np.zeros((64, 64))
 
 for dong_idx in range(len(pred)):
 dong_code = self.processor.index_to_dong[dong_idx]
 if dong_code in self.processor.mask_generator.dong_masks:
 mask = self.processor.mask_generator.dong_masks[dong_code]
 true_map += mask * true[dong_idx]
 pred_map += mask * pred[dong_idx]
 error_map += mask * relative_error[dong_idx]
 
 # Seoul mask application
 seoul_mask = self.processor.mask_generator.seoul_mask
 true_map = np.ma.masked_where(seoul_mask == 0, true_map)
 pred_map = np.ma.masked_where(seoul_mask == 0, pred_map)
 error_map = np.ma.masked_where(seoul_mask == 0, error_map)
 
 # 1. actualvalue map
 im1 = axes[0].imshow(true_map, cmap='YlOrRd')
 axes[0].set_title(f'Actual Values\n{self.processor.dataset_keys[task_idx]}', fontsize=14)
 axes[0].axis('off')
 plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
 
 # 2. predictionvalue map
 im2 = axes[1].imshow(pred_map, cmap='YlOrRd')
 axes[1].set_title('Predicted Values', fontsize=14)
 axes[1].axis('off')
 plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
 
 # 3. error map
 vmax = max(abs(np.nanmin(error_map)), abs(np.nanmax(error_map)))
 im3 = axes[2].imshow(error_map, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
 axes[2].set_title('Relative Error (%)', fontsize=14)
 axes[2].axis('off')
 plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
 
 plt.tight_layout()
 
 save_path = os.path.join(self.analysis_dir, f'spatial_error_map_task{task_idx}.png')
 plt.savefig(save_path, dpi=300, bbox_inches='tight')
 print(f"✅ spatial error map save: {save_path}")
 
 plt.show()
 
 def plot_fold_performance_comparison(self):
 """Foldstar performance comparison"""
 fig, axes = plt.subplots(2, 2, figsize=(15, 12))
 axes = axes.flatten()
 
 # Foldstar metrics numberhouse
 fold_indices = []
 r2_scores = []
 mape_scores = []
 mse_scores = []
 
 for i, checkpoint in enumerate(self.fold_models):
 fold_indices.append(f'Fold {i+1}')
 r2_scores.append(checkpoint['test_results']['r2'])
 mape_scores.append(checkpoint['test_results']['mape'] * 100)
 mse_scores.append(checkpoint['test_results']['mse'])
 
 # 1. R² comparison
 ax = axes[0]
 bars = ax.bar(fold_indices, r2_scores, color='skyblue', edgecolor='black')
 ax.axhline(y=np.mean(r2_scores), color='red', linestyle='--', label=f'Mean: {np.mean(r2_scores):.3f}')
 ax.set_ylabel('R² Score', fontsize=12)
 ax.set_title('R² Score by Fold', fontsize=14)
 ax.set_ylim(0, 1)
 ax.legend()
 
 # value tablecity
 for bar, score in zip(bars, r2_scores):
 height = bar.get_height()
 ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
 f'{score:.3f}', ha='center', va='bottom')
 
 # 2. MAPE comparison
 ax = axes[1]
 bars = ax.bar(fold_indices, mape_scores, color='lightcoral', edgecolor='black')
 ax.axhline(y=np.mean(mape_scores), color='red', linestyle='--', label=f'Mean: {np.mean(mape_scores):.1f}%')
 ax.set_ylabel('MAPE (%)', fontsize=12)
 ax.set_title('MAPE by Fold', fontsize=14)
 ax.legend()
 
 # 3. training curve comparison
 ax = axes[2]
 for i, checkpoint in enumerate(self.fold_models):
 val_r2 = checkpoint['val_history']['r2']
 ax.plot(val_r2, label=f'Fold {i+1}', linewidth=2)
 
 ax.set_xlabel('Epoch', fontsize=12)
 ax.set_ylabel('Validation R²', fontsize=12)
 ax.set_title('Validation R² During Training', fontsize=14)
 ax.legend()
 ax.grid(True, alpha=0.3)
 
 # 4. boxplot summary
 ax = axes[3]
 metrics_data = [r2_scores, [m/100 for m in mape_scores]] # MAPE 0-1 scalesame
 
 bp = ax.boxplot(metrics_data, labels=['R²', 'MAPE (scaled)'], patch_artist=True)
 colors = ['skyblue', 'lightcoral']
 for patch, color in zip(bp['boxes'], colors):
 patch.set_facecolor(color)
 
 ax.set_ylabel('Score', fontsize=12)
 ax.set_title('Performance Distribution Across Folds', fontsize=14)
 ax.grid(True, alpha=0.3, axis='y')
 
 plt.tight_layout()
 
 save_path = os.path.join(self.analysis_dir, 'fold_performance_comparison.png')
 plt.savefig(save_path, dpi=300, bbox_inches='tight')
 print(f"✅ Fold performance comparison graph save: {save_path}")
 
 plt.show()
 
 def generate_full_report(self, test_indices):
 """entire analysis report generation"""
 print("\n" + "="*60)
 print("📊 MAML ensemble model entire analysis report")
 print("="*60)
 
 # 1. ensemble prediction
 results = self.ensemble_predict(test_indices)
 
 # 2. ensemble performance evaluation
 ensemble_r2 = r2_score(results['targets'].flatten(), results['ensemble_predictions'].flatten())
 print(f"\n🎯 ensemble model performance: R² = {ensemble_r2:.4f}")
 
 # 3. taskstar difficulty analysis
 task_errors, sorted_tasks = self.analyze_task_difficulty(
 results['ensemble_predictions'], 
 results['targets'], 
 results['task_names']
)
 
 # 4. Dong-level difficulty analysis
 dong_errors, sorted_dongs = self.analyze_dong_difficulty(
 results['ensemble_predictions'], 
 results['targets']
)
 
 # 5. visualization
 print("\n📈 visualization generation Jung...")
 
 # prediction performance scatter plot
 scatter_path = os.path.join(self.analysis_dir, 'prediction_scatter.png')
 self.plot_prediction_scatter(
 results['ensemble_predictions'], 
 results['targets'],
 scatter_path
)
 
 # Fold performance comparison
 self.plot_fold_performance_comparison()
 
 # spatial error map (example 3 task)
 for i in range(min(3, len(test_indices))):
 self.plot_spatial_error_map(
 results['ensemble_predictions'], 
 results['targets'],
 task_idx=i
)
 
 # 6. results save
 analysis_results = {
 'ensemble_r2': ensemble_r2,
 'task_errors': dict(task_errors),
 'dong_errors': dict(dong_errors),
 'fold_r2_scores': [c['test_results']['r2'] for c in self.fold_models],
 'predictions': results['ensemble_predictions'],
 'targets': results['targets'],
 'task_names': results['task_names']
 }
 
 save_path = os.path.join(self.analysis_dir, 'analysis_results.pkl')
 with open(save_path, 'wb') as f:
 import pickle
 pickle.dump(analysis_results, f)
 
 print(f"\n✅ analysis results save complete: {save_path}")
 
 return analysis_results

# %%
# ==================== 13. main function analysis add ====================
def analyze_results():
 """training complete after results analysis execution"""
 
 # path settings
 BASE_DIR = "/mnt/network/eastlab_nas_psg/UUDM_project"
 GU_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/district_stat.geojson")
 DONG_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/subdistrict_stat.geojson")
 MICROSCOPIC_IMAGE_DIR = os.path.join(BASE_DIR, "land_use_image")
 
 # data preprocessing
 processor = SpatialDataProcessor(
 GU_GEOJSON_PATH,
 DONG_GEOJSON_PATH,
 MICROSCOPIC_IMAGE_DIR,
 rank=0
)
 
 # analysisflag initialization
 analyzer = MAMLEnsembleAnalyzer(BASE_DIR, processor, n_folds=5)
 
 # test index settings (example: last fold test set usage)
 all_task_indices = list(range(len(processor.dataset_keys)))
 kfold = KFold(n_splits=5, shuffle=True, random_state=42)
 
 for fold, (train_val_idx, test_idx) in enumerate(kfold.split(all_task_indices)):
 if fold == 4: # last fold
 test_indices = [all_task_indices[i] for i in test_idx]
 break
 
 # entire analysis report generation
 analysis_results = analyzer.generate_full_report(test_indices)
 
 print("\n✅ all analysis complete!")
 
 return analyzer, analysis_results

# %%
# main function modify - training after analysis add
if __name__ == "__main__":
 os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'
 mp.set_start_method('spawn', force=True)
 
 # training execution
 main()
 
 # results analysis
 print("\n" + "="*60)
 print("🔍 training complete! results analysis startdo...")
 print("="*60)
 
 analyzer, results = analyze_results()