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

from sklearn.model_selection import KFold, train_test_split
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
# ==================== 3. region exact ====================
SEOUL_REGIONS = {
 'Downtown': ['11110', '11140', '11170'], # typeGu, JungGu, formountainGu
 'DongNorth region': ['11200', '11215', '11230', '11260', '11290', '11305', '11320', '11350'], # SeongDongGu, GwangjinGu, DongforgateGu, JungGu, SeongnorthGu, GangbukGu, DobongGu, NowonGu
 'Northwest': ['11380', '11410', '11440'], # flatGu, fromforgateGu, MapoGu
 'Southwest': ['11470', '11500', '11530', '11545', '11560', '11590', '11620'], # YangcheonGu, GangnamfromGu, GuGu, GeumcheonGu, YeongdeungpoGu, DongsmallGu, GwanakGu
 'DongSouth region': ['11650', '11680', '11710', '11740'] # fromsecondGu, GangnamGu, SongpaGu, GangnamDongGu
}

# %%
# ==================== 4. hierarchical masking generationflag ====================
class HierarchicalMaskGenerator:
 """Seoul, region, Gu, Dong boundary masking generation"""
 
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
 self.region_masks = self._create_region_masks()
 
 print(f"✅ masking complete: Seoul mask, {len(self.region_masks)} region mask, {len(self.gu_masks)} Gu mask, {len(self.dong_masks)} Dong mask")
 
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
 
 def _create_region_masks(self):
 """region-level mask generation"""
 region_masks = {}
 
 for region_name, gu_codes in SEOUL_REGIONS.items():
 region_mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
 
 for gu_code in gu_codes:
 if gu_code in self.gu_masks:
 region_mask = np.maximum(region_mask, self.gu_masks[gu_code])
 
 region_masks[region_name] = region_mask
 
 return region_masks

# %%
# ==================== 5. hierarchical distribution visualizationflag ====================
class HierarchicalDistributionVisualizer:
 """region, Gu, Dong-level distribution heatmap image conversion"""
 
 def __init__(self, mask_generator, img_size=64):
 self.mask_generator = mask_generator
 self.img_size = img_size
 
 def create_region_heatmap(self, region_data):
 """region-level data 64x64 heatmap image conversion"""
 heatmap = np.zeros((self.img_size, self.img_size), dtype=np.float32)
 
 # normalization
 region_values = region_data.numpy() if isinstance(region_data, torch.Tensor) else region_data
 min_val = region_values.min()
 max_val = region_values.max()
 if max_val > min_val:
 normalized_values = (region_values - min_val) / (max_val - min_val)
 else:
 normalized_values = np.zeros_like(region_values)
 
 # each region-level value fill
 for idx, (region_name, _) in enumerate(SEOUL_REGIONS.items()):
 if region_name in self.mask_generator.region_masks:
 mask = self.mask_generator.region_masks[region_name]
 value = normalized_values[idx]
 heatmap += mask * value
 
 # Seoul boundary external 0with
 heatmap = heatmap * self.mask_generator.seoul_mask
 
 return torch.tensor(heatmap).unsqueeze(0) # [1, 64, 64]
 
 def create_gu_heatmap(self, gu_data, gu_to_index):
 """Gu-level data 64x64 heatmap image conversion"""
 heatmap = np.zeros((self.img_size, self.img_size), dtype=np.float32)
 
 # normalization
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
# ==================== 6. hierarchical data preprocessing class ====================
class HierarchicalDataProcessor:
 """hierarchical spatial data preprocessing"""
 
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
 
 # everyping generation
 self.gu_dong_mapping, self.dong_to_index, self.index_to_dong = self._create_gu_dong_mapping()
 self.gu_to_index = {gu: i for i, gu in enumerate(self.gu_dong_mapping.keys())}
 self.index_to_gu = {v: k for k, v in self.gu_to_index.items()}
 
 # region everyping
 self.region_gu_mapping = self._create_region_gu_mapping()
 self.region_to_index = {region: i for i, region in enumerate(SEOUL_REGIONS.keys())}
 self.index_to_region = {v: k for k, v in self.region_to_index.items()}
 
 # masking generation
 self.mask_generator = HierarchicalMaskGenerator(gu_geojson_path, dong_geojson_path)
 
 # visualizationflag
 self.visualizer = HierarchicalDistributionVisualizer(self.mask_generator)
 
 # 91 microscopic image load and masking
 self.microscopic_images = self._load_and_mask_microscopic_images()
 
 # Dong-level microscopic pattern extraction
 self.dong_microscopic_patterns = self._extract_dong_microscopic_patterns()
 
 # region-level microscopic pattern extraction
 self.region_microscopic_patterns = self._extract_region_microscopic_patterns()
 
 if rank == 0:
 print(f"✅ preprocessing complete: {len(self.dataset_keys)} task, {len(self.region_to_index)} region, {len(self.gu_to_index)} Gu, {len(self.dong_to_index)} Dong")
 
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
 
 def _create_region_gu_mapping(self):
 """region-Gu everyping generation"""
 mapping = {}
 for region_name, gu_codes in SEOUL_REGIONS.items():
 valid_gu_codes = [code for code in gu_codes if code in self.gu_to_index]
 mapping[region_name] = valid_gu_codes
 return mapping
 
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
 
 pattern = []
 for micro_img in self.microscopic_images:
 masked_area = micro_img * dong_mask
 avg_value = masked_area.sum() / dong_area
 pattern.append(avg_value)
 
 dong_patterns.append(pattern)
 else:
 dong_patterns.append([0.0] * 91)
 
 return torch.tensor(dong_patterns, dtype=torch.float32) # [num_dong, 91]
 
 def _extract_region_microscopic_patterns(self):
 """each region-level 91 microscopic image pattern extraction"""
 region_patterns = []
 
 for region_idx in range(len(self.region_to_index)):
 region_name = self.index_to_region[region_idx]
 
 if region_name in self.mask_generator.region_masks:
 region_mask = self.mask_generator.region_masks[region_name]
 region_area = region_mask.sum() + 1e-8
 
 pattern = []
 for micro_img in self.microscopic_images:
 masked_area = micro_img * region_mask
 avg_value = masked_area.sum() / region_area
 pattern.append(avg_value)
 
 region_patterns.append(pattern)
 else:
 region_patterns.append([0.0] * 91)
 
 return torch.tensor(region_patterns, dtype=torch.float32) # [5, 91]
 
 def get_task_data(self, task_idx):
 """specialexact task hierarchical data extraction"""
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
 for dong_code in self.dong_to_index.keys():
 value = 0.0
 for feature in self.dong_data["features"]:
 if str(feature["properties"].get("adm_cd2", "")) == dong_code:
 value = float(feature["properties"].get(dataset_key, 0) or 0)
 break
 dong_values.append(value)

 # Gu-level value Dong sum samevaluedoalsohistory adjustment
 adjusted_dong_values = self._adjust_dong_values(gu_values, dong_values)

 # region-level data calculation
 region_values = []
 for region_name in SEOUL_REGIONS.keys():
 region_sum = 0.0
 gu_codes = self.region_gu_mapping[region_name]
 for gu_code in gu_codes:
 if gu_code in self.gu_to_index:
 gu_idx = self.gu_to_index[gu_code]
 region_sum += gu_values[gu_idx]
 region_values.append(region_sum)

 # normalization (ratio conversion)
 seoul_sum = sum(gu_values) + 1e-8
 region_normalized = torch.tensor([(x / seoul_sum) * 100 for x in region_values], dtype=torch.float32)
 gu_normalized = torch.tensor([(x / seoul_sum) * 100 for x in gu_values], dtype=torch.float32)
 dong_normalized = torch.tensor([(x / seoul_sum) * 100 for x in adjusted_dong_values], dtype=torch.float32)

 seoul_total = torch.tensor(100.0, dtype=torch.float32)

 # heatmap generation
 region_heatmap = self.visualizer.create_region_heatmap(region_normalized)
 gu_heatmap = self.visualizer.create_gu_heatmap(gu_normalized, self.gu_to_index)

 return {
 'seoul_total': seoul_total,
 'region_data': region_normalized,
 'gu_data': gu_normalized,
 'dong_data': dong_normalized,
 'region_heatmap': region_heatmap,
 'gu_heatmap': gu_heatmap,
 'dataset_key': dataset_key,
 'original_sum': seoul_sum,
 'dong_microscopic_patterns': self.dong_microscopic_patterns,
 'region_microscopic_patterns': self.region_microscopic_patterns
 }
 
 def _adjust_dong_values(self, gu_values, dong_values):
 """Gu-level value Dong sum samevaluedoalsohistory adjustment"""
 adjusted_dong_values = dong_values.copy()
 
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

 # adjustment
 for gu_idx, gu_code in enumerate(self.gu_dong_mapping.keys()):
 gu_value = gu_values[gu_idx]
 dong_codes = self.gu_dong_mapping[gu_code]

 if dong_codes and gu_dong_sums[gu_code] > 0:
 adjustment_ratio = gu_value / gu_dong_sums[gu_code]

 for dong_code in dong_codes:
 if dong_code in self.dong_to_index:
 dong_idx = self.dong_to_index[dong_code]
 adjusted_dong_values[dong_idx] = dong_values[dong_idx] * adjustment_ratio
 
 return adjusted_dong_values

# %%
# ==================== 7. hierarchical dataset class ====================
class HierarchicalMetaLearningDataset(Dataset):
 """hierarchical meta-learningfor dataset"""
 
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
 'seoul_total': task_data['seoul_total'],
 'region_data': task_data['region_data'],
 'gu_data': task_data['gu_data'],
 'dong_data': task_data['dong_data'],
 'region_heatmap': task_data['region_heatmap'],
 'gu_heatmap': task_data['gu_heatmap'],
 'microscopic_images': self.microscopic_images,
 'dong_microscopic_patterns': task_data['dong_microscopic_patterns'],
 'region_microscopic_patterns': task_data['region_microscopic_patterns'],
 'dataset_key': task_data['dataset_key']
 }

# %%
# ==================== 8. Level 1: Seoul → region Network ====================
class SeoulToRegionNetwork(nn.Module):
 """Level 1: Seoul entirefrom regionwith distributiondo network"""
 
 def __init__(self, hidden_dim=128):
 super().__init__()
 
 # microscopic image personcodemore
 self.encoder = nn.Sequential(
 nn.Conv2d(1, 16, 3, padding=1),
 nn.GroupNorm(4, 16),
 nn.ReLU(),
 nn.MaxPool2d(2),
 nn.Conv2d(16, 32, 3, padding=1),
 nn.GroupNorm(8, 32),
 nn.ReLU(),
 nn.AdaptiveAvgPool2d((8, 8))
)
 self.encoder_fc = nn.Linear(32 * 8 * 8, hidden_dim)
 
 # Jungalso prediction
 self.importance_predictor = nn.Sequential(
 nn.Linear(hidden_dim, 256),
 nn.ReLU(),
 nn.Dropout(0.2),
 nn.Linear(256, 91),
 nn.Softmax(dim=-1)
)
 
 # region distribution prediction
 self.region_predictor = nn.Sequential(
 nn.Linear(hidden_dim * 91, 512),
 nn.ReLU(),
 nn.Dropout(0.2),
 nn.Linear(512, 128),
 nn.ReLU(),
 nn.Linear(128, 5),
 nn.Softmax(dim=-1)
)
 
 def forward(self, microscopic_images, params=None):
 """
 Args:
 microscopic_images: [batch, 91, 64, 64]
 params: OrderedDict of parameters (for inner loop)
 """
 batch_size = microscopic_images.shape[0]
 
 # parameters nowith current parameters usage
 if params is None:
 params = dict(self.named_parameters())
 
 # 1. microscopic image person encoding
 micro_features = []
 for i in range(91):
 img = microscopic_images[:, i:i+1]
 
 # Encoder forward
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
 
 micro_features = torch.stack(micro_features, dim=1) # [batch, 91, hidden_dim]
 
 # 2. Jungalso prediction
 aggregated = micro_features.mean(dim=1) # [batch, hidden_dim]
 
 # Importance predictor
 importance = F.linear(aggregated, params['importance_predictor.0.weight'], 
 params['importance_predictor.0.bias'])
 importance = F.relu(importance)
 importance = F.dropout(importance, 0.2, self.training)
 importance = F.linear(importance, params['importance_predictor.3.weight'], 
 params['importance_predictor.3.bias'])
 importance = F.softmax(importance, dim=-1)
 
 # 3. region distribution prediction
 weighted_features = micro_features * importance.unsqueeze(-1)
 combined = weighted_features.view(batch_size, -1)
 
 # Region predictor
 region_dist = F.linear(combined, params['region_predictor.0.weight'], 
 params['region_predictor.0.bias'])
 region_dist = F.relu(region_dist)
 region_dist = F.dropout(region_dist, 0.2, self.training)
 region_dist = F.linear(region_dist, params['region_predictor.3.weight'], 
 params['region_predictor.3.bias'])
 region_dist = F.relu(region_dist)
 region_dist = F.linear(region_dist, params['region_predictor.5.weight'], 
 params['region_predictor.5.bias'])
 region_dist = F.softmax(region_dist, dim=-1)
 
 return importance, region_dist

# %%
# ==================== 9. Level 2: region → Gu Network ====================
class RegionToGuNetwork(nn.Module):
 """Level 2: regionfrom Gu distributiondo network"""
 
 def __init__(self, processor, hidden_dim=128):
 super().__init__()
 self.processor = processor
 self.num_regions = 5
 self.num_gu = len(processor.gu_to_index)
 
 # region embedding
 self.region_embeddings = nn.Parameter(torch.randn(self.num_regions, hidden_dim) * 0.01)
 
 # Gu embedding
 self.gu_embeddings = nn.Parameter(torch.randn(self.num_gu, hidden_dim) * 0.01)
 
 # region heatmap personcodemore
 self.region_encoder = nn.Sequential(
 nn.Conv2d(1, 16, 3, padding=1),
 nn.GroupNorm(4, 16),
 nn.ReLU(),
 nn.MaxPool2d(2),
 nn.Conv2d(16, 32, 3, padding=1),
 nn.GroupNorm(8, 32),
 nn.ReLU(),
 nn.AdaptiveAvgPool2d((4, 4)),
 nn.Flatten(),
 nn.Linear(32 * 4 * 4, hidden_dim)
)
 
 # region-level Gu distribution network
 self.region_to_gu_networks = nn.ModuleDict({
 region: nn.Sequential(
 nn.Linear(hidden_dim * 2 + 91, 256),
 nn.ReLU(),
 nn.Dropout(0.2),
 nn.Linear(256, len(self.processor.region_gu_mapping[region]))
)
 for region in SEOUL_REGIONS.keys()
 })
 
 def forward(self, region_dist, region_heatmap, learned_importance):
 batch_size = region_dist.shape[0]
 device = region_dist.device
 
 # region heatmap person encoding
 region_features = self.region_encoder(region_heatmap)
 
 # Gu-level predictionvalue initialization
 gu_predictions = torch.zeros(batch_size, self.num_gu).to(device)
 
 # each region-level Gu distribution
 for region_idx, region_name in enumerate(SEOUL_REGIONS.keys()):
 region_value = region_dist[:, region_idx]
 
 # doper region Gus
 gu_codes = self.processor.region_gu_mapping[region_name]
 if not gu_codes:
 continue
 
 gu_indices = [self.processor.gu_to_index[gu_code] for gu_code in gu_codes]
 
 # region features
 region_emb = self.region_embeddings[region_idx]
 combined_features = torch.cat([
 region_features,
 region_emb.unsqueeze(0).expand(batch_size, -1),
 learned_importance
 ], dim=-1)
 
 # Gu distribution ratio prediction
 gu_ratios = self.region_to_gu_networks[region_name](combined_features)
 gu_ratios = F.softmax(gu_ratios, dim=-1)
 
 # region value Gus distribution
 for i, gu_idx in enumerate(gu_indices):
 gu_predictions[:, gu_idx] = region_value * gu_ratios[:, i]
 
 return gu_predictions

# %%
# ==================== 10. Level 3: Gu → Dong Network ====================
class GuToDongNetwork(nn.Module):
 """Level 3: Gufrom Dongwith distributiondo network"""
 
 def __init__(self, processor, hidden_dim=128):
 super().__init__()
 self.processor = processor
 self.num_gu = len(processor.gu_to_index)
 self.num_dong = len(processor.dong_to_index)
 
 # Gu-level image personcodemore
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
 
 # features combination
 self.feature_combiner = nn.Sequential(
 nn.Linear(hidden_dim + 91 + 5, 256), # gu_features + importance + region_dist
 nn.ReLU(),
 nn.Dropout(0.2),
 nn.Linear(256, hidden_dim)
)
 
 # Gu/Dong embedding
 self.gu_embeddings = nn.Parameter(torch.randn(self.num_gu, hidden_dim) * 0.01)
 self.dong_embeddings = nn.Parameter(torch.randn(self.num_dong, hidden_dim) * 0.01)
 
 # pattern matching
 self.pattern_scorer = nn.Sequential(
 nn.Linear(91 * 2, 64),
 nn.ReLU(),
 nn.Linear(64, 1),
 nn.Sigmoid()
)
 
 def forward(self, gu_data, gu_heatmap, learned_importance, region_dist, dong_microscopic_patterns):
 batch_size = gu_heatmap.shape[0]
 device = gu_heatmap.device
 
 # Gu image features
 gu_features = self.gu_encoder(gu_heatmap)
 
 # features combination
 combined_features = torch.cat([gu_features, learned_importance, region_dist], dim=-1)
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
 
 # pattern matching
 pattern_scores = []
 for dong_idx in dong_indices:
 dong_pattern = dong_microscopic_patterns[dong_idx]
 combined_pattern = torch.cat([
 learned_importance,
 dong_pattern.unsqueeze(0).expand(batch_size, -1)
 ], dim=-1)
 
 score = self.pattern_scorer(combined_pattern)
 pattern_scores.append(score)
 
 if pattern_scores:
 pattern_scores = torch.cat(pattern_scores, dim=-1)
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
# ==================== 11. 3stage hierarchical MAML model ====================
class ThreeLevelHierarchicalMAML(nn.Module):
 """3stage hierarchical MAML: Seoul→region→Gu→Dong"""
 
 def __init__(self, processor, inner_lr=0.01, inner_steps_per_level=[3, 3, 3]):
 super().__init__()
 self.processor = processor
 self.inner_lr = inner_lr
 self.inner_steps_per_level = inner_steps_per_level
 
 # Level 1: Seoul → region
 self.level1_network = SeoulToRegionNetwork()
 
 # Level 2: region → Gu
 self.level2_network = RegionToGuNetwork(processor)
 
 # Level 3: Gu → Dong
 self.level3_network = GuToDongNetwork(processor)
 
 # training ability inner learning rates
 self.inner_lr_level1 = nn.Parameter(torch.tensor(inner_lr))
 self.inner_lr_level2 = nn.Parameter(torch.tensor(inner_lr))
 self.inner_lr_level3 = nn.Parameter(torch.tensor(inner_lr))
 
 # Seoul mask
 self.register_buffer('seoul_mask', 
 torch.tensor(processor.mask_generator.seoul_mask))
 
 def level1_inner_loop(self, microscopic_images, target_region_dist, train_mode=True):
 """Level 1 Inner Loop: Seoul → region"""
 # current parameters copy
 fast_weights = OrderedDict(self.level1_network.named_parameters())
 
 # Inner Loop
 for step in range(self.inner_steps_per_level[0]):
 # Forward
 importance, region_pred = self.level1_network(microscopic_images, fast_weights)
 loss = F.mse_loss(region_pred, target_region_dist)
 
 # Backward
 if train_mode:
 grads = torch.autograd.grad(
 loss, 
 fast_weights.values(),
 create_graph=False,
 retain_graph=(step < self.inner_steps_per_level[0] - 1),
 allow_unused=True # usagenot not parameters allowfor
)
 
 # parameters update
 fast_weights = OrderedDict(
 (name, param - self.inner_lr_level1 * grad if grad is not None else param)
 for (name, param), grad in zip(fast_weights.items(), grads)
)
 
 # final prediction
 final_importance, final_region_pred = self.level1_network(microscopic_images, fast_weights)
 final_loss = F.mse_loss(final_region_pred, target_region_dist)
 
 return final_importance, final_region_pred, final_loss
 
 def level2_inner_loop(self, region_dist, region_heatmap, importance, target_gu_dist, train_mode=True):
 """Level 2 Inner Loop: region → Gu"""
 # simple gradient descent (FOMAML style)
 gu_pred = self.level2_network(region_dist, region_heatmap, importance)
 loss = F.mse_loss(gu_pred, target_gu_dist)
 
 if train_mode:
 # Gradient calculation - allow_unused=True add
 grads = torch.autograd.grad(loss, self.level2_network.parameters(), 
 create_graph=True, retain_graph=True,
 allow_unused=True)
 
 # temporarycity parameters update (actual updatedo not lossonly calculation)
 with torch.no_grad():
 for param, grad in zip(self.level2_network.parameters(), grads):
 if grad is not None: # grad None not caseonly update
 param.data = param.data - self.inner_lr_level2 * grad
 
 # update parameters again prediction
 gu_pred = self.level2_network(region_dist, region_heatmap, importance)
 loss = F.mse_loss(gu_pred, target_gu_dist)
 
 # original parameters restore
 with torch.no_grad():
 for param, grad in zip(self.level2_network.parameters(), grads):
 if grad is not None: # grad None not caseonly restore
 param.data = param.data + self.inner_lr_level2 * grad
 
 return gu_pred, loss
 
 def forward(self, batch, is_train=True):
 """entire Forward (3stage hierarchical training)"""
 device = batch['microscopic_images'].device
 
 # Level 1: Seoul → region (Inner Loop)
 learned_importance, region_pred, level1_loss = self.level1_inner_loop(
 batch['microscopic_images'],
 batch['region_data'],
 train_mode=is_train
)
 
 # Level 2: region → Gu (Inner Loop)
 gu_pred, level2_loss = self.level2_inner_loop(
 region_pred if is_train else batch['region_data'], # trainingcity predictionvalue, evaluationcity actualvalue
 batch['region_heatmap'],
 learned_importance.detach() if is_train else learned_importance,
 batch['gu_data'],
 train_mode=is_train
)
 
 # Level 3: Gu → Dong (Query Phase)
 dong_patterns = batch['dong_microscopic_patterns']
 if dong_patterns.dim() == 3:
 dong_patterns = dong_patterns[0]
 
 dong_pred = self.level3_network(
 gu_pred if is_train else batch['gu_data'], # trainingcity predictionvalue, evaluationcity actualvalue
 batch['gu_heatmap'],
 learned_importance.detach() if is_train else learned_importance,
 region_pred.detach() if is_train else batch['region_data'],
 dong_patterns
)
 
 # constraints application
 dong_pred = self.apply_gu_constraints(dong_pred, gu_pred if is_train else batch['gu_data'])
 
 return {
 'region_predictions': region_pred,
 'gu_predictions': gu_pred,
 'dong_predictions': dong_pred,
 'learned_importance': learned_importance,
 'level1_loss': level1_loss,
 'level2_loss': level2_loss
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
# ==================== 12. hierarchical DDP trainingflag ====================
class HierarchicalDDPMetaLearner:
 """hierarchical DDP meta-learning trainingflag"""
 
 def __init__(self, model, rank, world_size, meta_lr=0.001, 
 level_weights=[0.3, 0.3, 0.4]):
 self.rank = rank
 self.world_size = world_size
 self.device = torch.device(f'cuda:{rank}')
 self.level_weights = level_weights # each level loss Jungvalue
 
 # model device Dong after DDP wrapping (more safe settings)
 self.model = model.to(self.device)
 
 # memory optimization
 torch.backends.cudnn.benchmark = True
 torch.backends.cudnn.deterministic = False
 
 self.model = DDP(
 self.model, 
 device_ids=[rank], 
 find_unused_parameters=True, # safe topdo True settings
 broadcast_buffers=False # memory effectrateSeong topdo
)
 
 # Optimizer scheduler
 self.meta_optimizer = torch.optim.Adam(self.model.parameters(), lr=meta_lr, weight_decay=1e-5)
 self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
 self.meta_optimizer, mode='min', factor=0.8, patience=5, verbose=(rank == 0)
)
 
 def compute_hierarchical_loss(self, outputs, targets):
 """hierarchical loss calculation (stabilization version)"""
 # Level 1: region loss
 region_loss = F.mse_loss(outputs['region_predictions'], targets['region_data'])
 
 # Level 2: Gu loss
 gu_loss = F.mse_loss(outputs['gu_predictions'], targets['gu_data'])
 
 # Level 3: Dong loss (stabilization MSE)
 dong_pred = outputs['dong_predictions']
 dong_true = targets['dong_data']
 
 # standard MSE Loss usage (more stable)
 dong_loss = F.mse_loss(dong_pred, dong_true)
 
 # constraints Loss calculation simplification (memory effectrateSeong)
 constraint_loss = torch.tensor(0.0, device=dong_pred.device)
 
 try:
 # DDP modelfrom processor approach
 if hasattr(self.model, 'module'):
 processor = self.model.module.processor
 else:
 processor = self.model.processor
 
 gu_data = outputs['gu_predictions'].detach() # memory effectrateSeong
 
 # simple constraints: Dong-level sum Gu-level sum samevaluedo check
 # entire 25 Gu fordo calculation
 for gu_idx, gu_code in enumerate(list(processor.gu_dong_mapping.keys())[:25]):
 dong_codes = processor.gu_dong_mapping.get(gu_code, [])
 if dong_codes:
 dong_indices = [processor.dong_to_index[dc] for dc in dong_codes 
 if dc in processor.dong_to_index]
 
 if dong_indices and len(dong_indices) > 0:
 pred_sum = dong_pred[:, dong_indices].sum(dim=1)
 true_sum = gu_data[:, gu_idx]
 
 constraint_error = F.mse_loss(pred_sum, true_sum)
 constraint_loss += constraint_error
 
 except Exception as e:
 # constraints calculation failure city quietly skip
 pass
 
 # entire loss (Jung sum) - more conservativeperson Jungvalue
 total_loss = (self.level_weights[0] * region_loss + 
 self.level_weights[1] * gu_loss + 
 self.level_weights[2] * (dong_loss + 0.05 * constraint_loss))
 
 # Inner loop losses add (more small Jungvalue)
 total_loss += 0.005 * outputs['level1_loss'] + 0.005 * outputs['level2_loss']
 
 return {
 'total_loss': total_loss,
 'region_loss': region_loss,
 'gu_loss': gu_loss,
 'dong_loss': dong_loss,
 'constraint_loss': constraint_loss
 }
 
 def train_step(self, batch):
 """ time meta training stage (memory effectrateappropriate)"""
 try:
 self.model.train()
 self.meta_optimizer.zero_grad()
 
 # data device Dong
 batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v 
 for k, v in batch.items()}
 
 # Forward pass
 with torch.cuda.amp.autocast(): # memory effectrateSeong top mixed precision
 outputs = self.model(batch, is_train=True)
 
 # Loss calculation
 targets = {
 'region_data': batch['region_data'],
 'gu_data': batch['gu_data'],
 'dong_data': batch['dong_data']
 }
 
 losses = self.compute_hierarchical_loss(outputs, targets)
 
 # NaN check
 if torch.isnan(losses['total_loss']) or torch.isinf(losses['total_loss']):
 if self.rank == 0:
 print(f"Warning: NaN or Inf detected in loss! Skipping this batch.")
 return {
 'losses': {k: 0.0 for k in losses.keys()},
 'predictions': {
 'region': torch.zeros((1, 5)).cpu().numpy(),
 'gu': torch.zeros((1, 25)).cpu().numpy(),
 'dong': torch.zeros((1, 473)).cpu().numpy()
 },
 'targets': {
 'region': targets['region_data'].detach().cpu().numpy(),
 'gu': targets['gu_data'].detach().cpu().numpy(),
 'dong': targets['dong_data'].detach().cpu().numpy()
 }
 }
 
 # Backward pass
 losses['total_loss'].backward()
 
 # strengthen Gradient clipping
 torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
 
 self.meta_optimizer.step()
 
 # metrics calculation top predictionvalue actualvalue return (memory effectrateappropriate)
 with torch.no_grad():
 return {
 'losses': {k: v.item() for k, v in losses.items()},
 'predictions': {
 'region': outputs['region_predictions'].detach().cpu().numpy(),
 'gu': outputs['gu_predictions'].detach().cpu().numpy(),
 'dong': outputs['dong_predictions'].detach().cpu().numpy()
 },
 'targets': {
 'region': targets['region_data'].detach().cpu().numpy(),
 'gu': targets['gu_data'].detach().cpu().numpy(),
 'dong': targets['dong_data'].detach().cpu().numpy()
 }
 }
 
 except RuntimeError as e:
 if self.rank == 0:
 print(f"RuntimeError in train_step: {e}")
 # er occurs city safe returnvalue
 return {
 'losses': {'total_loss': 0.0, 'region_loss': 0.0, 'gu_loss': 0.0, 
 'dong_loss': 0.0, 'constraint_loss': 0.0},
 'predictions': {
 'region': torch.zeros((1, 5)).cpu().numpy(),
 'gu': torch.zeros((1, 25)).cpu().numpy(),
 'dong': torch.zeros((1, 473)).cpu().numpy()
 },
 'targets': {
 'region': torch.zeros((1, 5)).cpu().numpy(),
 'gu': torch.zeros((1, 25)).cpu().numpy(),
 'dong': torch.zeros((1, 473)).cpu().numpy()
 }
 }
 
 def compute_metrics(self, predictions, targets):
 """metrics calculation function"""
 metrics = {}
 
 for level in ['region', 'gu', 'dong']:
 pred = np.array(predictions[level])
 true = np.array(targets[level])
 
 # flatflatdo create
 pred_flat = pred.flatten()
 true_flat = true.flatten()
 
 # MSE calculation
 mse = mean_squared_error(true_flat, pred_flat)
 
 # R2 calculation
 r2 = r2_score(true_flat, pred_flat)
 
 # MAPE calculation (0 not values fordofromonly)
 non_zero_mask = np.abs(true_flat) > 1e-8
 if non_zero_mask.sum() > 0:
 mape = mean_absolute_percentage_error(
 true_flat[non_zero_mask],
 pred_flat[non_zero_mask]
)
 else:
 mape = 0.0
 
 metrics[f'{level}_mse'] = mse
 metrics[f'{level}_r2'] = r2
 metrics[f'{level}_mape'] = mape
 
 return metrics
 
 def evaluate(self, eval_loader, save_predictions=False):
 """evaluation function"""
 self.model.eval()
 total_losses = defaultdict(float)
 num_batches = 0
 
 # prediction savefor
 all_predictions = {'region': [], 'gu': [], 'dong': []}
 all_targets = {'region': [], 'gu': [], 'dong': []}
 all_task_names = []
 
 with torch.no_grad():
 for batch in eval_loader:
 try:
 # data device Dong
 batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
 for k, v in batch.items()}
 
 # Forward pass
 outputs = self.model(batch, is_train=False)
 
 # Loss calculation
 targets = {
 'region_data': batch['region_data'],
 'gu_data': batch['gu_data'],
 'dong_data': batch['dong_data']
 }
 
 losses = self.compute_hierarchical_loss(outputs, targets)
 
 # loss cumulative
 for k, v in losses.items():
 total_losses[k] += v.item()
 
 num_batches += 1
 
 # prediction save (metrics calculation topdo always numberrow)
 all_predictions['region'].extend(outputs['region_predictions'].cpu().numpy())
 all_predictions['gu'].extend(outputs['gu_predictions'].cpu().numpy())
 all_predictions['dong'].extend(outputs['dong_predictions'].cpu().numpy())
 
 all_targets['region'].extend(targets['region_data'].cpu().numpy())
 all_targets['gu'].extend(targets['gu_data'].cpu().numpy())
 all_targets['dong'].extend(targets['dong_data'].cpu().numpy())
 
 if save_predictions:
 all_task_names.extend(batch['dataset_key'])
 
 except RuntimeError as e:
 print(f"Error in evaluation batch: {e}")
 continue
 
 # average calculation
 avg_losses = {k: v / num_batches for k, v in total_losses.items()}
 
 # metrics calculation (always numberrow)
 metrics = self.compute_metrics(all_predictions, all_targets)
 
 return {
 'losses': avg_losses,
 'metrics': metrics,
 'predictions': all_predictions if save_predictions else None,
 'targets': all_targets if save_predictions else None,
 'task_names': all_task_names if save_predictions else None
 }

# %%
# ==================== 13. training execution function ====================
def train_hierarchical_ddp(rank, world_size, processor, num_epochs, batch_size, 
 train_indices, val_indices, test_indices, base_dir):
 """hierarchical DDP meta-learning training"""
 try:
 # DDP initialization
 setup_ddp(rank, world_size)
 
 if rank == 0:
 print(f"\n🚀 3stage hierarchical MAML training start...")
 print(f" Seoul → region → Gu → Dong")
 print(f" Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")
 
 # visualization foldmore generation
 vis_dir = os.path.join(base_dir, "visualization_hierarchical_maml")
 if rank == 0:
 os.makedirs(vis_dir, exist_ok=True)
 
 # dataset generation
 train_dataset = HierarchicalMetaLearningDataset(processor, train_indices)
 val_dataset = HierarchicalMetaLearningDataset(processor, val_indices) if len(val_indices) > 0 else None
 test_dataset = HierarchicalMetaLearningDataset(processor, test_indices) if len(test_indices) > 0 else None
 
 # DataLoader
 train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
 train_loader = DataLoader(
 train_dataset,
 batch_size=max(1, batch_size // world_size),
 sampler=train_sampler,
 num_workers=2,
 pin_memory=True,
 drop_last=False
)
 
 if rank == 0:
 val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2) if val_dataset else None
 test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2) if test_dataset else None
 else:
 val_loader = None
 test_loader = None
 
 # model and trainingflag initialization
 model = ThreeLevelHierarchicalMAML(processor, inner_lr=0.001, inner_steps_per_level=[2, 2, 2])
 learner = HierarchicalDDPMetaLearner(model, rank, world_size, meta_lr=0.0001, 
 level_weights=[0.3, 0.3, 0.4])
 
 if rank == 0:
 print(f"🚀 stabilization training start!")
 print(f" - Inner LR: 0.001 (decrease)")
 print(f" - Meta LR: 0.0001 (significantly decrease)")
 print(f" - normalization scalesame: 100 (decrease)")
 print(f" - Gradient Clip: 0.5 (strengthen)")
 
 # Training history
 train_history = defaultdict(list)
 val_history = defaultdict(list)
 best_val_r2 = float('-inf')
 best_model_state = None
 patience = 5 # more briefly (10 → 5)
 patience_counter = 0
 
 for epoch in range(num_epochs):
 train_sampler.set_epoch(epoch)
 
 # Training
 epoch_losses = defaultdict(float)
 train_predictions = {'region': [], 'gu': [], 'dong': []}
 train_targets = {'region': [], 'gu': [], 'dong': []}
 train_steps = 0
 
 if rank == 0:
 pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
 else:
 pbar = train_loader
 
 for batch in pbar:
 try:
 step_results = learner.train_step(batch)
 
 # loss cumulative
 for k, v in step_results['losses'].items():
 epoch_losses[k] += v
 
 # predictionvalue actualvalue cumulative (rank 0fromonly)
 if rank == 0:
 for level in ['region', 'gu', 'dong']:
 train_predictions[level].extend(step_results['predictions'][level])
 train_targets[level].extend(step_results['targets'][level])
 
 train_steps += 1
 
 if rank == 0:
 pbar.set_postfix({
 'total': f"{step_results['losses']['total_loss']:.4f}",
 'region': f"{step_results['losses']['region_loss']:.4f}",
 'gu': f"{step_results['losses']['gu_loss']:.4f}",
 'dong': f"{step_results['losses']['dong_loss']:.4f}"
 })
 except RuntimeError as e:
 if rank == 0:
 print(f"Error in training batch: {e}")
 continue
 
 # average loss calculation
 for k in epoch_losses:
 train_history[k].append(epoch_losses[k] / max(train_steps, 1))
 
 # Train metrics calculation (rank 0fromonly)
 if rank == 0:
 train_metrics = learner.compute_metrics(train_predictions, train_targets)
 for k, v in train_metrics.items():
 train_history[k].append(v)
 
 # Validation (rank 0fromonly)
 if rank == 0 and val_loader:
 val_results = learner.evaluate(val_loader, save_predictions=True)
 
 for k, v in val_results['losses'].items():
 val_history[k].append(v)
 
 for k, v in val_results['metrics'].items():
 val_history[k].append(v)
 
 # Dong level R2 standardwith best performance judgment
 if 'dong_r2' in val_results['metrics']:
 dong_r2 = val_results['metrics']['dong_r2']
 
 # Early stopping check
 if dong_r2 > best_val_r2:
 best_val_r2 = dong_r2
 best_model_state = copy.deepcopy(learner.model.module.state_dict())
 patience_counter = 0
 else:
 patience_counter += 1
 
 # every per width topthree metrics output
 print(f"\n{'='*60}")
 print(f"Epoch {epoch+1}/{num_epochs}")
 print(f"{'='*60}")
 print(f"📊 TRAINING METRICS:")
 print(f" Total Loss: {train_history['total_loss'][-1]:.4f}")
 print(f" region - MSE: {train_history['region_mse'][-1]:.2e}, R²: {train_history['region_r2'][-1]:.4f}, MAPE: {train_history['region_mape'][-1]:.2%}")
 print(f" Gu - MSE: {train_history['gu_mse'][-1]:.2e}, R²: {train_history['gu_r2'][-1]:.4f}, MAPE: {train_history['gu_mape'][-1]:.2%}")
 print(f" Dong - MSE: {train_history['dong_mse'][-1]:.2e}, R²: {train_history['dong_r2'][-1]:.4f}, MAPE: {train_history['dong_mape'][-1]:.2%}")
 
 print(f"\n📈 VALIDATION METRICS:")
 print(f" Total Loss: {val_results['losses']['total_loss']:.4f}")
 print(f" region - MSE: {val_results['metrics']['region_mse']:.2e}, R²: {val_results['metrics']['region_r2']:.4f}, MAPE: {val_results['metrics']['region_mape']:.2%}")
 print(f" Gu - MSE: {val_results['metrics']['gu_mse']:.2e}, R²: {val_results['metrics']['gu_r2']:.4f}, MAPE: {val_results['metrics']['gu_mape']:.2%}")
 print(f" Dong - MSE: {val_results['metrics']['dong_mse']:.2e}, R²: {dong_r2:.4f}, MAPE: {val_results['metrics']['dong_mape']:.2%}")
 
 print(f"\n🎯 Best Dong R²: {best_val_r2:.4f}")
 print(f"⏰ Patience: {patience_counter}/{patience}")
 
 # trainingrate scheduler (more conservative)
 learner.scheduler.step(val_results['losses']['total_loss'])
 
 # Early stopping
 if patience_counter >= patience:
 print(f"\n🛑 Early stopping triggered! Best Dong R²: {best_val_r2:.4f}")
 break
 
 # Validation no case (rank 0fromonly)
 elif rank == 0:
 print(f"\n{'='*60}")
 print(f"Epoch {epoch+1}/{num_epochs}")
 print(f"{'='*60}")
 print(f"📊 TRAINING METRICS:")
 print(f" Total Loss: {train_history['total_loss'][-1]:.4f}")
 print(f" region - MSE: {train_history['region_mse'][-1]:.2e}, R²: {train_history['region_r2'][-1]:.4f}, MAPE: {train_history['region_mape'][-1]:.2%}")
 print(f" Gu - MSE: {train_history['gu_mse'][-1]:.2e}, R²: {train_history['gu_r2'][-1]:.4f}, MAPE: {train_history['gu_mape'][-1]:.2%}")
 print(f" Dong - MSE: {train_history['dong_mse'][-1]:.2e}, R²: {train_history['dong_r2'][-1]:.4f}, MAPE: {train_history['dong_mape'][-1]:.2%}")
 
 # best model restore (rank 0fromonly)
 if rank == 0 and best_model_state is not None:
 learner.model.module.load_state_dict(best_model_state)
 print(f"\n✅ best performance model restore complete! (Dong R²: {best_val_r2:.4f})")
 
 # Test evaluation (rank 0fromonly)
 if rank == 0 and test_loader and best_model_state is not None:
 learner.model.module.load_state_dict(best_model_state)
 test_results = learner.evaluate(test_loader, save_predictions=True)
 
 print(f"\n🎯 Test Results (3stage hierarchical MAML)")
 print(f" region R²: {test_results['metrics'].get('region_r2', 0):.4f}, MAPE: {test_results['metrics'].get('region_mape', 0):.2%}")
 print(f" Gu R²: {test_results['metrics'].get('gu_r2', 0):.4f}, MAPE: {test_results['metrics'].get('gu_mape', 0):.2%}")
 print(f" Dong R²: {test_results['metrics'].get('dong_r2', 0):.4f}, MAPE: {test_results['metrics'].get('dong_mape', 0):.2%}")
 
 # results save
 save_dict = {
 'model_state_dict': best_model_state,
 'train_history': dict(train_history),
 'val_history': dict(val_history),
 'test_results': test_results,
 'train_indices': train_indices,
 'val_indices': val_indices,
 'test_indices': test_indices
 }
 
 save_path = os.path.join(vis_dir, 'hierarchical_maml_model.pth')
 torch.save(save_dict, save_path)
 print(f"\n✅ Model saved to: {save_path}")
 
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
# ==================== 14. alsomain based split ====================
def split_by_domain(processor, target_keywords=['residentGunumber', 'residencepersonGunumber','weekend_dawn','weekend_PMbefore','weekend_PMafter','weekend_evening','weekJung_dawn','weekJung_PMbefore','weekJung_PMafter','weekJung_evening']):
 """specialexact keyword includedo task test setwith separation"""
 test_indices = []
 train_val_indices = []
 
 print("\n🔍 alsomain based data split")
 print(f"Target keywords: {target_keywords}")
 
 # taskstar keyword check
 for idx, task_name in enumerate(processor.dataset_keys):
 # keyword includebecome exist sureperson
 is_target = any(keyword in task_name for keyword in target_keywords)
 
 if is_target:
 test_indices.append(idx)
 print(f" ✅ Test set: {task_name}")
 else:
 train_val_indices.append(idx)
 
 # Train/Val split (85:15)
 if len(train_val_indices) > 0:
 train_indices, val_indices = train_test_split(
 train_val_indices, 
 test_size=0.15, 
 random_state=42
)
 else:
 train_indices = []
 val_indices = []
 
 print(f"\n📊 split results:")
 print(f" Train: {len(train_indices)} tasks")
 print(f" Valid: {len(val_indices)} tasks")
 print(f" Test: {len(test_indices)} tasks (alsomain specialized)")
 
 return train_indices, val_indices, test_indices

# %%
# ==================== 15. main execution function ====================
def main():
 # settings
 BASE_DIR = "/mnt/network/eastlab_nas_psg/UUDM_project"
 
 GU_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/gu_statistics_last.geojson")
 DONG_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/dong_statistics_last.geojson")
 MICROSCOPIC_IMAGE_DIR = os.path.join(BASE_DIR, "land_use_image")
 
 # doperparameters (safe settings)
 NUM_EPOCHS = 20 # abbreviation
 BATCH_SIZE = 8 # significantly abbreviation (32 → 8)
 WORLD_SIZE = 2 # GPU number (4 → 2 more abbreviation)
 
 print(f"🔧 safe settingswith start:")
 print(f" - Epoch: {NUM_EPOCHS}")
 print(f" - Batch Size: {BATCH_SIZE}")
 print(f" - World Size: {WORLD_SIZE} (more safe)")
 print(f" - memory optimization: Mixed Precision + Non-blocking Transfer")
 
 # data processor initialization
 processor = HierarchicalDataProcessor(
 GU_GEOJSON_PATH, 
 DONG_GEOJSON_PATH, 
 MICROSCOPIC_IMAGE_DIR
)
 
 # alsomainstar split
 train_indices, val_indices, test_indices = split_by_domain(processor)
 
 print(f"📊 split results:")
 print(f" Train: {len(train_indices)} tasks")
 print(f" Valid: {len(val_indices)} tasks")
 print(f" Test: {len(test_indices)} tasks (alsomain specialized)")
 
 # multiprocessing training start
 print(f"\n🚀 3stage hierarchical MAML training start...")
 print(f" Seoul → region → Gu → Dong")
 print(f" Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")
 
 mp.spawn(
 train_hierarchical_ddp,
 args=(WORLD_SIZE, processor, NUM_EPOCHS, BATCH_SIZE, 
 train_indices, val_indices, test_indices, BASE_DIR),
 nprocs=WORLD_SIZE,
 join=True
)

# %%
# ==================== 16. results analysis and visualization ====================
def analyze_hierarchical_results():
 """hierarchical MAML results analysis and visualization"""
 
 # path settings
 BASE_DIR = "/mnt/network/eastlab_nas_psg/UUDM_project"
 GU_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/district_stat.geojson")
 DONG_GEOJSON_PATH = os.path.join(BASE_DIR, "upload/subdistrict_stat.geojson")
 MICROSCOPIC_IMAGE_DIR = os.path.join(BASE_DIR, "land_use_image")
 
 # data preprocessing
 processor = HierarchicalDataProcessor(
 GU_GEOJSON_PATH,
 DONG_GEOJSON_PATH,
 MICROSCOPIC_IMAGE_DIR,
 rank=0
)
 
 # model load
 vis_dir = os.path.join(BASE_DIR, "visualization_hierarchical_maml")
 checkpoint_path = os.path.join(vis_dir, 'hierarchical_maml_model.pth')
 
 if not os.path.exists(checkpoint_path):
 print("❌ model file find number not exist!")
 return
 
 checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
 
 print("\n" + "="*60)
 print("📊 3stage hierarchical MAML analysis report")
 print("="*60)
 
 # test results output
 test_results = checkpoint['test_results']
 print(f"\n🎯 by level performance:")
 print(f" Level 1 (Seoul→region) - R²: {test_results['metrics']['region_r2']:.4f}, MAPE: {test_results['metrics']['region_mape']:.2%}")
 print(f" Level 2 (region→Gu) - R²: {test_results['metrics']['gu_r2']:.4f}, MAPE: {test_results['metrics']['gu_mape']:.2%}")
 print(f" Level 3 (Gu→Dong) - R²: {test_results['metrics']['dong_r2']:.4f}, MAPE: {test_results['metrics']['dong_mape']:.2%}")
 
 # visualization
 if 'val_history' in checkpoint and checkpoint['val_history']:
 fig, axes = plt.subplots(2, 3, figsize=(18, 10))
 
 # Loss curve
 axes[0, 0].plot(checkpoint['train_history']['total_loss'], label='Train Total Loss', linewidth=2)
 axes[0, 0].plot(checkpoint['val_history']['total_loss'], label='Val Total Loss', linewidth=2)
 axes[0, 0].set_xlabel('Epoch')
 axes[0, 0].set_ylabel('Loss')
 axes[0, 0].set_title('Total Loss During Training')
 axes[0, 0].legend()
 axes[0, 0].grid(True, alpha=0.3)
 
 # each levelstar Loss
 axes[0, 1].plot(checkpoint['train_history']['region_loss'], label='Region Loss', linewidth=2)
 axes[0, 1].plot(checkpoint['train_history']['gu_loss'], label='Gu Loss', linewidth=2)
 axes[0, 1].plot(checkpoint['train_history']['dong_loss'], label='Dong Loss', linewidth=2)
 axes[0, 1].set_xlabel('Epoch')
 axes[0, 1].set_ylabel('Loss')
 axes[0, 1].set_title('Level-wise Training Loss')
 axes[0, 1].legend()
 axes[0, 1].grid(True, alpha=0.3)
 
 # constraints Loss
 axes[0, 2].plot(checkpoint['train_history']['constraint_loss'], label='Constraint Loss', linewidth=2, color='red')
 axes[0, 2].set_xlabel('Epoch')
 axes[0, 2].set_ylabel('Loss')
 axes[0, 2].set_title('Constraint Loss During Training')
 axes[0, 2].legend()
 axes[0, 2].grid(True, alpha=0.3)
 
 # prediction vs actual (region)
 if test_results['predictions'] and test_results['targets']:
 region_pred = np.array(test_results['predictions']['region']).flatten()
 region_true = np.array(test_results['targets']['region']).flatten()
 
 axes[1, 0].scatter(region_true, region_pred, alpha=0.5, s=10)
 axes[1, 0].plot([region_true.min(), region_true.max()], 
 [region_true.min(), region_true.max()], 'r--', lw=2)
 axes[1, 0].set_xlabel('True Values')
 axes[1, 0].set_ylabel('Predicted Values')
 axes[1, 0].set_title(f'region prediction (R²={test_results["metrics"]["region_r2"]:.3f})')
 axes[1, 0].grid(True, alpha=0.3)
 
 # prediction vs actual (Gu)
 gu_pred = np.array(test_results['predictions']['gu']).flatten()
 gu_true = np.array(test_results['targets']['gu']).flatten()
 
 axes[1, 1].scatter(gu_true, gu_pred, alpha=0.5, s=10)
 axes[1, 1].plot([gu_true.min(), gu_true.max()], 
 [gu_true.min(), gu_true.max()], 'r--', lw=2)
 axes[1, 1].set_xlabel('True Values')
 axes[1, 1].set_ylabel('Predicted Values')
 axes[1, 1].set_title(f'Gu prediction (R²={test_results["metrics"]["gu_r2"]:.3f})')
 axes[1, 1].grid(True, alpha=0.3)
 
 # prediction vs actual (Dong)
 dong_pred = np.array(test_results['predictions']['dong']).flatten()
 dong_true = np.array(test_results['targets']['dong']).flatten()
 
 axes[1, 2].scatter(dong_true, dong_pred, alpha=0.5, s=10)
 axes[1, 2].plot([dong_true.min(), dong_true.max()], 
 [dong_true.min(), dong_true.max()], 'r--', lw=2)
 axes[1, 2].set_xlabel('True Values')
 axes[1, 2].set_ylabel('Predicted Values')
 axes[1, 2].set_title(f'Dong prediction (R²={test_results["metrics"]["dong_r2"]:.3f})')
 axes[1, 2].grid(True, alpha=0.3)
 
 plt.tight_layout()
 save_path = os.path.join(vis_dir, 'hierarchical_analysis.png')
 plt.savefig(save_path, dpi=300, bbox_inches='tight')
 print(f"\n✅ analysis results save: {save_path}")
 plt.show()
 
 # region-level performance analysis
 if test_results['predictions'] and test_results['targets']:
 print("\n📋 region-level topthree performance:")
 region_names = list(SEOUL_REGIONS.keys())
 
 for idx, region_name in enumerate(region_names):
 region_pred = np.array(test_results['predictions']['region'])[:, idx]
 region_true = np.array(test_results['targets']['region'])[:, idx]
 
 if region_true.sum() > 0:
 r2 = r2_score(region_true, region_pred)
 mape = mean_absolute_percentage_error(region_true[region_true > 1e-8], 
 region_pred[region_true > 1e-8])
 print(f" {region_name}: R²={r2:.4f}, MAPE={mape:.2%}")
 
 print("\n✅ hierarchical analysis complete!")
 
 return checkpoint

# %%
# main function execution
if __name__ == "__main__":
 os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'
 mp.set_start_method('spawn', force=True)
 
 # training execution
 main()
 
 # results analysis
 print("\n" + "="*60)
 print("🔍 training complete! results analysis startdo...")
 print("="*60)
 
 checkpoint = analyze_hierarchical_results()