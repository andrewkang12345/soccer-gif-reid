"""Rank roster identities using clean reference centroids and genuine crop/tracklet observations."""
import argparse,json,re,hashlib,math
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader
from soccer_gif_reid.common import (
 image_paths,digest_file,atomic_json,atomic_write,default_device,
)
from experiments.ap3d_no_quality_v2.evaluate import load_model
from .metadata import ROOT
from .train import Images
from .views import UPPER_BODY_FRACTION, UpperBodyImages, fuse_global_local

CROP_MARGIN=.10
MIN_CONFIDENCE=.30
MIN_SUBJECT_PIXELS=56
DEFAULT_ROSTER_WEIGHTS=ROOT/'yolo11m-seg.pt'


def aggregate_tracklet(features, number_anchors=None, areas=None,
                       number_margin_beta=0., crop_area_beta=0.):
 """Aggregate complete tracklets with validation-selected confidence signals."""
 if features.ndim!=2 or not len(features):raise ValueError('Tracklet features must be a nonempty matrix')
 if number_margin_beta<0 or crop_area_beta<0:raise ValueError('Aggregation betas must be nonnegative')
 logits=torch.zeros(len(features),dtype=features.dtype,device=features.device)
 if number_margin_beta:
  if number_anchors is None or not len(number_anchors):
   raise ValueError('Number-margin weighting requires roster-number anchors')
  scores=features@number_anchors.T
  top=torch.topk(scores,min(2,scores.shape[1]),dim=1).values
  margins=top[:,0]-top[:,1] if top.shape[1]>1 else torch.zeros(len(features),dtype=features.dtype,device=features.device)
  logits+=number_margin_beta*margins
 if crop_area_beta:
  if areas is None or len(areas)!=len(features) or any(float(area)<=0 for area in areas):
   raise ValueError('Crop-area weighting requires one positive area per feature')
  log_area=torch.as_tensor(areas,dtype=features.dtype,device=features.device).log()
  spread=float(log_area.std(unbiased=False))
  if spread>1e-6:logits+=crop_area_beta*(log_area-log_area.mean())/spread
 weights=torch.softmax(logits,dim=0)
 return F.normalize((weights[:,None]*features).sum(0),dim=0),weights


def pool_identity_scores(frame_scores, temperature, quality_logits=None, quality_scale=1.):
 """Pool each identity over its most compatible tracklet frames."""
 if frame_scores.ndim!=2 or not frame_scores.shape[0] or not frame_scores.shape[1]:
  raise ValueError('Frame scores must be a nonempty frame-by-identity matrix')
 if temperature<=0:raise ValueError('Score-pool temperature must be positive')
 if quality_logits is not None:
  if quality_logits.ndim!=1 or len(quality_logits)!=len(frame_scores):
   raise ValueError('Quality logits must contain one value per frame')
  if quality_scale<0:raise ValueError('Quality scale must be nonnegative')
 logits=temperature*frame_scores
 if quality_logits is not None:logits=logits+quality_scale*quality_logits[:,None]
 weights=torch.softmax(logits,dim=0)
 return (weights*frame_scores).sum(0),weights


def adaptive_local_decision(frame_scores,temperature,margin_threshold):
 """Gate the second view using the global tracklet's pooled top-1 margin."""
 if margin_threshold<0:raise ValueError('Adaptive-local margin must be nonnegative')
 pooled,_=pool_identity_scores(frame_scores,temperature)
 top=torch.topk(pooled,min(2,len(pooled))).values
 margin=float(top[0]-top[1]) if len(top)>1 else float('inf')
 return margin,margin<margin_threshold


def adaptive_reference_mask(features,identities,similarity_threshold):
 """Select globally inconsistent reference photos for an upper-body second view."""
 if features.ndim!=2 or not len(features):raise ValueError('Reference features must be a nonempty matrix')
 if len(identities)!=len(features):raise ValueError('Reference identities must align with features')
 if not -1<=similarity_threshold<=1:raise ValueError('Adaptive-reference similarity must be in [-1, 1]')
 features=F.normalize(features,dim=-1);selected=torch.zeros(len(features),dtype=torch.bool)
 similarities=torch.ones(len(features),dtype=features.dtype)
 groups={identity:[i for i,value in enumerate(identities) if value==identity]
         for identity in set(identities)}
 for indices in groups.values():
  for index in indices:
   others=[other for other in indices if other!=index]
   if others:
    centroid=F.normalize(features[others].mean(0),dim=0)
    similarities[index]=features[index]@centroid
    selected[index]=similarities[index]<similarity_threshold
 return selected,similarities


def stable_score_pool_prefix(frame_scores, temperature, batch_size=4,
                             stable_checks=2, min_margin=0.):
 """Return the first prefix whose pooled top-1 repeats across enough checks."""
 if frame_scores.ndim!=2 or not frame_scores.shape[0] or not frame_scores.shape[1]:
  raise ValueError('Frame scores must be a nonempty frame-by-identity matrix')
 if temperature<=0:raise ValueError('Score-pool temperature must be positive')
 if batch_size<1 or stable_checks<2:raise ValueError('Batch size must be positive and stable checks at least two')
 if min_margin<0:raise ValueError('Early-stop margin must be nonnegative')
 previous=None;repeats=0
 for end in range(min(batch_size,len(frame_scores)),len(frame_scores)+batch_size,batch_size):
  end=min(end,len(frame_scores))
  pooled,_=pool_identity_scores(frame_scores[:end],temperature)
  top=torch.topk(pooled,min(2,len(pooled))).values
  identity=int(torch.argmax(pooled))
  repeats=repeats+1 if identity==previous else 1;previous=identity
  margin=float(top[0]-top[1]) if len(top)>1 else float('inf')
  if repeats>=stable_checks and margin>=min_margin:return end,True
  if end==len(frame_scores):break
 return len(frame_scores),False


def filter_tracklet_outliers(features, similarity_threshold=.35, keep_fraction=.7):
 """Keep the medoid-centred majority when a tracklet has a strong appearance outlier."""
 if features.ndim!=2 or not len(features):raise ValueError('Tracklet features must be a nonempty matrix')
 if not -1<=similarity_threshold<=1:raise ValueError('Similarity threshold must be in [-1, 1]')
 if not 0<keep_fraction<=1:raise ValueError('Keep fraction must be in (0, 1]')
 indices=torch.arange(len(features),device=features.device)
 if len(features)<3 or keep_fraction==1:
  return indices,{'triggered':False,'minimum_medoid_similarity':None,'input_frames':len(features),'kept_frames':len(features)}
 normalized=F.normalize(features,dim=-1)
 similarities=normalized@normalized.T
 medoid=int(similarities.mean(1).argmax())
 minimum=float(similarities[medoid].min())
 if minimum>=similarity_threshold:
  return indices,{'triggered':False,'minimum_medoid_similarity':minimum,'input_frames':len(features),'kept_frames':len(features)}
 count=max(2,math.ceil(keep_fraction*len(features)))
 kept=torch.topk(similarities[medoid],count).indices.sort().values
 return kept,{'triggered':True,'minimum_medoid_similarity':minimum,'input_frames':len(features),'kept_frames':len(kept)}


def crop_box(box,width,height):
 x0,y0,x1,y1=[float(v) for v in box];mx=CROP_MARGIN*(x1-x0);my=CROP_MARGIN*(y1-y0)
 return [max(0.,x0-mx),max(0.,y0-my),min(float(width),x1+mx),min(float(height),y1+my)]


def roster_crops(paths,cache_dir,device=None,weights=DEFAULT_ROSTER_WEIGHTS):
 """Crop each roster photograph to its dominant person, as the training gallery was built.

 The gallery stores detector crops, so a full-frame roster photograph must be reduced the
 same way or the reference and the broadcast crop no longer describe the same region. A photo
 with no single dominant person is used whole and reported, rather than silently dropped.
 """
 device=device or default_device()
 from ultralytics import YOLO
 from soccer_gif_reid.common import read_rgb
 model=YOLO(weights);out=[];skipped=[]
 cache_dir=Path(cache_dir);cache_dir.mkdir(parents=True,exist_ok=True)
 for path in paths:
  image=read_rgb(path)
  pred=model.predict(image,imgsz=640,conf=.25,classes=[0],device=device,verbose=False)[0]
  boxes=pred.boxes.xyxy.cpu().numpy();scores=pred.boxes.conf.cpu().numpy()
  order=sorted(range(len(boxes)),key=lambda j:float(np.prod(boxes[j,2:]-boxes[j,:2])),reverse=True)
  keep=None
  if order:
   areas=[float(np.prod(boxes[j,2:]-boxes[j,:2])) for j in order]
   box=boxes[order[0]];short=float(min(box[2]-box[0],box[3]-box[1]))
   if (areas[1]/areas[0] if len(areas)>1 else 0.)<.35 and short>=MIN_SUBJECT_PIXELS and float(scores[order[0]])>=MIN_CONFIDENCE:
    keep=crop_box(box,image.width,image.height)
  if keep is None:skipped.append(str(path))
  target=cache_dir/(hashlib.sha256(str(path).encode()).hexdigest()[:20]+'.png')
  (image if keep is None else image.crop(tuple(int(round(v)) for v in keep))).save(target,'PNG')
  out.append(target)
 return out,skipped


def tracklet_paths(query,max_frames):
 query=Path(query);paths=image_paths(query) if query.is_dir() else [query]
 paths=sorted(paths,key=lambda p:[(0,int(s)) if s.isdigit() else (1,s.lower())
                                  for s in re.split(r'(\d+)',p.name)])
 return [paths[i] for i in np.linspace(
     0,len(paths)-1,min(len(paths),max_frames),dtype=int)]


@torch.inference_mode()
def encode_paths(model,paths,device,local_feature_weight=0.):
 out=[]
 for x in DataLoader(Images([{'path':str(p)} for p in paths]),batch_size=16,num_workers=0):
  with torch.autocast(torch.device(device).type,dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):out.append(model(x.to(device)).float().cpu())
 global_features=F.normalize(torch.cat(out),dim=-1)
 if not local_feature_weight:return global_features
 out=[]
 for x in DataLoader(UpperBodyImages(paths),batch_size=16,num_workers=0):
  with torch.autocast(torch.device(device).type,dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):out.append(model(x.to(device)).float().cpu())
 return fuse_global_local(global_features,F.normalize(torch.cat(out),dim=-1),local_feature_weight)


@torch.inference_mode()
def encode_local_paths(model,paths,device):
 """Encode only the upper-body view for an adaptive second pass."""
 out=[]
 for x in DataLoader(UpperBodyImages(paths),batch_size=16,num_workers=0):
  with torch.autocast(torch.device(device).type,dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):out.append(model(x.to(device)).float().cpu())
 return F.normalize(torch.cat(out),dim=-1)


def cached_jnr_tracklet(reader,paths,cache,stop_votes,check_every):
 """Replay cached JNR blocks and the same per-tracklet vote stopping rule."""
 from .jersey_model import confirm_predictions
 predictions=[];view_evaluations=0
 for start in range(0,len(paths),check_every):
  block=paths[start:start+check_every]
  if not all(str(path) in cache for path in block):return None
  for path in block:
   prediction,cost=cache[str(path)]
   predictions.append(prediction);view_evaluations+=cost
  evidence=confirm_predictions(
      predictions,reader.allowed,reader.min_score,reader.max_uncertainty,
      min_votes=stop_votes)
  if evidence['confirmed_number'] is not None:break
 reader.last_view_evaluations=view_evaluations
 reader.last_crops_processed=len(predictions)
 return predictions

@torch.inference_mode()
def rank(checkpoint,roster,query,device=None,top_k=10,max_frames=64,cache=None,
         roster_crop=True,crop_dir=None,roster_numbers=None,photo_weight=1.,roster_weights=None,
         roster_teams=None,
         local_feature_weight=0.,adaptive_local_margin=None,
         adaptive_reference_similarity=None,reference_local_feature_weight=.5,
         number_margin_weight_beta=0.,crop_area_weight_beta=0.,score_pool_temperature=0.,
         factorized_assignment_photo_weight=None,
         score_quality_head=None,
         robust_tracklet_filter=False,
         reid_early_stop_checks=None,reid_early_stop_batch_size=2,
         reid_early_stop_min_margin=0.,
         jnr_tracklet_numbers=False,jnr_checkpoint=None,jnr_source=None,
         jnr_multiview=False,jnr_adaptive_multiview=False,
         jnr_early_stop_votes=None,jnr_early_stop_batch_size=4,
         jnr_min_score=.5,jnr_max_uncertainty=.5,jnr_min_votes=2,
         jnr_single_vote_min_score=None,jnr_single_vote_max_uncertainty=None,_shared=None):
 device=device or default_device()
 if top_k<1 or max_frames<1:raise ValueError('top-k and max-frames must be positive')
 if not 0<=photo_weight<=1:raise ValueError('photo-weight must be between 0 and 1')
 if not 0<=local_feature_weight<=1:raise ValueError('local-feature-weight must be between 0 and 1')
 if adaptive_local_margin is not None:
  if adaptive_local_margin<0:raise ValueError('adaptive-local-margin must be nonnegative')
  if not local_feature_weight:raise ValueError('Adaptive local features require a positive local-feature-weight')
  if not score_pool_temperature:raise ValueError('Adaptive local features require identity score pooling')
 if not 0<=reference_local_feature_weight<=1:raise ValueError('reference-local-feature-weight must be between 0 and 1')
 if adaptive_reference_similarity is not None:
  if not -1<=adaptive_reference_similarity<=1:raise ValueError('adaptive-reference-similarity must be in [-1, 1]')
  if adaptive_local_margin is None:raise ValueError('Adaptive reference views require adaptive local features')
 if photo_weight<1 and roster_numbers is None:raise ValueError('Number fusion requires --roster-numbers')
 if number_margin_weight_beta<0 or crop_area_weight_beta<0 or score_pool_temperature<0:raise ValueError('Aggregation parameters must be nonnegative')
 if number_margin_weight_beta and photo_weight>=1:raise ValueError('Number-margin weighting requires number fusion')
 if score_pool_temperature and (number_margin_weight_beta or crop_area_weight_beta):raise ValueError('Identity score pooling cannot be combined with frame-weight betas')
 if score_quality_head is not None and not score_pool_temperature:raise ValueError('A score quality head requires identity score pooling')
 if score_quality_head is not None and adaptive_local_margin is not None:raise ValueError('A score quality head cannot be combined with adaptive local features')
 if reid_early_stop_checks is not None and not score_pool_temperature:raise ValueError('ReID early stopping requires identity score pooling')
 if reid_early_stop_checks is not None and reid_early_stop_checks<2:raise ValueError('ReID early-stop checks must be at least two')
 if reid_early_stop_batch_size<1 or reid_early_stop_min_margin<0:raise ValueError('ReID early-stop batch size must be positive and margin nonnegative')
 if reid_early_stop_checks is not None and robust_tracklet_filter:raise ValueError('ReID early stopping cannot be combined with robust tracklet filtering')
 if reid_early_stop_checks is not None and adaptive_local_margin is not None:raise ValueError('ReID early stopping cannot be combined with adaptive local features before joint calibration')
 if factorized_assignment_photo_weight is not None:
  if not 0<=factorized_assignment_photo_weight<=1:raise ValueError('Factorized assignment photo weight must be between 0 and 1')
  if roster_numbers is None:raise ValueError('Factorized assignment scores require --roster-numbers')
  if not score_pool_temperature:raise ValueError('Factorized assignment scores require identity score pooling')
 if jnr_tracklet_numbers and roster_numbers is None:raise ValueError('JNR tracklet numbers require --roster-numbers')
 if jnr_multiview and not jnr_tracklet_numbers:raise ValueError('JNR multiview requires --jnr-tracklet-numbers')
 if jnr_adaptive_multiview and not jnr_tracklet_numbers:raise ValueError('Adaptive JNR multiview requires --jnr-tracklet-numbers')
 if jnr_multiview and jnr_adaptive_multiview:raise ValueError('Choose full or adaptive JNR multiview, not both')
 if jnr_early_stop_votes is not None and not jnr_adaptive_multiview:raise ValueError('JNR early stopping requires adaptive multiview')
 if (jnr_early_stop_votes is not None and jnr_early_stop_votes<1) or jnr_early_stop_batch_size<1:raise ValueError('JNR early-stop votes and batch size must be positive')
 if not 0<=jnr_min_score<=1 or not 0<=jnr_max_uncertainty<=1 or jnr_min_votes<1:raise ValueError('JNR gates must be in [0, 1] and minimum votes must be positive')
 if jnr_early_stop_votes is not None and jnr_early_stop_votes<jnr_min_votes:raise ValueError('JNR early-stop votes cannot be below final minimum votes')
 if (jnr_single_vote_min_score is None)!=(jnr_single_vote_max_uncertainty is None):raise ValueError('Set both JNR single-vote gates or neither')
 if jnr_single_vote_min_score is not None and not 0<=jnr_single_vote_min_score<=1:raise ValueError('JNR single-vote score must be in [0, 1]')
 if jnr_single_vote_max_uncertainty is not None and not 0<=jnr_single_vote_max_uncertainty<=1:raise ValueError('JNR single-vote uncertainty must be in [0, 1]')
 shared={} if _shared is None else _shared
 torch.set_num_threads(4);roster=Path(roster).resolve();refs=image_paths(roster)
 ids=[]
 for path in refs:
  rel=path.relative_to(roster)
  if len(rel.parts)<2:raise ValueError('Put reference photos under roster/<player_name>/')
  ids.append(rel.parts[0])
 crop_weights=Path(roster_weights or DEFAULT_ROSTER_WEIGHTS)
 fingerprint_recipe={'checkpoint':digest_file(checkpoint),'files':[(str(p.relative_to(roster)),digest_file(p)) for p in refs],'preprocess':'letterbox_clip_224_v1','roster_crop':roster_crop,'roster_crop_weights':digest_file(crop_weights) if roster_crop else None,'aggregation':'normalized mean of individually normalized embeddings'}
 if local_feature_weight:
  fingerprint_recipe.update({'local_feature_weight':local_feature_weight,
                             'local_view':f'upper_{UPPER_BODY_FRACTION:g}_letterbox_clip_224_v1'})
 if adaptive_reference_similarity is not None:
  fingerprint_recipe.update({
      'adaptive_reference_similarity':adaptive_reference_similarity,
      'reference_local_feature_weight':reference_local_feature_weight})
 fingerprint=hashlib.sha256(json.dumps(fingerprint_recipe,sort_keys=True).encode()).hexdigest()
 undetected=[]
 if roster_crop:
  crop_target=Path(crop_dir or (Path(cache).parent if cache else roster.parent)/'roster_person_crops').resolve()
  crop_key=('roster_crops',fingerprint,str(crop_target),str(device))
  if crop_key not in shared:shared[crop_key]=roster_crops(refs,crop_target,device,crop_weights)
  refs,undetected=shared[crop_key]
 model_key=('reid_model',str(Path(checkpoint).resolve()),str(device))
 if model_key not in shared:shared[model_key]=load_model(checkpoint,device)
 model,payload=shared[model_key]
 if payload['kind']!='clip':raise ValueError('This experiment expects a GIF CLIP projection checkpoint')
 numbers=None;adapted=None
 teams=None
 if roster_teams is not None:
  raw_teams=json.loads(Path(roster_teams).read_text())
  if not isinstance(raw_teams,dict):raise ValueError('roster-teams must map exact roster folder names to teams')
  missing=sorted(set(ids)-set(raw_teams))
  if missing:raise ValueError(f'Missing roster teams for: {missing}')
  teams={identity:str(raw_teams[identity]) for identity in set(ids)}
 if roster_numbers is not None:
  from .numbers import label,load as load_anchors,CACHE as ANCHOR_CACHE
  raw=json.loads(Path(roster_numbers).read_text())
  if not isinstance(raw,dict):raise ValueError('roster-numbers must map exact roster folder names to numbers')
  missing=sorted(set(ids)-set(raw))
  if missing:raise ValueError(f'Missing roster numbers for: {missing}')
  numbers={identity:label(raw[identity]) for identity in set(ids)}
  if any(n<0 for n in numbers.values()):raise ValueError('Roster numbers must be integers from 0 through 99')
  if photo_weight<1 or factorized_assignment_photo_weight is not None:
   if model.number_adapter is None:raise ValueError('Checkpoint has no trained number adapter')
   if not ANCHOR_CACHE.exists():raise FileNotFoundError('Missing trained number anchors: '+str(ANCHOR_CACHE))
   expected=payload.get('config',{}).get('number_anchors_sha256')
   if expected and expected!=digest_file(ANCHOR_CACHE):raise ValueError('Number anchors differ from training')
   adapted=model.number_adapter(load_anchors(device)).float().cpu()
 query_local_weight=0. if adaptive_local_margin is not None else local_feature_weight
 def encode(paths):
  preencoded=shared.get('_preencoded_query_features')
  if preencoded is not None and all(str(path) in preencoded for path in paths):
   return torch.stack([preencoded[str(path)] for path in paths])
  return encode_paths(model,paths,device,query_local_weight)
 feature_key=('roster_features',fingerprint)
 reference_diagnostic={'triggered':False,'input_images':len(refs),'local_images':0,
                       'similarity_threshold':None,'local_feature_weight':None}
 if feature_key in shared:identities,centroids,reference_diagnostic=shared[feature_key]
 else:
  cached=torch.load(cache,map_location='cpu',weights_only=True) if cache and Path(cache).exists() else None
  if cached and cached.get('fingerprint')==fingerprint:
   identities=cached['identities'];centroids=cached['centroids']
   reference_diagnostic=cached.get('reference_diagnostic',reference_diagnostic)
  else:
   if adaptive_reference_similarity is None:
    features=encode_paths(model,refs,device,local_feature_weight)
   else:
    features=encode_paths(model,refs,device,0.)
    selected,reference_similarities=adaptive_reference_mask(
        features,ids,adaptive_reference_similarity)
    if selected.any():
     local_paths=[path for path,keep in zip(refs,selected.tolist()) if keep]
     local_features=encode_local_paths(model,local_paths,device)
     features=features.clone();features[selected]=fuse_global_local(
         features[selected],local_features,reference_local_feature_weight)
    reference_diagnostic={
        'triggered':bool(selected.any()),'input_images':len(refs),
        'local_images':int(selected.sum()),
        'similarity_threshold':adaptive_reference_similarity,
        'local_feature_weight':reference_local_feature_weight,
        'minimum_leave_one_out_similarity':float(reference_similarities.min())}
   identities=sorted(set(ids));centroids=torch.stack([F.normalize(features[[i for i,pid in enumerate(ids) if pid==name]].mean(0),dim=0) for name in identities])
   if cache:atomic_write(cache,lambda p:torch.save({'fingerprint':fingerprint,'identities':identities,'centroids':centroids,'reference_diagnostic':reference_diagnostic},p))
  shared[feature_key]=(identities,centroids,reference_diagnostic)
 query=Path(query);paths=tracklet_paths(query,max_frames)
 prototypes=centroids
 if adapted is not None:
  prototypes=F.normalize(photo_weight*centroids+(1-photo_weight)*torch.stack([adapted[numbers[name]] for name in identities]),dim=-1)
 shared['_rank_many_context']={'model':model,'prototypes':prototypes,'device':device,
                               'local_feature_weight':query_local_weight}
 reid_early_stopped=False
 if reid_early_stop_checks is None:
  query_features=encode(paths);scoring_paths=paths
 else:
  encoded=[]
  for start in range(0,len(paths),reid_early_stop_batch_size):
   encoded.append(encode(paths[start:start+reid_early_stop_batch_size]))
   query_features=torch.cat(encoded)
   _,reid_early_stopped=stable_score_pool_prefix(
       query_features@prototypes.T,score_pool_temperature,
       reid_early_stop_batch_size,reid_early_stop_checks,
       reid_early_stop_min_margin)
   if reid_early_stopped:break
  scoring_paths=paths[:len(query_features)]
 filter_diagnostic={'triggered':False,'minimum_medoid_similarity':None,
                    'input_frames':len(query_features),'kept_frames':len(query_features)}
 if robust_tracklet_filter:
  kept,filter_diagnostic=filter_tracklet_outliers(query_features)
  query_features=query_features[kept]
  scoring_paths=[paths[index] for index in kept.tolist()]
 adaptive_local_triggered=False;adaptive_local_preliminary_margin=None
 if adaptive_local_margin is not None:
  adaptive_local_preliminary_margin,adaptive_local_triggered=adaptive_local_decision(
      query_features@prototypes.T,score_pool_temperature,adaptive_local_margin)
  if adaptive_local_triggered:
   local_features=encode_local_paths(model,scoring_paths,device)
   query_features=fuse_global_local(query_features,local_features,local_feature_weight)
 number_anchors=(adapted[sorted(set(numbers.values()))]
                 if adapted is not None and number_margin_weight_beta else None)
 areas=None
 if crop_area_weight_beta:
  areas=[]
  for path in scoring_paths:
   with Image.open(path) as image:areas.append(image.width*image.height)
 quality_head_hash=None;quality_scale=None
 if score_pool_temperature:
  quality_logits=None
  if score_quality_head is not None:
   from .train_score_quality import ScoreQualityHead
   quality_path=Path(score_quality_head)
   quality_head_hash=digest_file(quality_path)
   quality_key=('score_quality_head',quality_head_hash)
   if quality_key not in shared:
    saved=torch.load(quality_path,map_location='cpu',weights_only=True)
    head=ScoreQualityHead(query_features.shape[1]);head.load_state_dict(saved['head']);head.eval()
    shared[quality_key]=(head,saved.get('config',{}))
   head,quality_config=shared[quality_key]
   trained_temperature=float(quality_config.get('score_pool_temperature',10))
   if abs(trained_temperature-score_pool_temperature)>1e-9:
    raise ValueError(f'Score quality head expects pooling temperature {trained_temperature:g}')
   trained_local_weight=float(quality_config.get('local_feature_weight',0.))
   if abs(trained_local_weight-local_feature_weight)>1e-9:
    raise ValueError(f'Score quality head expects local feature weight {trained_local_weight:g}')
   quality_scale=float(quality_config.get('quality_scale',1.))
   with torch.inference_mode():quality_logits=head(query_features)
  scores,score_weights=pool_identity_scores(
      query_features@prototypes.T,score_pool_temperature,quality_logits,quality_scale or 1.)
  factorized_assignment_scores=None
  if factorized_assignment_photo_weight is not None:
   number_prototypes=torch.stack([adapted[numbers[name]] for name in identities])
   factorized_frame_scores=(
       factorized_assignment_photo_weight*(query_features@centroids.T)+
       (1-factorized_assignment_photo_weight)*(query_features@number_prototypes.T))
   factorized_assignment_scores,_=pool_identity_scores(
       factorized_frame_scores,score_pool_temperature,quality_logits,quality_scale or 1.)
  weight_diagnostic=float(score_weights.max()*len(query_features))
  aggregation='Identity-conditioned softmax pooling of genuine query observations'
  query_aggregation='identity_conditioned_score_softmax_v1'
 else:
  factorized_assignment_scores=None
  feature,weights=aggregate_tracklet(query_features,number_anchors,areas,
                                      number_margin_weight_beta,crop_area_weight_beta)
  scores=prototypes@feature
  weight_diagnostic=float(weights.max()*len(weights))
  aggregation=('Mean normalized genuine query observations' if not number_margin_weight_beta and not crop_area_weight_beta
               else 'Softmax-weighted genuine query observations')
  query_aggregation='softmax_number_margin_and_standardized_log_area_v1'
 order=torch.argsort(scores,descending=True,stable=True)[:top_k]
 jersey_number_evidence=None;jnr_checkpoint_hash=None;jnr_source_hash=None
 if jnr_tracklet_numbers:
  import cv2
  from .jersey_model import MULTIVIEW_CROPS,JerseyModelReader,confirm_predictions
  jnr_checkpoint=Path(jnr_checkpoint or ROOT/'weights/uncertainty_jnr_small.pt')
  jnr_source=Path(jnr_source or ROOT/'weights/uncertainty_jnr_source')
  reader_key=('jnr_model',str(jnr_checkpoint.resolve()),str(jnr_source.resolve()),str(device),
              tuple(sorted(set(numbers.values()))),jnr_min_score,jnr_max_uncertainty,
              jnr_multiview,jnr_adaptive_multiview)
  if reader_key not in shared:
   shared[reader_key]=JerseyModelReader(jnr_checkpoint,jnr_source,numbers.values(),device,
                                        jnr_min_score,jnr_max_uncertainty,
                                        crop_views=(MULTIVIEW_CROPS if
                                                    jnr_multiview or jnr_adaptive_multiview
                                                    else None),
                                        adaptive_view_min_score=(
                                            .6 if jnr_adaptive_multiview else None),
                                        adaptive_view_max_uncertainty=(
                                            .4 if jnr_adaptive_multiview else None))
  reader=shared[reader_key]
  shared['_jnr_rank_many_context']={'reader':reader}
  prediction_cache=shared.get('_preencoded_jnr_predictions')
  predictions=(cached_jnr_tracklet(
      reader,paths,prediction_cache,jnr_early_stop_votes,jnr_early_stop_batch_size)
      if jnr_early_stop_votes is not None and prediction_cache is not None else None)
  if predictions is None:
   jnr_crops=[cv2.imread(str(path)) for path in paths]
   predictions=(reader.predict_tracklet(
       jnr_crops,jnr_early_stop_votes,jnr_early_stop_batch_size)
       if jnr_early_stop_votes is not None else reader.predict_crops(jnr_crops))
  jersey_number_evidence=confirm_predictions(
      predictions,set(numbers.values()),jnr_min_score,jnr_max_uncertainty,jnr_min_votes,
      jnr_single_vote_min_score,jnr_single_vote_max_uncertainty)
  jersey_number_evidence.update({'reader':'uncertainty-jnr ViT-S SoccerNet','min_score':jnr_min_score,
                                 'max_uncertainty':jnr_max_uncertainty,'min_votes':jnr_min_votes})
  if jnr_multiview:jersey_number_evidence['crop_views']='default+top50+mid10_55'
  if jnr_adaptive_multiview:
   jersey_number_evidence.update({
       'crop_views':'adaptive-default+top50+mid10_55',
       'adaptive_view_min_score':.6,'adaptive_view_max_uncertainty':.4,
       'view_evaluations':reader.last_view_evaluations})
  if jnr_early_stop_votes is not None:
   jersey_number_evidence.update({
       'early_stop_votes':jnr_early_stop_votes,
       'early_stop_batch_size':jnr_early_stop_batch_size,
       'crops_processed':reader.last_crops_processed,
       'crops_skipped':len(paths)-reader.last_crops_processed})
  jnr_checkpoint_hash=digest_file(jnr_checkpoint)
  jnr_source_hash=digest_file(jnr_source/'src/uncertainty_jnr/model.py')
 team_color_descriptor=None
 if teams is not None:
  import cv2
  from .team_color import mean_shirt_hs_descriptor
  descriptor_paths=paths if reid_early_stop_checks is not None else scoring_paths
  descriptor=mean_shirt_hs_descriptor([cv2.imread(str(path)) for path in descriptor_paths])
  team_color_descriptor=descriptor.tolist() if descriptor is not None else None
 scoring_config={'roster_fingerprint':fingerprint,'roster_numbers_sha256':digest_file(roster_numbers) if roster_numbers is not None else None,'feature_device_type':torch.device(device).type,'photo_weight':photo_weight,'number_margin_weight_beta':number_margin_weight_beta,'crop_area_weight_beta':crop_area_weight_beta,'score_pool_temperature':score_pool_temperature,'score_quality_head_sha256':quality_head_hash,'score_quality_scale':quality_scale,'max_frames':max_frames,'query_aggregation':query_aggregation,'jnr_tracklet_numbers':jnr_tracklet_numbers,'jnr_checkpoint_sha256':jnr_checkpoint_hash,'jnr_source_model_sha256':jnr_source_hash,'jnr_min_score':jnr_min_score if jnr_tracklet_numbers else None,'jnr_max_uncertainty':jnr_max_uncertainty if jnr_tracklet_numbers else None,'jnr_min_votes':jnr_min_votes if jnr_tracklet_numbers else None}
 if factorized_assignment_photo_weight is not None:
  scoring_config['factorized_assignment_photo_weight']=factorized_assignment_photo_weight
 if local_feature_weight:
  scoring_config.update({'local_feature_weight':local_feature_weight,
                         'local_view':f'upper_{UPPER_BODY_FRACTION:g}'})
 if adaptive_local_margin is not None:
  scoring_config['adaptive_local_margin']=adaptive_local_margin
 if adaptive_reference_similarity is not None:
  scoring_config.update({
      'adaptive_reference_similarity':adaptive_reference_similarity,
      'reference_local_feature_weight':reference_local_feature_weight})
 if roster_teams is not None:
  scoring_config.update({'roster_teams_sha256':digest_file(roster_teams),
                         'team_color_descriptor':'hs18x3_v1'})
 if robust_tracklet_filter:
  scoring_config.update({'robust_tracklet_filter':True,'robust_similarity_threshold':.35,
                         'robust_keep_fraction':.7})
 if reid_early_stop_checks is not None:
  scoring_config.update({'reid_early_stop_checks':reid_early_stop_checks,
                         'reid_early_stop_batch_size':reid_early_stop_batch_size,
                         'reid_early_stop_min_margin':reid_early_stop_min_margin})
 if jnr_tracklet_numbers and jnr_single_vote_min_score is not None:
  scoring_config.update({'jnr_single_vote_min_score':jnr_single_vote_min_score,
                         'jnr_single_vote_max_uncertainty':jnr_single_vote_max_uncertainty})
 if jnr_tracklet_numbers:scoring_config['jnr_full_number_probabilities']=True
 if jnr_multiview:scoring_config['jnr_crop_views']='default+top50+mid10_55'
 if jnr_adaptive_multiview:
  scoring_config.update({'jnr_crop_views':'adaptive-default+top50+mid10_55',
                         'jnr_adaptive_view_min_score':.6,
                         'jnr_adaptive_view_max_uncertainty':.4})
 if jnr_early_stop_votes is not None:
  scoring_config.update({'jnr_early_stop_votes':jnr_early_stop_votes,
                         'jnr_early_stop_batch_size':jnr_early_stop_batch_size})
 scoring_fingerprint=hashlib.sha256(json.dumps(scoring_config,sort_keys=True).encode()).hexdigest()
 return {'checkpoint':str(Path(checkpoint).resolve()),'roster_fingerprint':fingerprint,'scoring_fingerprint':scoring_fingerprint,'scoring_config':scoring_config,'frames_input':len(paths),'frames_used':len(query_features),'reid_early_stopped':reid_early_stopped,'tracklet_filter':filter_diagnostic,'adaptive_local_triggered':adaptive_local_triggered,'adaptive_local_preliminary_margin':adaptive_local_preliminary_margin,'adaptive_local_frames_encoded':len(query_features) if adaptive_local_triggered else 0,'adaptive_reference_views':reference_diagnostic,'identities':len(identities),'reference_images':len(refs),'score_type':'Pooled cosine similarity; not calibrated identity probability','roster_crop':roster_crop,'roster_photos_without_a_dominant_person':undetected,'aggregation':f'Mean normalized reference features per identity; {aggregation}','photo_weight':photo_weight,**({'local_feature_weight':local_feature_weight} if local_feature_weight else {}),'uses_roster_numbers':adapted is not None,'number_margin_weight_beta':number_margin_weight_beta,'crop_area_weight_beta':crop_area_weight_beta,'score_pool_temperature':score_pool_temperature,'jersey_number_evidence':jersey_number_evidence,**({'team_color_descriptor':team_color_descriptor} if teams is not None else {}),'query_weight_max_over_mean':weight_diagnostic,'ranked_identities':[{'identity':identities[i],'similarity':float(scores[i]),**({'factorized_assignment_similarity':float(factorized_assignment_scores[i])} if factorized_assignment_scores is not None else {}),**({'number':numbers[identities[i]]} if numbers is not None else {}),**({'team':teams[identities[i]]} if teams is not None else {})} for i in order.tolist()]}


def _preencode_stable_tracklets(queries,shared,max_frames,batch_size,stable_checks,min_margin,
                                score_pool_temperature):
 """Round-batch several tracklets while preserving each tracklet's stop decision."""
 context=shared['_rank_many_context'];model=context['model'];prototypes=context['prototypes']
 states={str(query):{'paths':tracklet_paths(query,max_frames),'position':0,'features':[]}
         for query in queries}
 active=list(states)
 cache=shared.setdefault('_preencoded_query_features',{})
 while active:
  blocks=[];flat=[]
  for key in active:
   state=states[key];block=state['paths'][state['position']:state['position']+batch_size]
   blocks.append((key,block));flat.extend(block)
  encoded=encode_paths(model,flat,context['device'],context['local_feature_weight'])
  offset=0;remaining=[]
  for key,block in blocks:
   values=encoded[offset:offset+len(block)];offset+=len(block)
   state=states[key];state['features'].append(values);state['position']+=len(block)
   for path,feature in zip(block,values):cache[str(path)]=feature
   _,stopped=stable_score_pool_prefix(
       torch.cat(state['features'])@prototypes.T,score_pool_temperature,
       batch_size,stable_checks,min_margin)
   if not stopped and state['position']<len(state['paths']):remaining.append(key)
  active=remaining


def _preencode_jnr_tracklets(queries,shared,max_frames,stop_votes,check_every):
 """Round-batch JNR frames while preserving per-tracklet vote stopping."""
 import cv2
 from .jersey_model import confirm_predictions
 reader=shared['_jnr_rank_many_context']['reader']
 states={str(query):{'paths':tracklet_paths(query,max_frames),'position':0,'predictions':[]}
         for query in queries}
 active=list(states)
 cache=shared.setdefault('_preencoded_jnr_predictions',{})
 while active:
  blocks=[];flat=[]
  for key in active:
   state=states[key];block=state['paths'][state['position']:state['position']+check_every]
   blocks.append((key,block));flat.extend(block)
  values=reader.predict_crops([cv2.imread(str(path)) for path in flat])
  costs=reader.last_view_evaluations_by_crop
  offset=0;remaining=[]
  for key,block in blocks:
   block_values=values[offset:offset+len(block)]
   block_costs=costs[offset:offset+len(block)];offset+=len(block)
   state=states[key];state['predictions'].extend(block_values);state['position']+=len(block)
   for path,prediction,cost in zip(block,block_values,block_costs):
    cache[str(path)]=(prediction,cost)
   evidence=confirm_predictions(
       state['predictions'],reader.allowed,reader.min_score,reader.max_uncertainty,
       min_votes=stop_votes)
   if evidence['confirmed_number'] is None and state['position']<len(state['paths']):
    remaining.append(key)
  active=remaining


def rank_many(checkpoint,roster,queries,**kwargs):
 """Rank several tracklets while loading each neural network only once."""
 queries=[Path(query) for query in queries]
 names=[query.name for query in queries]
 if len(names)!=len(set(names)):raise ValueError('Batch query names must be unique')
 shared={}
 if not queries:return {}
 results={queries[0].name:rank(checkpoint,roster,queries[0],_shared=shared,**kwargs)}
 checks=kwargs.get('reid_early_stop_checks')
 if checks is not None and len(queries)>1 and '_rank_many_context' in shared:
  _preencode_stable_tracklets(
      queries[1:],shared,kwargs.get('max_frames',64),
      kwargs.get('reid_early_stop_batch_size',2),checks,
      kwargs.get('reid_early_stop_min_margin',0.),kwargs.get('score_pool_temperature',0.))
 jnr_votes=kwargs.get('jnr_early_stop_votes')
 if jnr_votes is not None and len(queries)>1 and '_jnr_rank_many_context' in shared:
  _preencode_jnr_tracklets(
      queries[1:],shared,kwargs.get('max_frames',64),jnr_votes,
      kwargs.get('jnr_early_stop_batch_size',4))
 results.update({query.name:rank(checkpoint,roster,query,_shared=shared,**kwargs)
                 for query in queries[1:]})
 return results

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ['checkpoint','roster']:p.add_argument('--'+key,required=True)
 queries=p.add_mutually_exclusive_group(required=True)
 queries.add_argument('--query')
 queries.add_argument('--queries-dir',help='Directory whose immediate child directories are tracklets')
 p.add_argument('--device',default=default_device());p.add_argument('--top-k',type=int,default=10);p.add_argument('--max-frames',type=int,default=64);p.add_argument('--cache');p.add_argument('--output')
 p.add_argument('--no-roster-crop',action='store_true',help='Use whole roster photographs instead of dominant-person crops')
 p.add_argument('--crop-dir',help='Where cropped roster photographs are written')
 p.add_argument('--roster-weights',help='YOLO segmentation checkpoint for cropping full roster photographs')
 p.add_argument('--roster-numbers',help='JSON mapping roster folder names to jersey numbers; duplicate numbers are allowed')
 p.add_argument('--roster-teams',help='JSON mapping roster folder names to teams for soft team-color assignment')
 p.add_argument('--photo-weight',type=float,default=1.,help='Photo fraction in a fused prototype; use a weight chosen on validation')
 p.add_argument('--local-feature-weight',type=float,default=0.,help='Blend upper-body features into global features; validation-selected pure-ReID setting is 0.4')
 p.add_argument('--adaptive-local-margin',type=float,help='Encode upper-body query views only when the global pooled top-1 margin is below this threshold; validation setting is 0.03')
 p.add_argument('--adaptive-reference-similarity',type=float,help='Encode an upper-body reference view only below this leave-one-out global similarity; joint validation setting is 0.8')
 p.add_argument('--reference-local-feature-weight',type=float,default=.5,help='Local-view weight for adaptively selected references; joint validation setting is 0.5')
 p.add_argument('--number-margin-weight-beta',type=float,default=0.,help='Weight tracklet crops by number confidence; combined validation setting is 20')
 p.add_argument('--crop-area-weight-beta',type=float,default=0.,help='Weight tracklet crops by relative pixel area; combined validation setting is 0.5')
 p.add_argument('--score-pool-temperature',type=float,default=0.,help='Identity-conditioned tracklet score pooling; validation setting is 10')
 p.add_argument('--factorized-assignment-photo-weight',type=float,help='Also emit separate photo/number scores for complete-tracklet assignment; validation setting is 0.3')
 p.add_argument('--score-quality-head',help='Optional learned frame-quality bias for identity-conditioned score pooling')
 p.add_argument('--robust-tracklet-filter',action='store_true',help='Trim a medoid-distant minority when a tracklet appears mixed')
 p.add_argument('--reid-early-stop-checks',type=int,help='Stop ReID encoding after this many repeated pooled top-1 checks; validation setting is 3')
 p.add_argument('--reid-early-stop-batch-size',type=int,default=2,help='Frames encoded between ReID early-stop checks; validation setting is 2')
 p.add_argument('--reid-early-stop-min-margin',type=float,default=0.,help='Minimum pooled top-1 margin for ReID early stopping; validation setting is 0')
 p.add_argument('--jnr-tracklet-numbers',action='store_true',help='Confirm jersey numbers from at least two tracklet frames with the external uncertainty-JNR model')
 p.add_argument('--jnr-multiview',action='store_true',help='Use validation-selected default, top-50%, and 10%-55% JNR crops; one vote per source frame')
 p.add_argument('--jnr-adaptive-multiview',action='store_true',help='Add the two alternate JNR crops only when the default view is uncertain')
 p.add_argument('--jnr-early-stop-votes',type=int,help='Stop a tracklet after this many repeated accepted JNR reads; validation setting is 2')
 p.add_argument('--jnr-early-stop-batch-size',type=int,default=4,help='Frames checked between JNR early-stop decisions; validation setting is 4')
 p.add_argument('--jnr-checkpoint',default=str(ROOT/'weights/uncertainty_jnr_small.pt'))
 p.add_argument('--jnr-source',default=str(ROOT/'weights/uncertainty_jnr_source'))
 p.add_argument('--jnr-min-score',type=float,default=.5);p.add_argument('--jnr-max-uncertainty',type=float,default=.5);p.add_argument('--jnr-min-votes',type=int,default=2)
 p.add_argument('--jnr-single-vote-min-score',type=float);p.add_argument('--jnr-single-vote-max-uncertainty',type=float)
 a=p.parse_args();kwargs={'device':a.device,'top_k':a.top_k,'max_frames':a.max_frames,'cache':a.cache,
  'roster_crop':not a.no_roster_crop,'crop_dir':a.crop_dir,'roster_numbers':a.roster_numbers,
  'roster_teams':a.roster_teams,
  'photo_weight':a.photo_weight,'roster_weights':a.roster_weights,
  'local_feature_weight':a.local_feature_weight,
  'adaptive_local_margin':a.adaptive_local_margin,
  'adaptive_reference_similarity':a.adaptive_reference_similarity,
  'reference_local_feature_weight':a.reference_local_feature_weight,
  'number_margin_weight_beta':a.number_margin_weight_beta,'crop_area_weight_beta':a.crop_area_weight_beta,
  'score_pool_temperature':a.score_pool_temperature,'score_quality_head':a.score_quality_head,
  'factorized_assignment_photo_weight':a.factorized_assignment_photo_weight,
  'robust_tracklet_filter':a.robust_tracklet_filter,
  'reid_early_stop_checks':a.reid_early_stop_checks,
  'reid_early_stop_batch_size':a.reid_early_stop_batch_size,
  'reid_early_stop_min_margin':a.reid_early_stop_min_margin,
  'jnr_tracklet_numbers':a.jnr_tracklet_numbers,
  'jnr_multiview':a.jnr_multiview,
  'jnr_adaptive_multiview':a.jnr_adaptive_multiview,
  'jnr_early_stop_votes':a.jnr_early_stop_votes,
  'jnr_early_stop_batch_size':a.jnr_early_stop_batch_size,
  'jnr_checkpoint':a.jnr_checkpoint,'jnr_source':a.jnr_source,'jnr_min_score':a.jnr_min_score,
  'jnr_max_uncertainty':a.jnr_max_uncertainty,'jnr_min_votes':a.jnr_min_votes,
  'jnr_single_vote_min_score':a.jnr_single_vote_min_score,
  'jnr_single_vote_max_uncertainty':a.jnr_single_vote_max_uncertainty}
 if a.query:
  result=rank(a.checkpoint,a.roster,a.query,**kwargs)
  if a.output:atomic_json(a.output,result)
  print(json.dumps(result,indent=2))
 else:
  root=Path(a.queries_dir)
  batch_queries=sorted((path for path in root.iterdir() if path.is_dir()),key=lambda path:path.name)
  if not batch_queries:p.error('--queries-dir has no immediate child tracklet directories')
  if not a.output:p.error('--output must be a directory for batch inference')
  output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
  results=rank_many(a.checkpoint,a.roster,batch_queries,**kwargs)
  for name,result in results.items():atomic_json(output/(name+'.json'),result)
  print(json.dumps({'tracklets':len(results),'output':str(output.resolve())},indent=2))
if __name__=='__main__':main()
