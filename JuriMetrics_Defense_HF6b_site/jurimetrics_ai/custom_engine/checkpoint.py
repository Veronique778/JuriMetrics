"""Bounded JSON metadata and tensor-only PyTorch checkpoints; never pickle model objects."""
from hashlib import sha256
from pathlib import Path
import json
import zipfile
from .config import EngineConfig
from .vocabulary import Vocabulary

MAX_CHECKPOINT_BYTES=64_000_000
MAX_JSON_BYTES=4_000_000


def json_read(path):
    path=Path(path)
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError('Checkpoint metadata exceeds size limit')
    return json.loads(path.read_text(encoding='utf-8'))


def resolve_checkpoint(folder):
    folder=Path(folder)
    if (folder/'latest.json').is_file():
        descriptor=json_read(folder/'latest.json')
        if not isinstance(descriptor,dict):
            raise ValueError('Invalid checkpoint descriptor')
        pointer=descriptor.get('checkpoint','')
        if not isinstance(pointer,str) or Path(pointer).name != pointer or pointer in ('','.','..'):
            raise ValueError('Invalid checkpoint pointer')
        target=(folder/pointer).resolve()
        if target.parent != folder.resolve():
            raise ValueError('Checkpoint path escapes model directory')
        folder=target
    return folder


def read_manifest(folder):
    folder=resolve_checkpoint(folder)
    manifest=json_read(folder/'manifest.json')
    if not isinstance(manifest,dict):
        raise ValueError('Invalid checkpoint manifest')
    if (manifest.get('schema')!=1 or manifest.get('architecture')!='jurimetrics_bigru_attention_v1'
        or manifest.get('dataset_type') not in ('synthetic_smoke','human_reviewed_real')):
        raise ValueError('Unsupported checkpoint schema')
    return folder,manifest


def save_checkpoint(folder,model,vocabulary,config,metadata):
    import torch
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    if any((folder/name).exists() for name in ('manifest.json','weights.pt','vocabulary.json','config.json')):
        raise ValueError('Versioned checkpoint already exists; refusing to overwrite')
    files={}
    torch.save(model.state_dict(),folder/'weights.pt')
    (folder/'vocabulary.json').write_text(json.dumps(vocabulary.tokens,ensure_ascii=False),encoding='utf-8')
    (folder/'config.json').write_text(json.dumps(config.to_dict()),encoding='utf-8')
    for name in ('weights.pt','vocabulary.json','config.json'):
        if (folder/name).stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError('Checkpoint exceeds size limit')
        files[name]=sha256((folder/name).read_bytes()).hexdigest()
    manifest=dict(metadata,schema=1,architecture='jurimetrics_bigru_attention_v1',files=files,trained=True)
    (folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest


def verify_checkpoint_files(folder, manifest):
    folder=Path(folder)
    if not isinstance(manifest.get('files'),dict):
        raise ValueError('Missing checkpoint file hashes')
    for name in ('weights.pt','vocabulary.json','config.json'):
        path=folder/name
        if path.is_symlink() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError('Untrusted checkpoint file')
        if sha256(path.read_bytes()).hexdigest()!=manifest['files'].get(name):
            raise ValueError('Checkpoint checksum mismatch')
    config=EngineConfig(**json_read(folder/'config.json')).validate()
    vocabulary=Vocabulary(json_read(folder/'vocabulary.json'))
    return config,vocabulary


def load_checkpoint(folder):
    import torch
    from .neural_network import SiameseLegalNetwork
    folder,manifest=read_manifest(folder)
    config,vocabulary=verify_checkpoint_files(folder,manifest)
    model=SiameseLegalNetwork(len(vocabulary),config)
    # No arbitrary Python deserialization or executable model code.
    if not zipfile.is_zipfile(folder/'weights.pt'):
        raise ValueError('Expected bounded tensor ZIP checkpoint')
    with zipfile.ZipFile(folder/'weights.pt') as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_CHECKPOINT_BYTES:
            raise ValueError('Uncompressed checkpoint exceeds size limit')
    state=torch.load(folder/'weights.pt',map_location='cpu',weights_only=True)
    if (not isinstance(state,dict) or not all(isinstance(t,torch.Tensor) and torch.isfinite(t).all() for t in state.values())):
        raise ValueError('Invalid/nonfinite tensor state')
    model.load_state_dict(state,strict=True)
    model.eval()
    return model,vocabulary,config,manifest
