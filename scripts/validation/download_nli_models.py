#!/usr/bin/env python3
"""Download pinned model snapshots before offline Slurm inference."""
import argparse
from pathlib import Path
from nli_common import config, dump

def main():
    from huggingface_hub import snapshot_download, HfApi
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-root',type=Path,required=True)
    a=p.parse_args(); a.model_root.mkdir(parents=True,exist_ok=True)
    for name,spec in config()['models'].items():
        files=HfApi().list_repo_files(spec['repo'],revision=spec['revision'])
        # Prefer safetensors, avoid downloading two copies of the weights.
        weights=[x for x in files if x.endswith('.safetensors') and '/' not in x]
        if not weights: weights=[x for x in files if x.startswith('pytorch_model') and x.endswith('.bin')]
        if not weights: raise RuntimeError(f'No PyTorch weights for {name}')
        path=Path(snapshot_download(repo_id=spec['repo'],revision=spec['revision'],local_dir=a.model_root/name,allow_patterns=['*.json','*.model','vocab.txt','merges.txt','*.spm',*weights]))
        dump(path/'qfr_model_provenance.json',{'repo':spec['repo'],'revision':spec['revision']})
        print(name,path,flush=True)
if __name__=='__main__': main()
