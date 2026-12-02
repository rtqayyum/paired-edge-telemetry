"""Download and hash-check the pinned GGUF shards in an HPC allocation."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import shutil
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
    if platform.system()!='Linux' or not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('Download the large model only in an allocated HPC job')
    manifest=json.loads((ROOT/'provenance/model_manifest.json').read_text());a.destination.mkdir(parents=True,exist_ok=True)
    for item in manifest['files']:
        target=a.destination/item['name']
        def verified(path):
            if not path.exists() or path.stat().st_size!=item['size']:return False
            h=hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
            return h.hexdigest()==item['sha256']
        if verified(target):print('VERIFIED',item['name'],flush=True);continue
        if target.exists():raise RuntimeError('Existing shard differs; inspect before replacing: '+str(target))
        temporary=target.with_suffix(target.suffix+'.partial')
        url='https://huggingface.co/'+manifest['repo']+'/resolve/'+manifest['revision']+'/'+urllib.parse.quote(item['name'])
        with urllib.request.urlopen(url,timeout=300) as response,temporary.open('wb') as output:
            shutil.copyfileobj(response,output,length=8*1024*1024)
        if not verified(temporary):raise RuntimeError('Downloaded shard failed its pinned checksum')
        temporary.replace(target);print('VERIFIED',item['name'],flush=True)


if __name__=='__main__':main()
