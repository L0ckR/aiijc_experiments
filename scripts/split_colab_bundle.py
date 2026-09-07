import hashlib,json
from pathlib import Path
root=Path('outputs/colab_context_screen');source=root/'screen.npz'
chunks=[]
with source.open('rb') as stream:
    while data:=stream.read(4*1024*1024):
        name=f'screen.part.{len(chunks):03d}'
        (root/name).write_bytes(data);chunks.append(name)
with source.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
(root/'chunks.json').write_text(json.dumps({'chunks':chunks,'sha256':checksum}))
print('chunks',len(chunks),flush=True)
