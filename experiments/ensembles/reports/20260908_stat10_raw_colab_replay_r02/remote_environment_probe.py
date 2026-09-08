import json,importlib.metadata as m,subprocess
versions={}
for name in ['torch','torchvision','timm','numpy','scipy','pandas','catboost','scikit-learn','Pillow']:
 try:versions[name]=m.version(name)
 except m.PackageNotFoundError:versions[name]=None
print(json.dumps({'versions':versions,'driver':subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()}))
