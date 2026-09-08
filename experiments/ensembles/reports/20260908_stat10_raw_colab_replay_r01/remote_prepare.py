import os,json,torch,sys
os.makedirs('/content/audit_replay_parts',exist_ok=True)
print(json.dumps({'cuda':torch.cuda.is_available(),'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'python':sys.version.split()[0]}))
