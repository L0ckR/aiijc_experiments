"""Inert execution contract; explicit review must supply native build artifacts."""
import argparse,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');a=p.parse_args()
 if not a.execute: print('PREPARED_NOT_DISPATCHED');return
 m=json.loads((Path(__file__).parent/'manifest.json').read_text())
 raise RuntimeError('FAIL_CLOSED: require separately reviewed pinned torkit3d/Apex build, PointNeXt-v2 priority proof, exclusive lease, and native equivalence artifacts before download/forward')
if __name__=='__main__':main()
