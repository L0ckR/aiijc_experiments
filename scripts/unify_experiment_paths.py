"""Move historical artifacts with legacy aliases; leave campaign paths intact."""
import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'experiments/path_migration.json'


def family(name):
    name = name.removeprefix('models_').lower()
    for tokens, group in [
        (('blend', 'stacking', 'ensemble', 'full_refit', 'runb', 'joint_', 'quality_combiner'), 'ensembles'),
        (('siglip',), 'siglip'), (('dino',), 'dino'), (('clip',), 'clip'),
        (('stat', 'cat2'), 'tabular'),
        (('geometry', 'topology', 'mesh', 'point', 'dgcnn'), 'geometry'),
        (('convnext', 'efficient', 'effnet'), 'image_backbones'),
    ]:
        if any(token in name for token in tokens):
            return group
    return 'baseline_and_other'


def active_paths():
    paths, processes = [], []
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = (proc / 'cmdline').read_bytes().split(b'\0')
            if not args or 'python' not in Path(os.fsdecode(args[0])).name:
                continue
            cwd = (proc / 'cwd').resolve()
            if cwd != ROOT and ROOT not in cwd.parents:
                continue
            script = next((os.fsdecode(a) for a in args[1:] if a.endswith(b'.py')), 'python module')
            processes.append({'pid': int(proc.name), 'script': script})
            paths.append(cwd)
            for fd in (proc / 'fd').iterdir():
                try:
                    paths.append(fd.resolve(strict=True))
                except OSError:
                    pass
        except (OSError, ProcessLookupError):
            continue
    return paths, processes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if MANIFEST.exists():
        raise SystemExit('Migration manifest already exists; inspect it before another migration.')
    opened, processes = active_paths()
    moves, retained = [], []
    candidates = sorted((ROOT / 'reports').iterdir()) + sorted(ROOT.glob('models*'))
    for path in candidates:
        reason = None
        if path.is_symlink():
            reason = 'existing symlink'
        elif path.name.startswith('single19_') or path.name == 'models_research':
            reason = 'campaign paths protected, including nonsymlink guards'
        elif path.suffix == '.md' or path.name.startswith('experiment_'):
            reason = 'central documentation/index'
        elif any(p == path or path in p.parents for p in opened):
            reason = 'open by local Python process'
        else:
            contents = [path] + (list(path.rglob('*')) if path.is_dir() else [])
            if any(p.lstat().st_mtime > time.time() - 3600 for p in contents):
                reason = 'modified within the last hour'
        if reason:
            retained.append({'path': str(path.relative_to(ROOT)), 'reason': reason})
            continue
        kind = 'models' if path.parent == ROOT else 'reports'
        target = ROOT / 'experiments' / family(path.name) / kind / path.name
        if target.exists():
            raise RuntimeError(f'Target exists: {target}')
        moves.append({'old': str(path.relative_to(ROOT)), 'new': str(target.relative_to(ROOT)),
                      'inode': path.stat().st_ino, 'device': path.stat().st_dev, 'state': 'planned'})
    record = {'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'local_python_processes': processes, 'moves': moves, 'retained': retained}
    if not args.apply:
        print(json.dumps({'planned_moves': len(moves), 'retained': len(retained), 'processes': processes}, indent=2))
        return
    MANIFEST.parent.mkdir(exist_ok=True)
    def save():
        tmp = MANIFEST.with_suffix('.tmp')
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
        tmp.replace(MANIFEST)
    save()
    for item in moves:
        old, new = ROOT / item['old'], ROOT / item['new']
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)
        try:
            old.symlink_to(os.path.relpath(new, old.parent), target_is_directory=new.is_dir())
        except Exception:
            new.rename(old)
            raise
        assert old.resolve() == new
        assert (new.stat().st_dev, new.stat().st_ino) == (item['device'], item['inode'])
        item['state'] = 'moved'
        save()
    print(json.dumps({'moved': len(moves), 'retained': len(retained)}, indent=2))


if __name__ == '__main__':
    main()
