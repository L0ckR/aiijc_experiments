"""Start pinned streaming encoding after GPU dependency; head waits for complete encoding."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
import traceback


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def process_ended(pid, expected_start):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()
    except FileNotFoundError:
        return True
    return stat[0] == 'Z' or stat[19] != expected_start


def pins(config):
    for path, expected in config['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pipeline source/config changed: ' + path)


def dependency_ready(extended, pid, start):
    return (extended / 'results.json').is_file() and process_ended(pid, start)


def run(config):
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError('Fresh pipeline output required')
    output.mkdir(parents=True)
    pins(config)
    render = Path(config['render_output'])
    extended = Path(config['extended_output'])
    write(output / 'progress.json', {'status': 'waiting', 'dependencies': ['extended DINO GPU exit'],
                                     'started_at': datetime.now(timezone.utc).isoformat()})
    while True:
        for failure in [render / 'failure.json', extended / 'failure_predict.json', extended / 'failure_evaluate.json']:
            if failure.exists():
                raise RuntimeError('Dependency failed: ' + str(failure))
        if dependency_ready(extended, config['extended_pid'], config['extended_pid_start_ticks']):
            break
        time.sleep(30)
    pins(config)
    extended_result = json.loads((extended / 'results.json').read_text())
    if extended_result['status'] != 'completed':
        raise ValueError('Dependencies not completed')
    if extended_result['config_sha256'] != sha(config['extended_config']):
        raise ValueError('Wrong extended evaluation dependency')
    write(output / 'dependency_completion.json', {
        'render_complete_at_encoder_start': (render / 'complete.json').is_file(),
        'extended_results_sha256': sha(extended / 'results.json'),
        'ready_at': datetime.now(timezone.utc).isoformat()})
    if [s['name'] for s in config['stages']] != ['encoder', 'head']:
        raise ValueError('Exactly encoder then head required')
    records = []
    for stage in config['stages']:
        pins(config)
        tick = time.monotonic()
        with (output / (stage['name'] + '.log')).open('x') as log:
            process = subprocess.Popen(stage['command'], stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL)
            write(output / 'progress.json', {'status': 'running', 'stage': stage['name'], 'pid': process.pid,
                                            'started_at': datetime.now(timezone.utc).isoformat()})
            returncode = process.wait()
        if returncode:
            raise RuntimeError(f"Stage {stage['name']} exited {returncode}; see saved log")
        result = Path(stage['result'])
        if json.loads(result.read_text())['status'] != 'completed':
            raise ValueError('Stage completion missing: ' + stage['name'])
        if stage['name'] == 'encoder':
            terminal_render = json.loads((render / 'complete.json').read_text())
            if terminal_render['status'] != 'completed':
                raise ValueError('Head requires terminal completed render')
            write(output / 'render_completion.json', {'sha256': sha(render / 'complete.json')})
        records.append({'stage': stage['name'], 'seconds': time.monotonic() - tick,
                        'result': str(result), 'result_sha256': sha(result)})
    pins(config)
    write(output / 'complete.json', {'status': 'completed', 'records': records,
                                     'finished_at': datetime.now(timezone.utc).isoformat()})
    write(output / 'progress.json', {'status': 'completed'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    configuration = json.loads(Path(parser.parse_args().config).read_text())
    target = Path(configuration['output'])
    if target.exists():
        raise FileExistsError('Existing pipeline artifacts; refusing overwrite')
    try:
        run(configuration)
    except BaseException as error:
        target.mkdir(parents=True, exist_ok=True)
        write(target / 'failure.json', {'error': repr(error), 'traceback': traceback.format_exc()})
        raise
