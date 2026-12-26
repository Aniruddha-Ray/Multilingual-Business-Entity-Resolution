"""Run the supplied official matching checks without its CLI candidate autodetection."""
import argparse
import importlib.util
import json
from pathlib import Path


def run(validator_path, matching_path, test_dir):
    spec = importlib.util.spec_from_file_location('challenge_official_validator', validator_path)
    if spec is None or spec.loader is None:
        raise ValueError('Cannot load the supplied challenge validator')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    errors, warnings = module.validate(str(matching_path), None, str(test_dir), check_ids=True)
    # No warnings are accepted: missing source files would otherwise skip ID checking.
    return {'status': 'PASS' if not errors and not warnings else 'FAIL',
            'official_matching_checks': True, 'check_ids': True,
            'candidate_checks': 'Performed separately by validate_streaming.py',
            'errors': errors, 'warnings': warnings}


def main():
    parser = argparse.ArgumentParser()
    for name in ['validator', 'matching', 'test', 'out']:
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    result = run(Path(args.validator), Path(args.matching), Path(args.test))
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
