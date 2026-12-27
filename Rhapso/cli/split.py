"""Standalone CLI configuration for the existing SplitDataset pipeline."""
from Rhapso.cli import ui as _ui

from copy import deepcopy
import inspect
import math
from pathlib import Path

FIELDS = (
    "point_density", "min_points", "max_points", "error", "exclude_radius",
    "target_image_size", "target_overlap",
)
PATHS = ("xml_file_path", "xml_output_file_path", "n5_path")


def validate_parameter(key, value):
    if key in {"target_image_size", "target_overlap"}:
        minimum = 1 if key == "target_image_size" else 0
        if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
            type(item) is not int or item < minimum for item in value
        ):
            raise ValueError(f"{key} requires three XYZ integers >= {minimum}.")
    elif key in {"min_points", "max_points"}:
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer.")
    elif type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be a finite nonnegative number.")


def validate(config):
    for key in FIELDS:
        validate_parameter(key, config[key])
    if any(overlap >= size for overlap, size in zip(
        config["target_overlap"], config["target_image_size"]
    )):
        raise ValueError("Each target_overlap must be smaller than target_image_size.")
    if config["xml_file_path"] == config["xml_output_file_path"]:
        raise ValueError("Choose a separate output XML file for the split dataset.")


def edit_locations(config, ask):
    _ui.section('SETUP / INPUT & OUTPUT')
    from Rhapso.cli.alignment_stages import read_location
    for key, label in (('xml_file_path', 'Input XML describing the aligned tiles'), ('n5_path', 'Existing points directory (also receives split points)'), ('xml_output_file_path', 'Output split XML file')):
        config[key] = read_location(config, ask, label, config.get(key))


def read_parameter(key, ask, current=None):
    import yaml
    while True:
        label = key + (" (XYZ)" if key.startswith("target_") else "")
        raw = ask(label, None if current is None else yaml.safe_dump(
            current, default_flow_style=True
        ).split("\n...")[0].strip())
        try:
            value = yaml.safe_load(raw)
            validate_parameter(key, value)
            return value
        except (ValueError, TypeError, yaml.YAMLError) as error:
            print(f"Invalid setting: {error}")


def edit_parameters(config, ask):
    _ui.section('SETUP / PARAMETERS')
    while True:
        _ui.heading('\nSPLIT PARAMETERS (sizes and overlaps use XYZ)')
        for index, key in enumerate(FIELDS, 1):
            print(f'  {index}. {key:<24} {config[key]}')
        answer = ask('Choose a parameter number, or c to continue', 'c').lower()
        try:
            if answer == 'c':
                validate(config)
                return
            index = int(answer)
            if not 1 <= index <= len(FIELDS):
                raise ValueError('Choose a displayed number or c.')
            key = FIELDS[index - 1]
            config[key] = read_parameter(key, ask, config[key])
        except (ValueError, TypeError) as error:
            print(f'Invalid setting: {error}')


def preflight(parameters):
    import json
    import xml.etree.ElementTree as ET
    import fsspec
    with fsspec.open(parameters["xml_file_path"], "rb", skip_instance_cache=True) as handle:
        ET.parse(handle)
    manifest = parameters["n5_path"].rstrip("/") + "/manifest.json"
    with fsspec.open(manifest, "r", skip_instance_cache=True) as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("points"), dict):
        raise ValueError("The existing points directory needs a valid point manifest.")


def run_parameters(parameters):
    import inspect
    from pathlib import Path
    from Rhapso.pipelines.ray.split_dataset import SplitDataset
    inspect.signature(SplitDataset).bind(**parameters)
    output = parameters["xml_output_file_path"]
    if not output.startswith("s3://"):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    return SplitDataset(**parameters).run()


def execute(config):
    parameters = {key: config[key] for key in PATHS + FIELDS}
    preflight(parameters)
    if config["execution_backend"] == "local":
        return run_parameters(parameters)

    from Rhapso.cli.aws import run_aws_pipeline
    program = "import sys, yaml\n"
    program += inspect.getsource(preflight) + "\n"
    program += inspect.getsource(run_parameters) + "\n"
    program += (
        "with open(sys.argv[1], encoding='utf-8') as handle:\n"
        "    parameters = yaml.safe_load(handle)\n"
        "preflight(parameters)\n"
        "run_parameters(parameters)\n"
    )
    effective = dict(config)
    effective["_aws_job"] = {
        "parameters": parameters,
        "script": program,
        "locations": [parameters[key] for key in PATHS],
    }
    return run_aws_pipeline(effective)


def configure_split():
    import yaml
    from Rhapso.cli import ask, TEMPLATE_PATH, Cancelled
    from Rhapso.cli.alignment_stages import choose
    from Rhapso.cli.auth import ensure_aws_authenticated, is_aws_auth_error
    defaults = yaml.safe_load(TEMPLATE_PATH.read_text())
    if not isinstance(defaults, dict):
        raise ValueError('The CLI parameter template must contain a YAML mapping.')
    values = defaults.get('split', defaults)
    if not isinstance(values, dict):
        raise ValueError('The split defaults must contain a YAML mapping.')
    config = {'pipeline': 'Split dataset'}
    backend = choose(ask, 'Run split on', {'1': 'Local machine', '2': 'AWS CPU cluster'})
    config['execution_backend'] = 'local' if backend == '1' else 'aws_cpu'
    if backend == '2':
        print('Split runs on the cluster head; Ray workers do not accelerate this stage.')
        from Rhapso.cli.aws import collect_cluster_settings
        config.update(collect_cluster_settings(ask))
    for key in FIELDS:
        value = deepcopy(values.get(key))
        try:
            validate_parameter(key, value)
        except ValueError:
            value = read_parameter(key, ask)
        config[key] = value
    edit_locations(config, ask)
    edit_parameters(config, ask)
    while True:
        _ui.summary(config, 'Split dataset')
        print('Split writes point records into the selected existing points directory.')
        prompt = 'Run split? y = run, n = edit'
        if backend == '2':
            prompt = 'Run AWS split and shut this cluster down afterward? y = run, n = edit'
        answer = ask(prompt, 'n').lower()
        if answer in {'n', 'no'}:
            options = {'1': 'Split parameters', '2': 'Input / output locations'}
            if backend == '2':
                options['3'] = 'AWS cluster settings'
            section = choose(ask, 'Choose a section', options)
            if section == '1':
                edit_parameters(config, ask)
            elif section == '2':
                edit_locations(config, ask)
            else:
                from Rhapso.cli.cluster import edit_cluster_settings
                edit_cluster_settings(config, ask)
            continue
        if answer not in {'y', 'yes'}:
            print('Please enter y, n, or q.')
            continue
        try:
            _ui.running('Split dataset')
            validate(config)
            ensure_aws_authenticated(config, ask)
            execute(config)
            _ui.complete('Split dataset')
            return
        except (Cancelled, EOFError, KeyboardInterrupt):
            raise
        except Exception as error:
            if is_aws_auth_error(error):
                print('AWS credentials were rejected. Your split settings are kept.')
                ensure_aws_authenticated(config, ask)
            else:
                print(f'Split did not complete: {type(error).__name__}: {error}')
            print('Settings retained. Review and confirm again to retry.')
