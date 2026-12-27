"""Standalone phase correlation and solver catalog entries."""
from Rhapso.cli import ui as _ui

from copy import deepcopy
import importlib
import inspect
import math
from pathlib import Path
import re


PHASE_FIELDS = {
    "match_type": "text",
    "label": "text",
    "method": "text",
    "window": "bool",
    "channel_mode": "text",
    "channel": "int",
    "peak_mode": "text",
    "centroid_radius": "int",
    "min_peak": "float",
    "min_peak_ratio": "float",
    "exclusion_radius": "int",
    "max_shift": "vector",
    "candidate_count": "int",
    "dsxy": "int",
    "dsz": "int",
    "qc_csv_path": "optional_path",
    "include_diagonals": "bool",
}

SOLVER_FIELDS = {
    "run_type": "text",
    "relative_threshold": "float",
    "absolute_threshold": "float",
    "max_cleanup_rounds": "int",
    "min_matches": "int",
    "damp": "float",
    "regularization_weight": "float",
    "max_iterations": "int",
    "max_allowed_error": "float",
    "max_plateauwidth": "int",
    "fixed_tile": "optional_text",
}

SPECS = {
    "phase": {
        "name": "Phase correlation",
        "module": "Rhapso.pipelines.ray.phase_correlation",
        "class": "PhaseCorrelation",
        "ray": True,
        "fields": PHASE_FIELDS,
    },
    "solver": {
        "name": "Solver",
        "module": "Rhapso.pipelines.ray.solver",
        "class": "Solver",
        "ray": False,
        "fields": SOLVER_FIELDS,
    },
}


def choose(ask, prompt, options):
    while True:
        _ui.options(prompt, options)
        value = ask(prompt)
        if value in options:
            return value
        print('Choose one of the displayed options.')


def read_location(config, ask, label, current=None):
    from Rhapso.cli import normalize_location

    while True:
        try:
            value = normalize_location(ask(label, current))
        except ValueError as error:
            print(error)
            continue

        if (
            config["execution_backend"] == "aws_cpu"
            and not value.startswith("s3://")
        ):
            print("AWS processing currently requires S3 locations.")
            continue

        return value


def edit_locations(config, ask):
    _ui.section('SETUP / INPUT & OUTPUT')
    phase = config['_stage'] == 'phase'
    if phase:
        config['run_generate_xml'] = config.get('_generate_xml_default', True) and (config['input_type'] == 'zarr' or config['execution_backend'] == 'local')
        fields = (('image_file_prefix', 'Image directory / Zarr store'), ('n5_output_path', 'Phase-correlation output directory'))
        if not config['run_generate_xml']:
            fields = (('xml_input_path', 'Existing TIFF input XML'),) + fields
    else:
        fields = (('xml_file_path', 'Input XML associated with the matches'), ('n5_input_path', 'Existing points / matches directory'))
    for key, label in fields:
        value = read_location(config, ask, label, config.get(key))
        config[key] = value if key in {'xml_input_path', 'xml_file_path'} else value.rstrip('/') + '/'
    if (phase and config['run_generate_xml']) and config['input_type'] == 'zarr':
        print('XML channel is a name such as 405 or 561; correlation channel remains an index such as 0.')
        while True:
            value = ask('Channel name for XML generation', config.get('xml_channel')).strip()
            if value:
                config['xml_channel'] = value
                break
            print('Enter the image channel name, for example 405.')
    resolve_outputs(config)


def resolve_outputs(config):
    if config["_stage"] == "phase":
        if config.get(
            "run_generate_xml",
            config.get("input_type") == "zarr",
        ):
            root = config["n5_output_path"].rstrip("/")
            config["xml_input_path"] = f"{root}/dataset.xml"
    else:
        root = config["n5_input_path"].rstrip("/")
        config["output_directory"] = root + "/"
        model = re.sub(
            r"[^A-Za-z0-9_-]", "_", str(config["run_type"])
        )
        config["xml_file_path_output"] = (
            f"{root}/rhapso-solver-{model}.xml"
        )
        if config["xml_file_path_output"] == config["xml_file_path"]:
            config["xml_file_path_output"] = (
                f"{root}/rhapso-solver-{model}-refined.xml"
            )
        config["metrics_output_path"] = (
            f"{root}/metrics/{model}-metrics.json"
        )


def parse_value(config, key, raw):
    kind = SPECS[config["_stage"]]["fields"][key]

    if kind.startswith("optional_") and raw.lower() in {"none", "null", "-"}:
        return None

    if kind == "bool":
        choices = {
            "true": True, "yes": True, "y": True, "1": True,
            "false": False, "no": False, "n": False, "0": False,
        }
        if raw.lower() not in choices:
            raise ValueError("Enter true or false.")
        return choices[raw.lower()]

    if kind == "int":
        return int(raw)

    if kind == "float":
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("Enter a finite number.")
        return value

    if kind == "vector":
        parts = re.split(r"[,\s]+", raw.strip().strip("[]()"))
        values = [float(part) for part in parts if part]
        if (
            len(values) != 3
            or any(not math.isfinite(value) or value < 0 for value in values)
        ):
            raise ValueError(
                "Enter three nonnegative values, for example [64, 64, 32]."
            )
        return values

    if kind == "optional_path":
        from Rhapso.cli import normalize_location
        value = normalize_location(raw)
        if (
            config["execution_backend"] == "aws_cpu"
            and not value.startswith("s3://")
        ):
            raise ValueError("Use an S3 location for AWS output.")
        return value

    return raw.strip()


def validate(config):
    kind = config["_stage"]

    for key, field_type in SPECS[kind]["fields"].items():
        value = config[key]

        if value is None and field_type.startswith("optional_"):
            continue

        if field_type == "bool" and type(value) is not bool:
            raise ValueError(f"{key} must be true or false.")

        if field_type == "int" and (
            type(value) is not int or value < 0
        ):
            raise ValueError(f"{key} must be a nonnegative integer.")

        if field_type == "float" and (
            type(value) not in {int, float} or not math.isfinite(value)
        ):
            raise ValueError(f"{key} must be a finite number.")

        if field_type in {"text", "optional_text", "optional_path"}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{key} must be nonempty text, or none when optional."
                )

    if kind == "phase":
        for key in ("dsxy", "dsz", "candidate_count"):
            if config[key] < 1:
                raise ValueError(f"{key} must be at least 1.")

        values = config["max_shift"]
        if (
            not isinstance(values, (list, tuple))
            or len(values) != 3
            or any(
                type(value) not in {int, float}
                or not math.isfinite(value)
                or value < 0
                for value in values
            )
        ):
            raise ValueError(
                "max_shift must contain three finite nonnegative values."
            )
    else:
        for key in ("min_matches", "max_iterations", "max_plateauwidth"):
            if config[key] < 1:
                raise ValueError(f"{key} must be at least 1.")

        if not 0 <= config["regularization_weight"] <= 1:
            raise ValueError("regularization_weight must be between 0 and 1.")

        if config["xml_file_path"] == config["xml_file_path_output"]:
            raise ValueError(
                "Choose a different output directory to preserve the input XML."
            )


def edit_parameters(config, ask, ask_first=True):
    _ui.section('SETUP / PARAMETERS')
    spec = SPECS[config['_stage']]
    if ask_first:
        while True:
            answer = ask(f"Update default {spec['name'].lower()} parameters for this run? y/N", 'n').lower()
            if answer in {'n', 'no'}:
                return
            if answer in {'y', 'yes'}:
                break
            print('Please enter y or n.')
    keys = list(spec['fields'])
    while True:
        print()
        _ui.heading(f"{spec['name'].upper()} PARAMETERS")
        for number, key in enumerate(keys, 1):
            print(f'  {number:>2}. {key:<26} {config[key]}')
        print('   c. Continue to run summary')
        print('Enter keeps a value. Use none to clear an optional value.')
        choice = ask('Choose a parameter number, or c', 'c')
        if choice.lower() == 'c':
            try:
                resolve_outputs(config)
                validate(config)
                return
            except ValueError as error:
                print(error)
                continue
        try:
            number = int(choice)
            if not 1 <= number <= len(keys):
                raise ValueError
        except ValueError:
            print('Choose a displayed parameter number, or c.')
            continue
        key = keys[number - 1]
        default = 'none' if config[key] is None else str(config[key])
        raw = ask(f'New value for {key}', default)
        if raw == default:
            continue
        try:
            config[key] = parse_value(config, key, raw)
        except ValueError as error:
            print(f'Invalid value: {error}')


def arguments(config):
    fields = tuple(SPECS[config["_stage"]]["fields"])

    if config["_stage"] == "phase":
        paths = (
            "xml_input_path", "n5_output_path",
            "input_type", "image_file_prefix",
        )
    else:
        paths = (
            "xml_file_path_output", "n5_input_path",
            "xml_file_path", "metrics_output_path",
        )

    return {key: config[key] for key in fields + paths}


def preflight(config):
    import fsspec
    import xml.etree.ElementTree as ET
    phase = config['_stage'] == 'phase'
    key = 'xml_input_path' if phase else 'xml_file_path'
    if phase and config.get('run_generate_xml', config.get('input_type') == 'zarr'):
        parameters = {'dataset_path': config['image_file_prefix'], 'output_xml_path': config[key]}
        if config['input_type'] == 'tiff':
            from Rhapso.util.generate_xml_from_tiff import GenerateXML
            if any(('://' in config[name] for name in ('image_file_prefix', key))):
                raise ValueError('TIFF XML generation requires local image and XML paths. Set run_generate_xml: false in tiff.yml to use an existing XML.')
        else:
            from Rhapso.util.generate_xml_from_zarr import GenerateXML
            channel = config.get('xml_channel')
            if channel is None or not str(channel).strip():
                raise ValueError('Set the XML channel name using n > Input / output locations.')
            signature = inspect.signature(GenerateXML)
            channel_key = 'channel' if 'channel' in signature.parameters else 'channel_name'
            parameters[channel_key] = str(channel)
        if not config[key].startswith('s3://'):
            Path(config[key]).parent.mkdir(parents=True, exist_ok=True)
        inspect.signature(GenerateXML).bind(**parameters)
        print(f'Generating input XML: {config[key]}')
        GenerateXML(**parameters).run()
    with fsspec.open(config[key], 'rb', skip_instance_cache=True) as handle:
        ET.parse(handle)
    if phase:
        print(f'Input XML ready: {config[key]}')


def run_local(config):
    from Rhapso.cli.components import stage_step, run_steps
    return run_steps([stage_step(config, arguments(config))], "local")


def remote_program(kind, config=None):
    from Rhapso.cli.components import remote_program as build_program, stage_evaluation
    return build_program(kind, stage_evaluation(config or {"_stage": kind}))


def review(config, ask):
    from Rhapso.cli.auth import ensure_aws_authenticated, is_aws_auth_error
    spec = SPECS[config['_stage']]
    while True:
        resolve_outputs(config)
        _ui.summary(config, spec['name'])
        print('Existing files at the selected output locations may be replaced.')
        prompt = 'Run with these settings? y = run, n = edit'
        if config['execution_backend'] == 'aws_cpu':
            if config['_stage'] == 'solver':
                print('This solver runs on the cluster head, not across Ray workers.')
            prompt = 'Start AWS processing and shut this cluster down afterward? y = run, n = edit'
        answer = ask(prompt, 'n').lower()
        if answer in {'n', 'no'}:
            choices = {'1': 'Parameters', '2': 'Input / output locations', 'c': 'Return to summary'}
            if config['execution_backend'] == 'aws_cpu':
                choices['3'] = 'AWS cluster settings'
            section = choose(ask, 'Choose a section', choices)
            if section == '1':
                edit_parameters(config, ask, ask_first=False)
            elif section == '2':
                edit_locations(config, ask)
            elif section == '3':
                from Rhapso.cli.cluster import edit_cluster_settings
                edit_cluster_settings(config, ask)
            continue
        if answer not in {'y', 'yes'}:
            print('Please enter y, n, or q.')
            continue
        ensure_aws_authenticated(config, ask)
        try:
            _ui.running(spec['name'])
            validate(config)
            preflight(config)
            if config['execution_backend'] == 'local':
                run_local(config)
            else:
                from Rhapso.cli.aws import run_aws_pipeline
                parameters = arguments(config)
                if config['_stage'] == 'phase':
                    keys = ('xml_input_path', 'n5_output_path', 'image_file_prefix', 'qc_csv_path')
                else:
                    keys = ('xml_file_path', 'n5_input_path', 'xml_file_path_output', 'metrics_output_path')
                effective = dict(config)
                effective['_aws_job'] = {'parameters': parameters, 'script': remote_program(config['_stage'], config), 'locations': [config[key] for key in keys if config[key] is not None]}
                run_aws_pipeline(effective)
            _ui.complete(spec['name'])
            return
        except Exception as error:
            cause = error
            seen = set()
            while cause is not None and id(cause) not in seen:
                seen.add(id(cause))
                if is_aws_auth_error(cause):
                    print('AWS credentials were rejected. Your settings are kept.')
                    ensure_aws_authenticated(config, ask, show_help=True)
                    break
                cause = cause.__cause__ or cause.__context__
            else:
                print(f"{spec['name']} did not complete: {type(error).__name__}: {error}")
            print('Settings retained. Review and confirm again to retry.')


def configure_stage(kind):
    import yaml
    from Rhapso.cli import ask, TEMPLATE_PATH
    spec = SPECS[kind]
    config = {'pipeline': spec['name'], '_stage': kind}
    if kind == 'phase':
        value = choose(ask, 'Choose image format', {'1': 'Zarr', '2': 'TIFF'})
        config['input_type'] = 'zarr' if value == '1' else 'tiff'
    defaults_path = TEMPLATE_PATH.with_name(config.get('input_type', 'zarr') + '.yml')
    try:
        defaults = yaml.safe_load(defaults_path.read_text())
    except yaml.YAMLError as error:
        raise ValueError('The CLI template contains invalid YAML.') from error
    if not isinstance(defaults, dict):
        raise ValueError('The CLI template must contain a YAML mapping.')
    if kind == 'phase':
        config['_generate_xml_default'] = defaults.get('run_generate_xml', True)
        _ui.note(f'Defaults: {defaults_path}')
    backend = choose(ask, 'Run on', {'1': 'Local machine', '2': 'AWS CPU cluster'})
    config['execution_backend'] = 'local' if backend == '1' else 'aws_cpu'
    if backend == '2':
        if kind == 'solver':
            print('This solver runs on the head node. Ray workers do not accelerate this stage.')
        from Rhapso.cli.aws import collect_cluster_settings
        config.update(collect_cluster_settings(ask))
    if kind == 'phase':
        values = defaults.get('phase_correlation', {})
        _ui.note('Phase-correlation channel is an image channel index (default 0).')
    else:
        presets = {'1': ('Phase-correlation translation', None), '2': ('First pass', 'rigid'), '3': ('Affine refinement', 'affine'), '4': ('Split affine', 'split_affine')}
        labels = {}
        for key, (name, prefix) in presets.items():
            model = defaults.get('phase_correlation_solver', {}).get('run_type') if prefix is None else defaults.get('run_type_solver_' + prefix)
            labels[key] = f'{name} (model: {model})'
        preset = choose(ask, 'Choose solver defaults', labels)
        name, prefix = presets[preset]
        config['defaults_preset'] = name
        config['_evaluation_type'] = 'phase_correlation' if prefix is None else 'interest_points'
        if prefix is None:
            values = defaults.get('phase_correlation_solver', {})
        else:
            values = {}
            for key in SOLVER_FIELDS:
                if key == 'run_type':
                    source = f'run_type_solver_{prefix}'
                elif key == 'regularization_weight':
                    source = f'regularization_weight_solver_{prefix}'
                elif key in {'relative_threshold', 'absolute_threshold', 'max_cleanup_rounds', 'fixed_tile'}:
                    source = f'{key}_{prefix}'
                else:
                    source = key
                if source in defaults:
                    values[key] = defaults[source]
    for key, field_type in spec['fields'].items():
        if key not in values or (values[key] is None and (not field_type.startswith('optional_'))):
            raise ValueError(f"Missing {spec['name']} default: {key}")
        config[key] = deepcopy(values[key])
    edit_locations(config, ask)
    edit_parameters(config, ask)
    review(config, ask)
