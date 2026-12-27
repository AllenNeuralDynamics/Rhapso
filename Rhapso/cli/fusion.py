"""Fusion catalog entry using the existing AffineFusion pipeline."""
from Rhapso.cli import ui as _ui
from copy import deepcopy
import inspect
import math
FIELDS = ('block_size', 'output_block_size', 'intensity_range', 'overlap_strategy', 'output_zarr_version', 'compressor_cname', 'compressor_clevel', 'compressor_shuffle')
PATHS = ('aligned_xml_path', 'zarr_input_prefix', 'output_path')

def arguments(config):
    return {key: config[key] for key in PATHS + FIELDS}

def validate(config):
    for key in ('block_size', 'output_block_size'):
        value = config[key]
        if not isinstance(value, (list, tuple)) or len(value) != 3 or any((type(item) is not int or item < 1 for item in value)):
            raise ValueError(f'{key} must contain three positive integers in XYZ order.')
    if any((out > block for out, block in zip(config['output_block_size'], config['block_size']))):
        raise ValueError('output_block_size cannot exceed block_size on any axis.')
    value = config['intensity_range']
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any((type(item) not in {int, float} or not math.isfinite(item) for item in value)) or (value[0] >= value[1]):
        raise ValueError('intensity_range must contain [minimum, maximum], with minimum < maximum.')
    options = {'overlap_strategy': {'avg_blend', 'lowest_view_wins', 'max_blend'}, 'output_zarr_version': {2, 3}, 'compressor_cname': {'zstd', 'lz4', 'lz4hc', 'zlib', 'blosclz', 'snappy'}, 'compressor_shuffle': {'noshuffle', 'shuffle', 'bitshuffle'}}
    for key, allowed in options.items():
        if config[key] not in allowed:
            raise ValueError(f'{key}: choose one of {sorted(allowed)}.')
    if type(config['output_zarr_version']) is not int:
        raise ValueError('output_zarr_version must be 2 or 3.')
    if type(config['compressor_clevel']) is not int or not 0 <= config['compressor_clevel'] <= 9:
        raise ValueError('compressor_clevel must be an integer from 0 to 9.')
    if 'output_path' in config and config['output_path'].rstrip('/') == config['zarr_input_prefix'].rstrip('/'):
        raise ValueError('Choose an output store different from the input location.')

def edit_locations(config, ask):
    _ui.section('SETUP / INPUT & OUTPUT')
    from Rhapso.cli.alignment_stages import read_location
    for key, label in (('aligned_xml_path', 'Aligned XML from the solver'), ('zarr_input_prefix', 'Input Zarr image directory / store'), ('output_path', 'Output Zarr store (for example .../fusion/fused.zarr)')):
        value = read_location(config, ask, label, config.get(key))
        config[key] = value.rstrip('/') + '/' if key == 'zarr_input_prefix' else value.rstrip('/')

def edit_parameters(config, ask, ask_first=True):
    _ui.section('SETUP / PARAMETERS')
    import yaml
    if ask_first:
        while True:
            answer = ask('Update default fusion parameters for this run? y/N', 'n').lower()
            if answer in {'n', 'no'}:
                return
            if answer in {'y', 'yes'}:
                break
            print('Please enter y or n.')
    while True:
        _ui.heading('\nFUSION PARAMETERS')
        for number, key in enumerate(FIELDS, 1):
            suffix = ' (XYZ)' if key in {'block_size', 'output_block_size'} else ''
            print(f'  {number:>2}. {key:<25} {config[key]}{suffix}')
        print('   c. Continue to run summary')
        choice = ask('Choose a parameter number, or c', 'c').lower()
        try:
            if choice == 'c':
                validate(config)
                return
            number = int(choice)
            if not 1 <= number <= len(FIELDS):
                raise ValueError('Choose a displayed number, or c.')
            key = FIELDS[number - 1]
            current = str(config[key])
            raw = ask(f'New value for {key}', current)
            if raw == current:
                continue
            if key in {'block_size', 'output_block_size', 'intensity_range'}:
                value = yaml.safe_load(raw)
                if not isinstance(value, list):
                    raise ValueError('Use a bracketed list, for example [512, 512, 256].')
            elif key in {'output_zarr_version', 'compressor_clevel'}:
                value = int(raw)
            else:
                value = raw.strip()
            config[key] = value
        except (ValueError, TypeError, yaml.YAMLError) as error:
            print(f'Invalid setting: {error}')

def preflight(parameters):
    import fsspec
    import xml.etree.ElementTree as ET
    with fsspec.open(parameters['aligned_xml_path'], 'rb', skip_instance_cache=True) as handle:
        ET.parse(handle)

def review(config, ask):
    from Rhapso.cli.alignment_stages import choose
    from Rhapso.cli.auth import ensure_aws_authenticated, is_aws_auth_error
    while True:
        _ui.summary(config, 'Fusion')
        print('Existing data at the output Zarr location may be replaced.')
        prompt = 'Run fusion? y = run, n = edit'
        if config['execution_backend'] == 'aws_cpu':
            prompt = 'Run AWS fusion and shut this cluster down afterward? y = run, n = edit'
        answer = ask(prompt, 'n').lower()
        if answer in {'n', 'no'}:
            options = {'1': 'Fusion parameters', '2': 'Input / output locations', 'c': 'Return to summary'}
            if config['execution_backend'] == 'aws_cpu':
                options['3'] = 'AWS cluster settings'
            section = choose(ask, 'Choose a section', options)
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
        try:
            _ui.running('Fusion')
            validate(config)
            ensure_aws_authenticated(config, ask)
            parameters = arguments(config)
            preflight(parameters)
            run_existing_fusion(config, [{'kind': 'fusion', 'parameters': parameters}])
            _ui.complete('Fusion')
            return
        except Exception as error:
            cause, seen = (error, set())
            while cause is not None and id(cause) not in seen:
                seen.add(id(cause))
                if is_aws_auth_error(cause):
                    print('AWS credentials were rejected. Your fusion settings are kept.')
                    ensure_aws_authenticated(config, ask, show_help=True)
                    break
                cause = cause.__cause__ or cause.__context__
            else:
                print(f'Fusion did not complete: {type(error).__name__}: {error}')
            print('Settings retained. Review and confirm again to retry.')

def configure_fusion():
    import yaml
    from Rhapso.cli import ask, TEMPLATE_PATH
    from Rhapso.cli.alignment_stages import choose
    defaults = yaml.safe_load(TEMPLATE_PATH.read_text())
    values = defaults.get('fusion') if isinstance(defaults, dict) else None
    if not isinstance(values, dict) or any((key not in values for key in FIELDS)):
        raise ValueError(f'Missing fusion defaults in {TEMPLATE_PATH}.')
    print('\nFUSION\nThe current fusion pipeline accepts Zarr images and produces Zarr output.')
    backend = choose(ask, 'Run fusion on', {'1': 'Local machine', '2': 'AWS CPU cluster'})
    config = {'pipeline': 'Fusion', 'execution_backend': 'local' if backend == '1' else 'aws_cpu'}
    if backend == '2':
        from Rhapso.cli.fusion import collect_fusion_cluster_settings as collect_cluster_settings
        config.update(collect_cluster_settings(ask))
    config.update({key: deepcopy(values[key]) for key in FIELDS})
    edit_locations(config, ask)
    edit_parameters(config, ask)
    review(config, ask)

def collect_fusion_cluster_settings(ask):
    import hashlib
    from copy import deepcopy
    from pathlib import Path
    import yaml
    from Rhapso.cli.cluster import initialize, edit_cluster_settings
    path = Path(__file__).resolve().parent.parent / 'pipelines/ray/aws/config/dev/fusion_cluster_sean.yml'
    contents = path.read_bytes()
    cluster = yaml.safe_load(contents)
    config = {'aws_cluster_config': str(path), 'aws_remote_python': '/home/ubuntu/rhapso-py311/bin/python', 'aws_shutdown_after_run': True}
    initialize(config, cluster)
    config['_aws_cluster_baseline'] = deepcopy(config['_aws_cluster'])
    config['_aws_cluster_source_hash'] = hashlib.sha256(contents).hexdigest()
    print(f'\nFusion cluster defaults: {path}')
    while True:
        answer = ask('Update cluster settings? y/N', 'n').lower()
        if answer in {'n', 'no'}:
            return config
        if answer in {'y', 'yes'}:
            edit_cluster_settings(config, ask)
            return config
        print('Please enter y or n.')

def _run_fusion_steps(config, selections):
    import inspect
    from Rhapso.cli.workflows import run_steps
    if config['execution_backend'] == 'local':
        return run_steps(selections, 'local')
    from Rhapso.cli.aws import run_aws_pipeline
    program = 'import sys, yaml\n' + inspect.getsource(run_steps) + '\n'
    program += "with open(sys.argv[1], encoding='utf-8') as handle:\n    steps = yaml.safe_load(handle)\nrun_steps(steps, 'auto')\n"
    locations = [value for step in selections for key, value in step['parameters'].items() if key in {'aligned_xml_path', 'zarr_input_prefix', 'output_path', 'zarr_path'} and value]
    effective = dict(config)
    effective['_aws_job'] = {'parameters': selections, 'script': program, 'locations': locations}
    return run_aws_pipeline(effective)


def run_existing_fusion(config, selections):
    result = _run_fusion_steps(config, selections)
    outputs = [step for step in selections if step['kind'] in {'fusion', 'multiscale'}]
    if outputs:
        last = outputs[-1]
        key = 'zarr_path' if last['kind'] == 'multiscale' else 'output_path'
        fused = next((step for step in selections if step['kind'] == 'fusion'), None)
        bounds = fused['parameters']['intensity_range'] if fused else (0, 65535)
        try:
            from Rhapso.util.neuroglancer_link import NeuroglancerLinkGenerator
            NeuroglancerLinkGenerator(
                zarr_path=last['parameters'][key], vmin=bounds[0], vmax=bounds[1],
            ).run()
        except Exception as error:
            print(f'Image processing completed. Neuroglancer link was not generated: {error}', flush=True)
    return result

